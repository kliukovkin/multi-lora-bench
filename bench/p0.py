"""Pilot P0 (docs/P0.md): the pieces that are logic, not engine wiring, each testable without a GPU.

    matched_rate       one aggregate request rate for every compared cell, from the T-32 warm search
    steady_state       warm = adapter hit rate stable over 3 windows of 60 s
    load_events        engine load / evict events from a server log
    residency          per request: resident | cold | unknown at arrival, from those events only
    coverage_duration  how long a cold run must be to touch 20 % of the catalog
    cold_state         evict adapter files from the page cache, say how, say whether it was confirmed
    build_matrix       matrices/p0.json;  estimate  time, disk and memory for the RTX 5080

    python -m bench.p0 matrix > matrices/p0.json
    python -m bench.p0 estimate matrices/p0.json
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .catalog import CENSUS_MIX, PROFILES, shapes_from_config, tensor_bytes
from .loadgen.sampler import SamplerSpec, rank_probs

# ---- matched aggregate rate ----------------------------------------------------------------------


def matched_rate(reference_goodput: dict[str, float | None], fraction: float = 0.7) -> dict:
    """The rate every compared cell runs at: `fraction` of the LOWEST goodput among the reference cells
    (T-32, uniform, warm; one per engine at the reference setting). Searched once, then held.
    The lowest, so that every engine meets the latency bound at 32 adapters; a fraction below 1, so that
    the baseline is not sitting on its own knee, where any change would look like a miss.
    A reference cell without a goodput (search undetermined) is an error: there is no rate to hold."""
    missing = [k for k, v in reference_goodput.items() if not v or v <= 0]
    if not reference_goodput or missing:
        raise ValueError(f"no goodput for reference cells {missing or '(none listed)'}: the matched rate is undefined")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    lo = min(reference_goodput, key=reference_goodput.get)
    return {"rate": round(fraction * reference_goodput[lo], 4), "fraction": fraction, "from_cell": lo,
            "reference_goodput": dict(reference_goodput)}


def resolve_matched_rate(events: list[dict], spec: dict) -> dict:
    """spec: {"from": [cell ids], "fraction": f}. A `matched_rate` event already in the log wins (the rate
    is searched once and held, also across restarts of the matrix); else it is computed from the
    `reference_goodput` events of the listed cells."""
    for e in events:
        if e.get("event") == "matched_rate":
            return e["matched"]
    got = {e["cell"]: e["goodput_rps"] for e in events if e.get("event") == "reference_goodput"}
    return matched_rate({c: got.get(c) for c in spec["from"]}, spec.get("fraction", 0.7))


def goodput_retained(goodput: float | None, t32_goodput: float | None) -> float | None:
    """The headline of P0: a cell's goodput over the T-32 goodput of the same engine and setting."""
    if goodput is None or not t32_goodput:
        return None
    return goodput / t32_goodput


# ---- warm = steady state -------------------------------------------------------------------------

STEADY_WINDOW_S, STEADY_WINDOWS, STEADY_TOL = 60.0, 3, 0.02


def hit_rates(times: list[float], hits: list[bool | None], window_s: float = STEADY_WINDOW_S) -> list[float | None]:
    """Hit rate per window of scheduled time; None for a window without a request of known residency."""
    if not times:
        return []
    out = []
    for w in range(int(max(times) // window_s) + 1):
        v = [h for t, h in zip(times, hits) if w * window_s <= t < (w + 1) * window_s and h is not None]
        out.append(sum(v) / len(v) if v else None)
    return out


def steady_tolerance(p: float, n_per_window: float | None, tol: float = STEADY_TOL) -> float:
    """The band the hit rates of the last windows must lie in: `tol`, or 3 standard errors of a hit rate
    measured on n requests if that is wider. At 5 req/s a 60 s window holds 300 requests and a hit rate of
    0.8 has a standard error of 0.023: a fixed band of 0.02 would be below the noise of a stationary stream
    and warm-up would stop at a random moment, or never."""
    if not n_per_window or n_per_window <= 0:
        return tol
    return max(tol, 3.0 * math.sqrt(max(p * (1 - p), 0.0) / n_per_window))


def steady_state(rates: list[float | None], windows: int = STEADY_WINDOWS, tol: float = STEADY_TOL,
                 n_per_window: float | None = None) -> dict:
    """Steady when the hit rates of `windows` consecutive windows lie within the band (max - min, absolute;
    see steady_tolerance) and are not all zero: a cache that never hits is not a warm cache, it is a sign
    that the events and the requests do not name the same adapters.
    Returns the number of windows after which the clock may start, or reached=False."""
    band = tol
    for end in range(windows, len(rates) + 1):
        last = rates[end - windows:end]
        if any(r is None for r in last) or max(last) <= 0.0:
            continue
        band = steady_tolerance(sum(last) / len(last), n_per_window, tol)
        if max(last) - min(last) <= band:
            return {"reached": True, "after_windows": end, "hit_rates": rates[:end], "tolerance": band,
                    "tolerance_floor": tol, "windows": windows, "n_per_window": n_per_window}
    return {"reached": False, "after_windows": None, "hit_rates": rates, "tolerance": band, "tolerance_floor": tol,
            "windows": windows, "n_per_window": n_per_window}


def warm_until_steady(run_window, max_windows: int = 30, windows: int = STEADY_WINDOWS, tol: float = STEADY_TOL,
                      n_per_window: float | None = None) -> dict:
    """run_window(i) runs window i (60 s of the target stream at the cell's rate, sampler and lengths) and
    returns its adapter hit rate (None if unknown). Stops at steady state or after max_windows; the cell
    is not warm, and is not reported as warm, when reached is False."""
    rates = []
    for i in range(max_windows):
        rates.append(run_window(i))
        s = steady_state(rates, windows, tol, n_per_window)
        if s["reached"]:
            return s
    return steady_state(rates, windows, tol, n_per_window)


# ---- residency from engine load events -------------------------------------------------------------

# Defaults (the toy engine's wording). Real engines: ENGINE_LOAD_PATTERNS below, read from their source;
# an engine release that words its log differently gets its patterns in the matrix (`load_event_patterns`).
# With these defaults a real engine gives only its REGISTRATION lines (vLLM 0.34 and SGLang 0.5.23 write one
# per adapter at INFO when it is registered, as this repository's results/ logs show, and no eviction):
# residency() then answers "unknown" as soon as more adapters are registered than the cache holds.
LOAD_PATTERNS = {
    "load": [r"Loaded new LoRA adapter: name '(?P<adapter>[^']+)'",
             r"LoRA adapter loading completes: .*?lora_name='?(?P<adapter>[\w.\-]+)"],
    "evict": [r"Evicted LoRA adapter: name '(?P<adapter>[^']+)'", r"Unloaded LoRA adapter: name '(?P<adapter>[^']+)'"],
}

# What the two engines really log, read in their source on 2026-12-22 (vLLM tag v0.35.0; SGLang main
# 9a63fac). Not yet seen on a running engine: the wire step confirms each line.
#
# Neither engine logs "adapter X was read from disk for this request". Both log, by an internal id, when
# an adapter is copied into a GPU slot and when it leaves one. So "resident" below means IN A GPU SLOT at
# arrival, and "cold" means not in a slot: it may still be in host memory (a copy) or on disk (a read).
# The two are told apart only by the cell: vLLM's host cache (--max-cpu-loras) below the catalog size
# forces disk reads; SGLang keeps every registered adapter in host memory (--max-host-loras caps how many
# can be registered at all) and has no on-request loading from disk, so on SGLang a disk-cold request
# exists only if the client calls /load_lora_adapter itself.
#
#   "name"  a line that ties an adapter NAME to the engine's internal id. With a group `id` the id is
#           read from the line; without it ids are counted from 1 in line order (vLLM: lora_id_counter,
#           AtomicCounter(0).inc(1) per registration, static --lora-modules first. A registration that
#           fails after the counter moved shifts the count: the run then reports residency "unknown").
#   "load"  into a GPU slot; "evict" out of one. Group `adapter` (a name) or `id`.
#
# vLLM: "Activating LoRA" and "Removing adapter" are DEBUG (VLLM_LOGGING_LEVEL=DEBUG). "Removing" is
# printed for a slot deactivation and again for a host-cache eviction: both mean "not in a slot".
# SGLang: the slot load is INFO, the slot eviction DEBUG (--log-level debug).
ENGINE_LOAD_PATTERNS = {
    "vllm": {
        "name": [r"Loaded new LoRA adapter: name '(?P<adapter>[^']+)', path", r"Resolved and loaded LoRA adapter '(?P<adapter>[^']+)' using"],
        "load": [r"Activating LoRA\. int id: (?P<id>\d+), slot index: \d+"],
        "evict": [r"Removing adapter int id: (?P<id>\d+)"],
        "needs": "VLLM_LOGGING_LEVEL=DEBUG",
    },
    "sglang": {
        "name": [r"LoRA adapter loading completes: LoRARef\(lora_id='?(?P<id>[^',]+)'?, lora_name='?(?P<adapter>[^',]+)'?"],
        "load": [r"LoRA adapter '(?P<id>[^']+)': loaded weights for target modules"],
        "evict": [r"Evicting LoRA (?P<id>\S+) from buffer slot \d+"],
        # one GPU slot starts out holding the base model, id None; "Evicting LoRA None from buffer slot 0." is
        # that slot being given to an adapter, not an adapter leaving (seen on 0.5.23, 2026-12-23)
        "base_ids": ["None"],
        "needs": "--log-level debug",
    },
}
_TS = re.compile(r"(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}:\d{2})(?:[,.](\d{3}))?")   # milliseconds optional
_TS_SHORT = re.compile(r"\b(\d{2})-(\d{2}) (\d{2}:\d{2}:\d{2})\b")   # vLLM: "INFO 12-22 10:00:00 [file.py:1] ..."


def _line_time(ln: str, year: int | None) -> tuple[float, float] | None:
    """(epoch seconds of the stamp, its resolution in seconds: 1 for a whole-second stamp, 0.001 with milliseconds)."""
    import time as _time
    ts = _TS.search(ln)
    if ts:
        return (_time.mktime(_time.strptime(f"{ts.group(1)} {ts.group(2)}", "%Y-%m-%d %H:%M:%S")) + int(ts.group(3) or 0) / 1000,
                0.001 if ts.group(3) else 1.0)
    ts = _TS_SHORT.search(ln)
    if ts and year:
        return _time.mktime(_time.strptime(f"{year}-{ts.group(1)}-{ts.group(2)} {ts.group(3)}", "%Y-%m-%d %H:%M:%S")), 1.0
    return None


def load_events(log_lines: list[str], patterns: dict | str | None = None, year: int | None = None,
                id_names: dict[str, str] | None = None, not_before: float | None = None) -> list[dict]:
    """[{"t": epoch seconds, "res": resolution of the stamp in seconds, "event": "load" | "evict", "adapter": name}]
    in log order. Both engines stamp whole seconds (res 1): the event happened somewhere in [t, t + 1).
    not_before: load and evict lines stamped earlier are dropped (vLLM activates and removes 16 dummy adapters
    with ids 1..max_loras while it warms up, before it is ready: seen on 0.35.0).
    patterns: a dict like LOAD_PATTERNS, or an engine name from ENGINE_LOAD_PATTERNS. Lines without a
    timestamp are skipped (an event that cannot be placed in time cannot say what was resident); vLLM's
    stamp has no year and whole seconds only, so `year` must be given for it.
    An event whose internal id has no name yet (no "name" line seen) is returned with "adapter": None and
    "id": the id, so that the caller can see the mapping failed instead of silently losing events.
    id_names: internal id -> name known beforehand. Needed for vLLM's filesystem resolver, whose id is
    abs(hash(name)) of the server process (read in v0.35.0, plugins/lora_resolvers/filesystem_resolver.py),
    not a counter: the driver starts the server with PYTHONHASHSEED=0 and computes the same ids."""
    if isinstance(patterns, str):
        patterns = ENGINE_LOAD_PATTERNS[patterns]
    src = patterns or LOAD_PATTERNS
    pats = {k: [re.compile(p) for p in v] for k, v in src.items() if k in ("name", "load", "evict")}
    # Names first, over the whole log: on vLLM the API server writes the line that names an adapter after the
    # engine process has already written its first activation (two processes, one file; seen on 0.35.0).
    names, counter, out = dict(id_names or {}), 0, []
    for ln in log_lines:
        m = next((m for m in (p.search(ln) for p in pats.get("name", ())) if m), None)
        if m:
            g = m.groupdict()
            counter += 1
            if g.get("id") or not id_names:
                names[g.get("id") or str(counter)] = g["adapter"]
    for ln in log_lines:
        for kind, ps in pats.items():
            if kind == "name":
                continue
            m = next((m for m in (p.search(ln) for p in ps) if m), None)
            if not m:
                continue
            g = m.groupdict()
            stamp = _line_time(ln, year)
            if stamp is None or (not_before is not None and stamp[0] < not_before) or g.get("id") in src.get("base_ids", ()):
                break
            t, res = stamp
            if g.get("adapter") is not None:
                out.append({"t": t, "res": res, "event": kind, "adapter": g["adapter"]})
            else:
                e = {"t": t, "res": res, "event": kind, "adapter": names.get(g["id"])}
                if e["adapter"] is None:
                    e["id"] = g["id"]
                out.append(e)
            break
    return out


def unmapped(events: list[dict]) -> int:
    """Events whose internal id could not be tied to an adapter name. More than 0: report residency as
    "unknown" for the run (the id map is broken), never a partial split."""
    return sum(1 for e in events if e.get("adapter") is None)


def residency(requests: list[dict], events: list[dict] | None, resident_at_start: set | None = None,
              capacity: int | None = None) -> list[str]:
    """For each request {"adapter", "t"} (t = wall time of arrival): "resident" if the engine's events say
    the adapter was in a GPU slot at t, "cold" if they say it was not (host memory or disk: see
    ENGINE_LOAD_PATTERNS), "unknown" when the engine exposed no events or an event could not be tied to an
    adapter name. Never guessed from the first touch: a repeat can miss after an eviction, and a first
    touch can ride on a load another request started.
    A stamp of resolution "res" says the event happened in [t, t + res). A load counts from the END of that
    interval and an eviction from its start, so a request that arrives in the second of its own load is cold
    (with whole-second stamps it used to count as resident: SGLang's slot-cold smoke of 2026-12-23 showed 3 cold
    requests for 57 first touches). The price: a request arriving later in the same second as a finished load
    counts as cold. An adapter loaded and evicted within one stamp interval is never resident in it.
    resident_at_start: adapters known to be loaded before the first event (None = none, a cold start).
    "unknown" for every request also when the events cannot be the whole story: they name no adapter of
    this stream, or they show more adapters loaded at once than `capacity` (the cell's cache size), which
    means the engine evicts without saying so, or the lines are registrations, not loads."""
    if not events or unmapped(events):
        return ["unknown"] * len(requests)
    if not {e["adapter"] for e in events} & {r["adapter"] for r in requests}:
        return ["unknown"] * len(requests)
    if capacity is not None:
        live, peak = set(resident_at_start or ()), 0
        for e in sorted(events, key=lambda e: e["t"]):
            (live.add if e["event"] == "load" else live.discard)(e["adapter"])
            peak = max(peak, len(live))
        if peak > capacity:
            return ["unknown"] * len(requests)
    order = sorted(range(len(requests)), key=lambda i: requests[i]["t"])
    last, timed = {}, []                               # effective times, never earlier than the adapter's previous event
    for e in events:                                   # log order
        t = e["t"] + (e.get("res", 0.0) if e["event"] == "load" else 0.0)
        t = last[e["adapter"]] = max(t, last.get(e["adapter"], t))
        timed.append((t, e))
    timed.sort(key=lambda x: x[0])                     # stable: log order within one instant
    res, out, k = set(resident_at_start or ()), [None] * len(requests), 0
    for i in order:
        while k < len(timed) and timed[k][0] <= requests[i]["t"]:
            (res.add if timed[k][1]["event"] == "load" else res.discard)(timed[k][1]["adapter"])
            k += 1
        a = requests[i]["adapter"]
        out[i] = "base" if a is None else "resident" if a in res else "cold"
    return out


class LruSim:
    """An LRU cache of `capacity` adapters fed with the offered sequence, window by window. A property of
    the trace, used only to decide when warm-up may stop on an engine that exposes no load events; it is
    never reported as an adapter's residency."""

    def __init__(self, capacity: int):
        self.capacity, self.cache = capacity, OrderedDict()

    def feed(self, adapters: list) -> float | None:
        """Hit rate of this batch; the cache keeps its content for the next one."""
        hits = n = 0
        for a in adapters:
            if a is None:
                continue
            n += 1
            if a in self.cache:
                hits += 1
                self.cache.move_to_end(a)
            else:
                self.cache[a] = True
                if len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
        return hits / n if n else None


def simulated_hit_rate(adapters: list, capacity: int) -> float | None:
    return LruSim(capacity).feed(adapters)


# ---- cold runs: duration and storage state ---------------------------------------------------------


def expected_distinct(n_adapters: int, sampler: str, n_requests: float) -> float:
    s = SamplerSpec.parse(sampler)
    p = rank_probs(n_adapters, s.kind, s.alpha)
    return float((1.0 - np.exp(n_requests * np.log1p(-p))).sum())


def coverage_duration(n_adapters: int, sampler: str, rate: float, min_fraction: float = 0.20, min_s: float = 600.0,
                      max_s: float = 6 * 3600.0, margin: float = 1.05) -> float:
    """Seconds a cold run lasts: at least min_s, and long enough that the expected number of distinct
    adapters touched is `margin` x min_fraction of the catalog (a run sized for exactly the expectation
    falls short about four times in ten). The runner then checks the plan it built and extends if that
    one still falls short. Raises if it takes longer than max_s."""
    need = min(margin * min_fraction, 1.0) * n_adapters
    if expected_distinct(n_adapters, sampler, rate * min_s) >= need:
        return min_s
    lo, hi = min_s, max_s
    if expected_distinct(n_adapters, sampler, rate * hi) < need:
        raise ValueError(f"{min_fraction:.0%} of {n_adapters} adapters is not touched within {max_s:.0f} s at {rate} req/s")
    while hi - lo > 1.0:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if expected_distinct(n_adapters, sampler, rate * mid) >= need else (mid, hi)
    return float(math.ceil(hi))


def cold_state(files: list[Path], host_ram_bytes: int | None = None) -> dict:
    """Push the adapter files out of the page cache and say how. Methods, in the order tried:
    per-file eviction (posix_fadvise DONTNEED after fsync; needs no root; the kernel may ignore it), else
    none. Confirmed by mincore() on Linux: the share of pages still in memory. A working set larger than
    host RAM is reported as a fact next to it. A run that could not evict is not invalid: it says so."""
    total = sum(os.path.getsize(f) for f in files)
    rep = {"method": "none", "files": len(files), "bytes": total, "confirmed": None, "resident_fraction_after": None,
           "working_set_larger_than_ram": (total > host_ram_bytes) if host_ram_bytes else None}
    if not hasattr(os, "posix_fadvise"):
        rep["note"] = "posix_fadvise is not available on this system: page cache state not guaranteed"
        return rep
    for f in files:
        fd = os.open(f, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    rep["method"] = "per-file eviction (posix_fadvise DONTNEED)"
    frac = _resident_fraction(files[: 64])
    rep["resident_fraction_after"] = frac
    rep["confirmed"] = None if frac is None else frac < 0.01
    return rep


def _resident_fraction(files: list[Path]) -> float | None:
    """Share of the files' pages in the page cache (mincore), or None where that cannot be asked."""
    try:
        import ctypes
        import mmap
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        inmem = pages = 0
        for f in files:
            size = os.path.getsize(f)
            if size == 0:
                continue
            fd = os.open(f, os.O_RDONLY)
            try:
                addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
                if addr in (None, ctypes.c_void_p(-1).value):
                    return None
                n = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
                vec = (ctypes.c_ubyte * n)()
                rc = libc.mincore(addr, size, vec)
                libc.munmap(addr, size)
                if rc != 0:
                    return None
                inmem += sum(v & 1 for v in vec)
                pages += n
            finally:
                os.close(fd)
        return inmem / pages if pages else None
    except Exception:
        return None


def read_rate(files: list[Path], max_bytes: int = 1 << 30) -> dict:
    """Measured sequential read rate of the storage on (a sample of) the adapter files, after eviction."""
    import time
    n, t0 = 0, time.perf_counter()
    for f in files:
        with open(f, "rb", buffering=0) as fh:
            while chunk := fh.read(1 << 22):
                n += len(chunk)
        if n >= max_bytes:
            break
    dt = time.perf_counter() - t0
    return {"bytes": n, "seconds": dt, "mib_per_s": n / 2**20 / dt if dt > 0 else None}


# ---- the matrix ----------------------------------------------------------------------------------

QWEN3_1P7B = {"hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 28, "num_attention_heads": 16,
              "num_key_value_heads": 8, "head_dim": 128}
SEED = 20261222
WORKLOADS = {   # id -> catalog size, sampler
    "t32": (32, "uniform"), "n128": (128, "zipf:1.0"), "n1024": (1024, "zipf:1.0"), "n8192": (8192, "zipf:1.0")}
# profile -> workloads run in it. 8,192 census adapters are ~600 GB in bf16, more than the pilot's disk:
# that catalog uses `small`, with its own T-32 and a 1,024 bridge point in the same profile.
PROFILE_WORKLOADS = {"census": ["t32", "n128", "n1024"], "small": ["t32", "n1024", "n8192"]}
# slots = adapters on the GPU (vLLM --max-loras, SGLang --max-loras-per-batch); host = adapters in host
# memory (vLLM --max-cpu-loras, SGLang --max-loaded-loras). The first setting of a profile is its reference.
SETTINGS = {"census": [("s16-h128", 16, 128), ("s8-h128", 8, 128), ("s16-h32", 16, 32)],
            "small": [("s16-h128", 16, 128), ("s64-h128", 64, 128), ("s16-h1024", 16, 1024)]}
# "cold": what a cold cell is on that engine (docs/P0.md "Engine facts", seen on the running engines 2026-12-23).
ENGINES = {"vllm": {"version": "0.35", "engine_venv": ".venv-vllm-0.35", "registration": "resolver", "cold": "disk",
                    "cold_means": "fresh process, files evicted from the page cache, no adapter in host memory or in a "
                                  "GPU slot: the first request for an adapter reads it from disk"},
           "sglang": {"version": "0.5.23 (env/sglang.lock.txt)", "engine_venv": None, "registration": "load_api",
                      "cold": "slot",
                      "cold_means": "fresh process, every adapter registered and held in host memory before the clock "
                                    "starts (SGLang cannot load from disk on a request), none in a GPU slot: the first "
                                    "request for an adapter copies it from host memory"}}
SEEDS = [0, 1, 2]


def build_matrix() -> dict:
    cells = []
    for profile, wls in PROFILE_WORKLOADS.items():
        for si, (sid, slots, host) in enumerate(SETTINGS[profile]):
            for eng in ENGINES:
                for wl in wls:
                    n, sampler = WORKLOADS[wl]
                    base = {"engine": eng, "profile": profile, "workload": wl, "n_adapters": n, "sampler": sampler,
                            "adapters": f"adapters/p0-qwen3-1.7b-{profile}-{max(WORKLOADS[w][0] for w in wls)}",
                            "setting": sid, "engine_config": {"max_loras": slots, "max_cpu_loras": host},
                            "stage": 1 if si == 0 else 2}
                    stem = f"{eng}-{profile}-{sid}-{wl}"
                    cells.append({**base, "id": f"{stem}-warm", "state": "warm", "seeds": SEEDS,
                                  "reference": wl == "t32" and si == 0 and profile == "census",
                                  "goodput_search": True})
                    cells += [{**base, "id": f"{stem}-cold-s{s}", "state": "cold", "cold": ENGINES[eng]["cold"],
                               "seeds": [s], "goodput_search": False}
                              for s in SEEDS]
    cells.sort(key=lambda c: (c["stage"], not c.get("reference", False), c["profile"], c["engine"]))
    return {
        "name": "p0", "spec": "docs/P0.md", "seed": SEED,
        "description": "Pilot P0: does the personal-adapter workload change a decision? RTX 5080, Qwen3-1.7B, two engines, "
                       "matched aggregate rate, T-32 uniform against Zipf 1.0 catalogs of 128 / 1,024 / 8,192, cold and warm, "
                       "three slot and host-cache settings, three seeds. Go/stop rule: docs/P0.md, committed before any run.",
        "engines": ENGINES,
        "defaults": {
            "base_model": "Qwen/Qwen3-1.7B", "dtype": "bfloat16", "input_len": 1600, "output_len": 200,
            "arrival": "gamma", "cv": 2.0, "temperature": 0.0, "ignore_eos": True, "sessions": "single turn, no shared prefix",
            "prefix_cache": "off", "ttft_slo": 1.0, "tpot_slo": 0.100, "target_attainment": 0.95,
            "probe_fraction": 0.01, "probe_cross_fraction": 0.25, "duration_s": 600,
            "cold": {"min_catalog_touched": 0.20, "storage_eviction": "per-file eviction (posix_fadvise DONTNEED)",
                     "engine_start": "fresh process, no adapter loaded before the clock starts"},
            "warm": {"rule": "hit rate stable over 3 windows of 60 s", "window_s": STEADY_WINDOW_S,
                     "windows": STEADY_WINDOWS, "tolerance": STEADY_TOL, "max_windows": 30},
            "matched_rate": {"from": [c["id"] for c in cells if c.get("reference")], "fraction": 0.7},
            "goodput": {"lo": 2, "hi": 4, "duration": 90, "rel_precision": 0.10, "max_probes": 10},
            "engine_config": {"max_batch_size": 64, "max_model_len": 2048, "max_batched_tokens": 2048,
                              "memory_arm": "equal_knob", "gpu_budget_gib": 13.0},
            "residency": "engine load events where exposed (vLLM metrics and log, SGLang log), else unknown",
        },
        "catalogs": {p: {"n": max(WORKLOADS[w][0] for w in wls), "seed": SEED, "dtype": "bfloat16",
                         "adapter_bytes": profile_bytes(p), "note": "smaller catalogs are the first N adapters of this one"}
                     for p, wls in PROFILE_WORKLOADS.items()},
        "cells": cells,
    }


def profile_bytes(profile: str, dims: dict = QWEN3_1P7B) -> dict:
    """Bytes per adapter (bf16 weights) by rank and on average, and for the largest P0 catalog."""
    p = PROFILES[profile]
    shapes = shapes_from_config(dims, p["targets"])
    by_rank = {r: tensor_bytes(shapes, r) for r in p["rank_mix"]}
    mean = sum(by_rank[r] * w for r, w in p["rank_mix"].items())
    n = max(WORKLOADS[w][0] for w in PROFILE_WORKLOADS[profile])
    return {"by_rank": {str(r): b for r, b in by_rank.items()}, "mean": round(mean), "max": max(by_rank.values()),
            "catalog_n": n, "catalog_bytes": round(mean * n)}


# Seconds; from this harness's stage-0 logs on the same card (scripts/stage1/estimate.py) where they exist.
T = {"startup": {"vllm": 150, "sglang": 110}, "guard": 60, "checks": 40, "shutdown": 40, "probe_overhead": 15,
     "coarse_probes": 7, "warm_windows": 10, "read_mib_per_s": 1500, "nominal_rate": 5.0}


def cell_seconds(c: dict, d: dict, rate: float) -> float:
    """Estimated wall seconds of one cell at the given matched rate."""
    t = T["guard"] + T["startup"].get(c["engine"], 150) + T["checks"] + T["shutdown"]
    if c["state"] == "warm":
        t += T["warm_windows"] * d["warm"]["window_s"]
        t += len(c["seeds"]) * (d["duration_s"] + T["probe_overhead"])
        if c.get("goodput_search"):
            t += T["coarse_probes"] * (d["goodput"]["duration"] + T["probe_overhead"])
    else:
        t += coverage_duration(c["n_adapters"], c["sampler"], rate, d["cold"]["min_catalog_touched"], d["duration_s"])
        t += T["probe_overhead"]
    return t


def estimate(matrix: dict, rate: float | None = None) -> dict:
    """Wall time by stage, disk for the catalogs, and per setting the memory the slots and the host cache
    take. `rate` is the matched rate if already known; before the run a nominal 5 req/s is used, which
    only matters for how long cold runs must last to touch 20 % of the catalog."""
    rate = rate or T["nominal_rate"]
    d = matrix["defaults"]
    stages, rows = {}, []
    for c in matrix["cells"]:
        t = cell_seconds(c, d, rate)
        stages[c["stage"]] = stages.get(c["stage"], 0) + t
        rows.append((c["id"], t))
    mem = {}
    for profile, settings in SETTINGS.items():
        b = matrix["catalogs"][profile]["adapter_bytes"]
        for sid, slots, host in settings:
            mem[f"{profile}/{sid}"] = {"gpu_slots_gib": round(slots * b["max"] / 2**30, 2),
                                       "host_cache_gib": round(host * b["mean"] / 2**30, 2)}
    disk = {p: round(v["adapter_bytes"]["catalog_bytes"] / 2**30, 1) for p, v in matrix["catalogs"].items()}
    build = sum(v["adapter_bytes"]["catalog_bytes"] for v in matrix["catalogs"].values()) / 2**20 / 300   # ~300 MiB/s written
    return {"cells": len(rows), "warm_cells": sum(1 for c in matrix["cells"] if c["state"] == "warm"),
            "cold_launches": sum(1 for c in matrix["cells"] if c["state"] == "cold"),
            "hours_by_stage": {str(k): round(v / 3600, 1) for k, v in sorted(stages.items())},
            "hours_total": round(sum(stages.values()) / 3600, 1), "catalog_build_hours": round(build / 3600, 1),
            "disk_gib": disk, "memory_by_setting": mem, "rate_assumed": rate,
            "longest_cell_min": round(max(t for _, t in rows) / 60, 1)}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["matrix"]:
        print(json.dumps(build_matrix(), indent=1))
    elif argv[:1] == ["estimate"]:
        m = json.loads(Path(argv[1]).read_text())
        print(json.dumps(estimate(m, float(argv[2]) if len(argv) > 2 else None), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
