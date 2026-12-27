"""vLLM and SGLang behind bench.p0run's Driver, and the command that runs matrices/p0.json on the GPU.

First run on a GPU 2026-12-23 (RTX 5080, vLLM 0.35.0, SGLang 0.5.23): docs/P0.md "Seen on the running engines".

    source env.sh
    .venv-bench/bin/python -m bench.p0engine matrices/p0.json --stage 1 --deadline 21:35

Registration (named in every row):
  load_api   every adapter is registered through the engine's load endpoint before the clock starts. On
             vLLM that reads the adapter into the host cache, so the catalog is not cold: cold cells there
             use
  resolver   vLLM's filesystem resolver: an unknown model name is looked up as a directory under the
             catalog and loaded on the request path.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import json
import os
import threading
import time
from pathlib import Path

from . import canary as K
from . import guard as G
from . import p0 as P
from .catalog import WEIGHTS
from .engines.base import EngineConfig, make_engine
from .loadgen.runner import run_plan
from .p0run import Driver, EventLog, Unservable, headline, run_matrix

GUARD = G.GuardThresholds()


# ---- a card shared with a model that stays loaded (P0_SHARED_GPU=1, scripts/p0/server.sh) -----------------
# bench/guard.py was made for a desktop next to the engine: at most 3 GiB of foreign memory before launch, and
# foreign utilization seen only in idle windows before and after a run. Next to a model that stays loaded
# (tens of GiB, idle) two things change, both here and not in the guard: (1) the pre-launch memory cap is the
# neighbours' resident memory plus the guard's own cap, everything else as before (60 s with utilization at
# most 5 %); (2) while a run is in flight NVML's per-process utilization is read every second, and a run in
# which a process outside our engine's process group used the GPU is invalid. NVML answers "not found" while
# no process works, and one sample per process otherwise (seen 2026-12-25, driver 595, native Linux).
def shared_gpu() -> bool:
    return os.environ.get("P0_SHARED_GPU") == "1"


def neighbour_mib() -> tuple[int, int]:
    """(MiB held by compute processes on the card, how many): called before our engine starts."""
    nv, h = G._handle()
    procs = nv.nvmlDeviceGetComputeRunningProcesses(h)
    return sum((p.usedGpuMemory or 0) // 2**20 for p in procs), len(procs)


def new_foreign(seen: dict, samples: list, ours) -> list:
    """Pure. samples: (pid, time stamp, utilization %) as NVML returns them, the latest per process; seen: pid ->
    the stamp of the last poll (updated). Returns (pid, utilization) of every process that is not ours and has a
    sample newer than the last poll with utilization above zero."""
    out = []
    for pid, stamp, util in samples:
        if seen.get(pid) != stamp and util > 0 and not ours(pid):
            out.append((pid, util))
        seen[pid] = stamp
    return out


def probe_warm_body(model: str, fields: dict | None) -> dict:
    """A short base-model request with the fields a canary probe carries (top log-probabilities), sent once
    after the engine is ready and before any clock starts. The first request with logprobs in the life of a
    vLLM 0.35.0 server stalls its API process once, for about 0.13 s, and a stream that starts in that moment
    gets its first 8 to 10 tokens in one chunk (seen 2026-12-25: one such request in two of three scored runs,
    each right after the run's first probe). It names no adapter, so a cold cell stays cold."""
    f = dict(fields or {})
    probe = f.pop("_probe_fields", None) or K.REQUEST_FIELDS
    return {"model": model, "prompt": list(range(1000, 1016)), "max_tokens": 8, "min_tokens": 8, "ignore_eos": True,
            "temperature": 0.0, "stream": True, **f, **probe}


class NeighbourWatch(threading.Thread):
    def __init__(self, engine_pgid: int | None, period_s: float = 1.0):
        super().__init__(daemon=True)
        self.pgid, self.period_s, self.hits, self.seen, self.polls = engine_pgid, period_s, [], {}, 0
        self._halt = threading.Event()
        self._poll(record=False)                 # what is in NVML's buffer from before the run is not counted

    def _ours(self, pid: int) -> bool:
        try:
            return pid == os.getpid() or (self.pgid is not None and os.getpgid(pid) == self.pgid)
        except OSError:
            return False

    def _poll(self, record: bool = True):
        nv, h = G._handle()
        try:
            samples = [(x.pid, x.timeStamp, x.smUtil) for x in nv.nvmlDeviceGetProcessUtilization(h, 0)]
        except nv.NVMLError_NotFound:
            samples = []
        hits = new_foreign(self.seen, samples, self._ours)
        if record:
            self.polls += 1
            self.hits.extend(hits)

    def run(self):
        while not self._halt.wait(self.period_s):
            self._poll()

    def stop(self) -> list[str]:
        self._halt.set()
        self.join(timeout=5)
        self._poll()
        if not self.hits:
            return []
        return [f"{len({p for p, _ in self.hits})} other process(es) used the GPU during the run "
                f"({len(self.hits)} samples, up to {max(u for _, u in self.hits)} %): the card is shared"]


# ---- a neighbour that must not wait for us (P0_NEIGHBOUR_SLOTS_URL) -------------------------------------
# The model that shares the card answers people. NVML shows its work only after the fact (one sample a second),
# and a cell that goes on next to it both slows its answers and is thrown away afterwards. Its server
# (llama.cpp) says in /slots whether a slot is at work; with P0_NEIGHBOUR_SLOTS_URL set this is read every
# 0.1 s: no engine of ours starts until the slots were idle for P0_NEIGHBOUR_QUIET_S (default 120 s), and the
# moment one is at work during a run the run is abandoned and our engine is shut down (the cell fails as
# foreign load and is run again later; nothing is paused or resumed, so no stall can hide in a latency).
# Only the busy flag is read: /slots can carry prompts, nothing of it is kept or logged.
def slots_busy(payload) -> bool:
    """Pure. True when any slot of a llama.cpp /slots answer is at work."""
    return any(bool(x.get("is_processing")) or x.get("state") not in (None, 0, "idle") for x in payload if isinstance(x, dict))


class SlotsWatch(threading.Thread):
    def __init__(self, url: str, period_s: float = 0.1, read=None):
        super().__init__(daemon=True)
        self.url, self.period_s, self.read = url, period_s, read or self._read
        self.tripped, self._halt = threading.Event(), threading.Event()
        self.polls = self.unread = 0

    def _read(self) -> bool:
        import urllib.request
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with op.open(self.url, timeout=2) as r:
            return slots_busy(json.loads(r.read(20_000_000)))

    def look(self) -> bool | None:
        """True busy, False idle, None when the neighbour cannot be seen."""
        try:
            busy = bool(self.read())
        except Exception:
            self.unread += 1
            return None
        self.polls += 1
        return busy

    def run(self):
        blind = 0
        while not self._halt.wait(self.period_s):
            b = self.look()
            blind = blind + 1 if b is None else 0
            if b or blind * self.period_s > 5:           # at work, or unseen for 5 s: we do not run blind
                self.tripped.set()
                return

    def stop(self):
        self._halt.set()
        self.join(timeout=5)

    def wait_quiet(self, quiet_s: float, limit_s: float) -> bool:
        """True once the slots were idle for quiet_s in a row; False after limit_s without that."""
        t0 = idle_since = time.monotonic()
        while time.monotonic() - t0 < limit_s:
            if self.look() is not False:
                idle_since = time.monotonic()
            elif time.monotonic() - idle_since >= quiet_s:
                return True
            time.sleep(max(self.period_s, 0.5))
        return False


def slots_url() -> str | None:
    return os.environ.get("P0_NEIGHBOUR_SLOTS_URL") or None


async def run_unless(coro, tripped: threading.Event, period_s: float = 0.05):
    """Await coro; if `tripped` is set first, cancel it and return None."""
    task = asyncio.ensure_future(coro)
    while not task.done():
        if tripped.is_set():
            task.cancel()
            try:
                await task
            except BaseException:                        # noqa: BLE001  (the cancelled run's own errors do not matter)
                pass
            return None
        await asyncio.wait({task}, timeout=period_s)
    return task.result()


# + VLLM_LORA_RESOLVER_CACHE_DIR=<catalog>. Seen on vLLM 0.35.0 (2026-12-23, RTX 5080):
# - the resolver compares the adapter's base_model_name_or_path with the model the server was started with, and
#   with HF_HUB_OFFLINE=1 vLLM replaces the model id by its local snapshot path, so every adapter is refused
#   (HTTP 404, "The model `lora0000` does not exist"). The resolver cells therefore run with HF_HUB_OFFLINE=0
#   (the model is cached; the server asks the Hub for file metadata at start).
# - the resolver's abs(hash(name)) id is overwritten by a counter in the API server (serving.py, resolve_lora:
#   `lora_request.lora_int_id = unique_id`), in the order of the INFO lines "Resolved and loaded LoRA adapter
#   '<name>' using FilesystemResolver"; bench.p0.load_events counts those lines.
RESOLVER_ENV = {"VLLM_PLUGINS": "lora_filesystem_resolver", "HF_HUB_OFFLINE": "0"}
HOST_RAM_SHARE = 0.75        # SGLang: share of physical memory a loaded catalog may take
# Token texts come back; canary.text_parser maps them to ids. skip_special_tokens must be off: with the default
# a special token in the top list (seen: <|im_end|>, id 151645, second of a reference's five) has no text, cannot
# be mapped, and the own probe fails with a missing reference token (SGLang 0.5.23, 2026-12-23).
SGLANG_PROBE_FIELDS = {"logprobs": K.K_REQUEST, "skip_special_tokens": False}


class EngineDriver(Driver):
    def __init__(self, matrix: dict, manifest: dict, catalog_dir: Path, results_root: Path, text_ids: dict | None = None):
        self.matrix, self.manifest, self.catalog_dir, self.results_root = matrix, manifest, Path(catalog_dir), Path(results_root)
        self.engine, self.run_dir, self.registration = None, None, None
        self.text_ids, self._ids, self._row = text_ids, None, {}

    def config(self, cell, adapters) -> EngineConfig:
        d, eng = self.matrix["defaults"], self.matrix["engines"][cell["engine"]]
        ec = EngineConfig(model=self.manifest["base_model"], max_lora_rank=self.manifest["max_rank"],
                          lora_target_modules=self.manifest["target_modules"])
        for k, v in {**d["engine_config"], **cell["engine_config"]}.items():
            setattr(ec, k, v)
        ec.engine_venv = eng.get("engine_venv")
        self.registration = eng["registration"]
        self._row = {"host_cap_asked": ec.max_cpu_loras, "host_cap_used": ec.max_cpu_loras}
        if cell["engine"] == "sglang":
            # SGLang (v0.5.23 and v1.0.1) serves only adapters loaded in host memory and unloads the surplus above
            # the cap, which a request then cannot name: the cap must be the catalog. The matrix's host setting
            # therefore applies to vLLM only, and the row says what was used.
            ec.max_cpu_loras = max(ec.max_cpu_loras, len(adapters))
            self._row.update(host_cap_used=ec.max_cpu_loras, note="every adapter is in host memory before the clock "
                             "starts; cold means cold for the GPU slots, not for the disk")
            need = sum(Path(p, WEIGHTS).stat().st_size for p in adapters.values())
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            if need > HOST_RAM_SHARE * ram:
                raise Unservable(f"SGLang keeps every loaded adapter in host memory: this catalog is {need / 2**30:.1f} GiB, "
                                 f"the host has {ram / 2**30:.1f} GiB and {HOST_RAM_SHARE:.0%} of it is the limit")
        return ec

    def start(self, cell, adapters):
        ec = self.config(cell, adapters)
        # slot loads and evictions are DEBUG lines on both engines (P.ENGINE_LOAD_PATTERNS, docs/P0.md "Engine facts")
        self.load_patterns = cell["engine"] if cell["engine"] in P.ENGINE_LOAD_PATTERNS else None
        if cell["engine"] == "vllm":
            ec.extra_env = {**ec.extra_env, "VLLM_LOGGING_LEVEL": "DEBUG"}
        elif cell["engine"] == "sglang":
            ec.extra_args = [*ec.extra_args, "--log-level", "debug"]
        if self.registration == "resolver":
            ec.extra_env = {**ec.extra_env, **RESOLVER_ENV, "VLLM_LORA_RESOLVER_CACHE_DIR": str(self.catalog_dir.resolve())}
        self.run_dir = self.results_root / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{cell['engine']}_p0-{cell['id']}"
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.engine = make_engine(cell["engine"], ec, self.run_dir)
        # A card shared with a model that stays loaded (P0_SHARED_GPU=1 on the server): no engine starts unless
        # this much memory is free, so the neighbour is never squeezed. scripts/p0/server.sh sets 20 GiB.
        need_gib = float(os.environ.get("P0_MIN_FREE_GIB") or 0)
        if need_gib:
            g = G.gpu_sample()
            free_gib = (g["total_mib"] - g["used_mib"]) / 1024
            if free_gib < need_gib:
                raise SystemExit(f"{free_gib:.1f} GiB of GPU memory free, {need_gib:g} required before an engine starts: stopped")
        th = GUARD
        if shared_gpu():                         # the neighbour's resident memory is allowed; its work is not
            mib, n = neighbour_mib()
            th = dataclasses.replace(GUARD, foreign_mem_abs_max_mib=GUARD.foreign_mem_abs_max_mib + mib)
            self.engine.info["shared_gpu"] = {"neighbour_mib": mib, "neighbour_processes": n,
                                              "prelaunch_cap_mib": th.foreign_mem_abs_max_mib}
        if slots_url():                          # the neighbour answers people: start only after it was idle a while
            quiet = float(os.environ.get("P0_NEIGHBOUR_QUIET_S") or 120)
            if not SlotsWatch(slots_url()).wait_quiet(quiet, limit_s=float(os.environ.get("P0_NEIGHBOUR_WAIT_S") or 1800)):
                raise G.CellSkip(f"pre-launch guard: the neighbour's slots were not idle for {quiet:g} s in a row")
        cal = G.calibrate(th)
        if cal["tripped"]:
            raise G.CellSkip("pre-launch guard: " + "; ".join(cal["reasons"]))
        self.engine.info["guard_calibration"] = cal
        self.engine.launch()
        self.engine.wait_ready()
        self.leave_if_neighbour_works("while our engine was starting")
        if cell["engine"] == "vllm":             # its warm-up activates dummy adapters 1..max_loras before it is ready
            self.events_not_before = float(int(time.time()))
        if self.registration == "load_api":
            self.engine.register_adapters(adapters)
        self.base_url = self.engine.base_url
        self.warm_probe_path()
        self.engine.info["guard_ref_used_mib"] = max(x["used_mib"] for x in G.idle_window(GUARD))

    def kill_engine(self):
        """At once, not politely: the neighbour is answering a person. SIGKILL to the engine's process group
        (the driver frees the card's memory), then the usual shutdown for the bookkeeping."""
        import signal
        try:
            if self.engine.proc is not None and self.engine.proc.poll() is None:
                os.killpg(self.engine.proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        self.engine.shutdown()

    def leave_if_neighbour_works(self, when: str):
        if slots_url() and SlotsWatch(slots_url()).look() is not False:
            self.kill_engine()
            raise G.CellSkip(f"foreign-load guard: the neighbour's slot was at work (or unseen) {when}: engine shut down")

    def warm_probe_path(self):
        import urllib.request
        body = probe_warm_body(self.model_field(None), self.request_fields())
        req = urllib.request.Request(f"{self.base_url}/v1/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:      # an HTTP error raises: the cell fails, it does not run blind
            n = len(r.read())
        self.engine.info["probe_path_warmed"] = {"bytes": n, "fields": sorted(k for k in body if k not in ("model", "prompt"))}

    def stop(self):
        if self.engine is None:
            return
        self.engine.shutdown()
        (self.run_dir / "engine.json").write_text(json.dumps(self.engine.info, indent=1, default=str))

    def model_field(self, adapter):
        return self.engine.model_field(adapter)

    def request_fields(self):
        f = dict(self.engine.extra_request_fields() or {})
        if self.engine.name == "sglang":
            f["_probe_fields"] = SGLANG_PROBE_FIELDS
        return f or None

    def id_names(self):
        return self._ids

    def log_lines(self):
        log = self.run_dir / self.engine.log_name
        return log.read_text(errors="replace").splitlines() if log.exists() else []

    def describe(self):
        i = self.engine.info
        return {"engine": self.engine.name, "version": self.matrix["engines"][self.engine.name]["version"],
                "cmd": i.get("cmd"), "env": i.get("env_overrides"), "registration": self.registration,
                "prefix_cache": "off", "knobs": i.get("mapped_knobs"), "run_dir": str(self.run_dir), **self._row}

    def run(self, plan, spec):
        pre = G.idle_window(GUARD)
        pgid = self.engine.proc.pid if self.engine.proc else None
        mon = G.Monitor(engine_pgid=pgid)
        watch = NeighbourWatch(pgid) if shared_gpu() else None
        slots = SlotsWatch(slots_url()) if slots_url() else None
        mon.start()
        if watch:
            watch.start()
        if slots:
            slots.start()
        try:
            parse = K.text_parser(self.text_ids) if self.engine.name == "sglang" and self.text_ids else None
            job = run_plan(plan, spec, self.base_url, self.model_field, self.request_fields(), parse_probe=parse)
            out = asyncio.run(run_unless(job, slots.tripped) if slots else job)
        finally:
            mon.stop()
            foreign = watch.stop() if watch else []
            if slots:
                slots.stop()
        if out is None:                          # the neighbour started to work: leave the card to it at once
            self.kill_engine()
            raise G.CellSkip("foreign-load guard: the neighbour's slot went to work during the run: "
                             "run abandoned, engine shut down")
        recs, meta = out
        post = G.idle_window(GUARD)
        v = G.evaluate(pre + mon.gpu + post, ref_used_mib=self.engine.info.get("guard_ref_used_mib"),
                       swing_mib=self.engine.info["guard_calibration"]["swing_mib"], th=GUARD, idle_windows=[pre, post])
        if watch:
            meta = {**(meta or {}), "shared_gpu_polls": watch.polls, "shared_gpu_foreign_samples": len(watch.hits)}
        return recs, meta, ["foreign-load guard: " + r for r in (v["reasons"] if v["tripped"] else []) + foreign]


def smoke_matrix(matrix: dict, seconds: float = 60.0, catalog: str | None = None, rate: float | None = None,
                 allow_underpowered: bool = False) -> dict:
    """The same chain at a fraction of the time: per engine the T-32 reference (the matched rate needs both)
    and one warm and one cold cell of the 128-adapter workload, reference setting, one seed. Its numbers are
    not results."""
    m = copy.deepcopy(matrix)
    d = m["defaults"]
    d["duration_s"] = seconds
    d["warm"].update(window_s=20.0, max_windows=12)
    d["goodput"].update(duration=30, max_probes=5)
    d["probe_fraction"] = 0.10                           # short runs: enough probes for every probe class
    if rate:                                             # wiring only: a short search
        d["goodput"].update(duration=20, max_probes=3)
    d["allow_underpowered_canary"] = allow_underpowered  # only to test the wiring with a table that was refused
    keep = []
    for c in m["cells"]:
        if c["profile"] != "census" or c["setting"] != m["cells"][0]["setting"]:
            continue
        if (c["workload"] == "t32" and c["state"] == "warm") or (
                c["workload"] == "n128" and (c["state"] == "warm" or c["id"].endswith("-cold-s0"))):
            if rate and c["workload"] == "t32":          # an assumed rate: no reference cells
                continue
            c["seeds"] = c["seeds"][:1]
            if catalog:
                c["adapters"] = catalog
            keep.append(c)
    m["cells"], m["name"] = keep, "p0-smoke"
    return m


def main(argv=None):
    from transformers import AutoTokenizer

    from .catalog import load_manifest, verify
    from .loadgen.prompts import ordinary_token_ids
    from .repo_env import REPO, require_repo_env
    require_repo_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix", type=Path)
    ap.add_argument("--stage", type=int)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--deadline", help="local HH:MM; no cell starts that the estimate says would end after it")
    ap.add_argument("--smoke", action="store_true", help="six short cells on both engines; exit 1 unless all are valid")
    ap.add_argument("--smoke-catalog", help="smoke only: a smaller catalog directory (at least 128 adapters) with its table")
    ap.add_argument("--smoke-rate", type=float, help="smoke only: assume this matched rate (req/s) and skip the T-32 "
                    "reference cells")
    ap.add_argument("--smoke-seconds", type=float, default=60.0)
    ap.add_argument("--smoke-resume", type=Path, help="smoke only: continue the event log of an earlier smoke (its "
                    "finished cells are kept, a failed cell is tried once more, as in the full matrix)")
    ap.add_argument("--allow-underpowered", action="store_true", help="smoke only: accept a canary table marked "
                    "underpowered (wiring test; the first canary design needed it, the second does not)")
    ap.add_argument("--headline", action="store_true", help="print goodput retained against T-32 from the event log")
    a = ap.parse_args(argv)
    matrix = json.loads(a.matrix.read_text())
    if a.headline:
        print(json.dumps(headline(matrix, EventLog(a.matrix.parent / f"{matrix['name']}.events.jsonl")), indent=1))
        return
    if a.smoke:
        matrix = smoke_matrix(matrix, a.smoke_seconds, a.smoke_catalog, a.smoke_rate, a.allow_underpowered)
    catalogs, manifests = {}, {}
    for profile in {c["profile"] for c in matrix["cells"]}:
        cdir = REPO / next(c["adapters"] for c in matrix["cells"] if c["profile"] == profile)
        print(profile, json.dumps(verify(cdir, check_hashes=False)), flush=True)
        manifests[profile] = load_manifest(cdir)
        catalogs[profile] = (cdir, json.loads((cdir / "canary.json").read_text()))
    tok = AutoTokenizer.from_pretrained(matrix["defaults"]["base_model"])
    vocab = ordinary_token_ids(tok)
    text_ids = K.token_texts(tok, range(len(tok)))       # SGLang's completions endpoint keys logprobs by token text
    shared = {i for ids in text_ids.values() if len(ids) > 1 for i in ids}
    for profile, (cdir, table) in catalogs.items():      # a canary token must be named by its text without doubt
        bad = [n for n, e in table["entries"].items() if e.get("token") in shared]
        if bad and any(c["engine"] == "sglang" and c["profile"] == profile for c in matrix["cells"]):
            raise SystemExit(f"{cdir}: the canary token of {len(bad)} adapters (e.g. {bad[0]}) shares its text with "
                             f"another token: SGLang's top list cannot name it")
    stamp = time.strftime("-%Y%m%dT%H%M%SZ", time.gmtime()) if a.smoke else ""
    events = EventLog(a.smoke_resume if a.smoke and a.smoke_resume else a.matrix.parent / f"{matrix['name']}{stamp}.events.jsonl")
    if a.smoke and a.smoke_rate:
        events.add(event="matched_rate", matched={"rate": a.smoke_rate, "source": "assumed for the smoke, not searched"})
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    res = run_matrix(matrix, lambda c: EngineDriver(matrix, manifests[c["profile"]], catalogs[c["profile"]][0], REPO / "results",
                                                    text_ids),
                     catalogs, vocab, events, REPO / "results", stage=None if a.smoke else a.stage, only=a.only,
                     host_ram_bytes=ram, deadline=a.deadline)
    print(json.dumps({k: {"valid": v["valid"], "reasons": v["invalid_reasons"][:3], "deferred": v.get("deferred")}
                      for k, v in res.items()}, indent=1))
    if a.smoke:                                          # passed = every cell of the smoke has a valid result in the log
        left = [c["id"] for c in matrix["cells"] if not events.last("cell_done", c["id"])]
        failed = sorted({e["cell"] for e in events.events if e.get("event") == "cell_failed"})
        print(json.dumps({"smoke_cells": len(matrix["cells"]), "not_valid": left, "failed_at_least_once": failed}))
        if left or not matrix["cells"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
