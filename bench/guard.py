"""Foreign-load guard (docs/DESIGN.md, "Foreign-load guard").

The stage-0 GPU is shared with a Windows host (desktop, sometimes games). On WSL2 NVML lists no
processes, so foreign GPU memory is inferred: foreign = total used - engine footprint, where the
engine footprint is measured at ready (both engines preallocate weights, KV and LoRA slots, so it
is constant afterwards; the guard records total used so any engine growth would show up too).

GPU utilization cannot be attributed while the engine is busy, so foreign utilization is checked
in idle windows: before launch, and before and after every probe (engine idle, nothing in flight).
Host CPU not attributable to the engine process group or this client is recorded (with steal
time) but does not gate validity.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

TICK = os.sysconf("SC_CLK_TCK")


@dataclass
class GuardThresholds:
    foreign_mem_abs_max_mib: int = 3072     # pre-launch: total used with no engine of ours (desktop seen at 1.5-2.6 GiB; was 2560 until 2026-11-26, C35)
    margin_mib: int = 768                   # memory limits are  desktop swing + margin  (256 from 2026-11-24; 768 from 2026-11-26, C43)
    idle_util_max_pct: float = 5.0          # GPU utilization while our engine is idle
    calibration_s: float = 60.0             # idle desktop sample before each cell, no engine of ours running
    idle_settle_s: float = 1.5              # NVML utilization is a trailing average; let our own work age out first
    idle_window_s: float = 3.0
    mem_retry_wait_s: float = 60.0          # C43: a memory-only trip (utilization 0-5 %) invalidates the probe; wait, retry
    mem_retries: int = 3                    #      up to this many times, then skip the cell (the chain continues)
    util_quiet_s: float = 60.0              # C43: after a utilization trip, retry once utilization has been <= the limit
    util_persist_s: float = 600.0           #      this long; still busy after util_persist_s -> stop (chain waits, resumes)


class GuardTripped(RuntimeError):
    """Foreign load that persisted (utilization) or could not be retried away: the matrix stops (exit 3) and the
    night chain waits for 10 idle minutes before resuming it (C43)."""


class CellSkip(RuntimeError):
    """C43: memory-only trips kept recurring after the retries; this cell is skipped, the matrix continues."""


def wait_util_quiet(th: GuardThresholds, period_s: float = 1.0) -> dict:
    """C43: poll until utilization has stayed <= th.idle_util_max_pct for th.util_quiet_s in a row (our engine is
    idle while this runs). Gives up after th.util_persist_s. Returns {"quiet": bool, "waited_s": ...}."""
    t0 = time.time()
    run_start = None
    while time.time() - t0 < th.util_persist_s:
        u = gpu_sample()["util_pct"]
        now = time.time()
        if u <= th.idle_util_max_pct:
            run_start = run_start or now
            if now - run_start >= th.util_quiet_s:
                return {"quiet": True, "waited_s": round(now - t0, 1)}
        else:
            run_start = None
        time.sleep(period_s)
    return {"quiet": False, "waited_s": round(time.time() - t0, 1)}


# ------------------------------------------------------------------ sampling --------------
_nvml = None


def _handle():
    global _nvml
    if _nvml is None:
        import pynvml
        pynvml.nvmlInit()
        _nvml = (pynvml, pynvml.nvmlDeviceGetHandleByIndex(0))
    return _nvml


def gpu_sample() -> dict:
    nv, h = _handle()
    m = nv.nvmlDeviceGetMemoryInfo(h)
    u = nv.nvmlDeviceGetUtilizationRates(h)
    return {"t": time.time(), "used_mib": m.used // 2**20, "total_mib": m.total // 2**20, "util_pct": u.gpu}


def _proc_cpu_ticks(engine_pgid: int | None, me: int) -> tuple[int, int]:
    """(engine ticks, this process's ticks) in ONE pass over /proc. The pass runs in the Monitor thread once a
    second while the load generator sends from the main thread: on a host with a thousand processes two Python
    passes took tens of milliseconds of the interpreter lock per second and made about 6 % of the sends late by
    5-12 ms (the server, 2026-12-25: every stage-1 cell failed on the send-lag gate). So: one pass, os.scandir, and the
    engine's group is skipped entirely when there is none."""
    eng = cli = 0
    try:
        with open(f"/proc/{me}/stat") as fh:
            f = fh.read().rsplit(")", 1)[1].split()
        cli = int(f[11]) + int(f[12])
    except (OSError, IndexError, ValueError):
        pass
    if engine_pgid is None:
        return 0, cli
    with os.scandir("/proc") as it:
        for e in it:
            if not e.name.isdigit():
                continue
            try:
                with open(f"/proc/{e.name}/stat") as fh:
                    f = fh.read().rsplit(")", 1)[1].split()
                if int(f[2]) == engine_pgid:
                    eng += int(f[11]) + int(f[12])
            except (OSError, IndexError, ValueError):
                pass
    return eng, cli


def cpu_sample(engine_pgid: int | None) -> dict:
    """Cumulative CPU ticks: whole host (busy, steal), our engine's process group, this process."""
    v = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    user, nice, system, idle, iowait, irq, softirq, steal = (v + [0] * 8)[:8]
    me = os.getpid()
    eng, cli = _proc_cpu_ticks(engine_pgid, me)
    return {"t": time.time(), "mono": time.monotonic(), "busy": user + nice + system + irq + softirq, "steal": steal,
            "all": user + nice + system + idle + iowait + irq + softirq + steal, "engine": eng, "client": cli}


def cpu_rates(a: dict, b: dict) -> dict:
    """Cores of CPU used between two cpu_samples, split by attribution; steal as a share of all time."""
    # monotonic: the WSL2 wall clock can step backwards on a host resync (2026-11-26 KeyError crash)
    dt = b.get("mono", b["t"]) - a.get("mono", a["t"])
    if dt <= 0:
        return {}
    busy = (b["busy"] - a["busy"]) / TICK / dt
    eng = (b["engine"] - a["engine"]) / TICK / dt
    cli = (b["client"] - a["client"]) / TICK / dt
    d_all = b["all"] - a["all"]
    return {"host_busy_cores": round(busy, 3), "engine_cores": round(eng, 3), "client_cores": round(cli, 3),
            "foreign_cores": round(max(0.0, busy - eng - cli), 3),
            "steal_pct": round(100 * (b["steal"] - a["steal"]) / d_all, 3) if d_all > 0 else 0.0}


# ------------------------------------------------------------------ evaluation (pure) -----
def mem_limit_mib(swing_mib: int, th: GuardThresholds) -> int:
    """Allowed memory rise above a reference: the desktop's own measured swing plus a margin."""
    return int(swing_mib) + th.margin_mib


def evaluate(gpu: list[dict], ref_used_mib: int | None, swing_mib: int, th: GuardThresholds,
             idle_windows: list[list[dict]] | None = None) -> dict:
    """Decide whether foreign load contaminated a probe. Pure function of the samples.

    ref_used_mib: total GPU memory in use with our engine warmed up and idle (engine + desktop). Engines
    allocate a few hundred MiB more once they serve requests (stage 0: +300-400 MiB after 'ready'), so the
    reference is taken after warmup; None (during warmup) skips the memory test.
    swing_mib: max - min of the desktop's own usage in the 60 s pre-launch calibration window.
    """
    reasons = []
    growth = None
    mem_trip = util_trip = False
    limit = mem_limit_mib(swing_mib, th)
    if ref_used_mib is not None and gpu:
        growth = max(x["used_mib"] for x in gpu) - ref_used_mib
        if growth > limit:
            mem_trip = True
            reasons.append(f"GPU memory in use grew {growth} MiB above the post-warmup reference ({ref_used_mib} MiB) "
                           f"> limit {limit} MiB (desktop swing {swing_mib} + margin {th.margin_mib})")
    idle_max = []
    for w in idle_windows or []:
        if w:
            m = max(x["util_pct"] for x in w)
            idle_max.append(m)
            if m > th.idle_util_max_pct:
                util_trip = True
                reasons.append(f"GPU utilization {m}% while our engine was idle > {th.idle_util_max_pct}%")
    return {"tripped": bool(reasons), "reasons": reasons, "mem_tripped": mem_trip, "util_tripped": util_trip,
            "mem_growth_over_ref_mib": growth, "mem_limit_mib": limit,
            "mem_change_min_mib": (min(x["used_mib"] for x in gpu) - ref_used_mib) if (ref_used_mib is not None and gpu) else None,
            "used_mib_max": max((x["used_mib"] for x in gpu), default=None), "idle_util_max_pct": idle_max,
            "n_gpu_samples": len(gpu)}


def summarize_calibration(samples: list[dict], th: GuardThresholds) -> dict:
    """Pure: desktop noise band from idle samples taken with no engine of ours running."""
    used = [x["used_mib"] for x in samples]
    util = max(x["util_pct"] for x in samples)
    lo, hi = min(used), max(used)
    reasons = []
    if hi > th.foreign_mem_abs_max_mib:
        reasons.append(f"{hi} MiB of GPU memory in use before launch > {th.foreign_mem_abs_max_mib} MiB")
    if util > th.idle_util_max_pct:
        reasons.append(f"GPU utilization {util}% before launch > {th.idle_util_max_pct}%")
    return {"tripped": bool(reasons), "reasons": reasons, "mem_tripped": hi > th.foreign_mem_abs_max_mib,
            "util_tripped": util > th.idle_util_max_pct, "used_min_mib": lo, "used_max_mib": hi,
            "swing_mib": hi - lo, "baseline_mib": hi, "util_pct_max": util,
            "foreign_mem_mib": hi, "foreign_mem_abs_max_mib": th.foreign_mem_abs_max_mib,
            "mem_limit_mib": mem_limit_mib(hi - lo, th), "n_samples": len(samples)}


def calibrate(th: GuardThresholds, period_s: float = 0.25) -> dict:
    """60 s idle sample before a cell (no engine of ours running). Baseline = window maximum."""
    out, t_end = [], time.time() + th.calibration_s
    while time.time() < t_end:
        out.append(gpu_sample())
        time.sleep(period_s)
    return {**summarize_calibration(out, th), "samples": out, "thresholds": asdict(th)}


def postrun_verdict(samples: list[dict], baseline_mib: int, swing_mib: int, th: GuardThresholds) -> dict:
    """Pure: after our engine has exited, anything persistently above the baseline is foreign.
    Uses the window minimum (memory a game holds persists; compositor spikes do not)."""
    used = min(x["used_mib"] for x in samples)
    residual = used - baseline_mib
    limit = mem_limit_mib(swing_mib, th)
    reasons = []
    if residual > limit:
        reasons.append(f"{residual} MiB more GPU memory in use after our engine exited than the pre-launch baseline "
                       f"({baseline_mib} MiB) > limit {limit} MiB (desktop swing {swing_mib} + margin {th.margin_mib})")
    util = max(x["util_pct"] for x in samples)
    if util > th.idle_util_max_pct:
        reasons.append(f"GPU utilization {util}% after our engine exited > {th.idle_util_max_pct}%")
    return {"tripped": bool(reasons), "reasons": reasons, "mem_tripped": residual > limit,
            "util_tripped": util > th.idle_util_max_pct, "residual_mib": residual, "mem_limit_mib": limit,
            "util_pct_max": util}


def postrun_check(baseline_mib: int, swing_mib: int, th: GuardThresholds) -> dict:
    w = idle_window(th)
    return {**postrun_verdict(w, baseline_mib, swing_mib, th), "samples": w}


def idle_window(th: GuardThresholds, period_s: float = 0.25) -> list[dict]:
    time.sleep(th.idle_settle_s)
    out, t_end = [], time.time() + th.idle_window_s
    while time.time() < t_end:
        out.append(gpu_sample())
        time.sleep(period_s)
    return out


class Monitor(threading.Thread):
    """Samples GPU every `period_s` and CPU attribution during a probe."""

    def __init__(self, engine_pgid: int | None, period_s: float = 1.0):
        super().__init__(daemon=True)
        self.engine_pgid, self.period_s = engine_pgid, period_s
        self.gpu: list[dict] = []
        self.cpu: list[dict] = []
        self._halt = threading.Event()

    def run(self):
        prev = cpu_sample(self.engine_pgid)
        while not self._halt.wait(self.period_s):
            self.gpu.append(gpu_sample())
            cur = cpu_sample(self.engine_pgid)
            self.cpu.append({"t": cur["t"], **cpu_rates(prev, cur)})
            prev = cur

    def stop(self):
        self._halt.set()
        self.join(timeout=5)


def cpu_summary(cpu: list[dict]) -> dict:
    cpu = [c for c in cpu if "host_busy_cores" in c]   # drop zero-length intervals (cpu_rates returned {})
    if not cpu:
        return {}
    keys = ("host_busy_cores", "engine_cores", "client_cores", "foreign_cores", "steal_pct")
    return {k: {"mean": round(sum(c[k] for c in cpu) / len(cpu), 3), "max": max(c[k] for c in cpu)} for k in keys}
