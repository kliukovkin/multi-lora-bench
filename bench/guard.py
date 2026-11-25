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
    foreign_mem_abs_max_mib: int = 2560     # pre-launch: total used with no engine of ours (desktop seen at 1.5-2.2 GiB)
    in_run_growth_max_mib: int = 512        # during a probe: total used above the engine reference taken after warmup
    postrun_residual_max_mib: int = 256     # after our engine exits: total used above the pre-launch baseline
    idle_util_max_pct: float = 5.0          # GPU utilization while our engine is idle
    idle_settle_s: float = 1.5              # NVML utilization is a trailing average; let our own work age out first
    idle_window_s: float = 3.0


class GuardTripped(RuntimeError):
    """Raised when foreign load is detected; callers stop and report, never retry."""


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


def _proc_cpu_ticks(pid_filter) -> int:
    tot = 0
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            f = (p / "stat").read_text().rsplit(")", 1)[1].split()
            if pid_filter(int(p.name), int(f[2])):
                tot += int(f[11]) + int(f[12])
        except (OSError, IndexError, ValueError):
            pass
    return tot


def cpu_sample(engine_pgid: int | None) -> dict:
    """Cumulative CPU ticks: whole host (busy, steal), our engine's process group, this process."""
    v = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    user, nice, system, idle, iowait, irq, softirq, steal = (v + [0] * 8)[:8]
    me = os.getpid()
    eng = _proc_cpu_ticks(lambda pid, pgid: engine_pgid is not None and pgid == engine_pgid)
    cli = _proc_cpu_ticks(lambda pid, pgid: pid == me)
    return {"t": time.time(), "busy": user + nice + system + irq + softirq, "steal": steal,
            "all": user + nice + system + idle + iowait + irq + softirq + steal, "engine": eng, "client": cli}


def cpu_rates(a: dict, b: dict) -> dict:
    """Cores of CPU used between two cpu_samples, split by attribution; steal as a share of all time."""
    dt = b["t"] - a["t"]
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
def evaluate(gpu: list[dict], ref_used_mib: int | None, th: GuardThresholds,
             idle_windows: list[list[dict]] | None = None) -> dict:
    """Decide whether foreign load contaminated a probe. Pure function of the samples.

    ref_used_mib: total GPU memory in use with our engine warmed up and idle (engine memory + the
    desktop). Engines allocate a few hundred MiB more once they serve requests (stage 0: +300-400 MiB
    after 'ready'), so the reference is taken after warmup; None (during warmup) skips the memory test.
    """
    reasons = []
    growth = None
    if ref_used_mib is not None and gpu:
        growth = max(x["used_mib"] for x in gpu) - ref_used_mib
        if growth > th.in_run_growth_max_mib:
            reasons.append(f"GPU memory in use grew {growth} MiB above the post-warmup reference "
                           f"({ref_used_mib} MiB) > {th.in_run_growth_max_mib} MiB")
    idle_max = []
    for w in idle_windows or []:
        if w:
            m = max(x["util_pct"] for x in w)
            idle_max.append(m)
            if m > th.idle_util_max_pct:
                reasons.append(f"GPU utilization {m}% while our engine was idle > {th.idle_util_max_pct}%")
    return {"tripped": bool(reasons), "reasons": reasons, "mem_growth_over_ref_mib": growth,
            "used_mib_max": max((x["used_mib"] for x in gpu), default=None), "idle_util_max_pct": idle_max,
            "n_gpu_samples": len(gpu)}


def postrun_check(prelaunch_used_mib: int, th: GuardThresholds) -> dict:
    """After our engine has exited, anything above the pre-launch baseline is foreign. Attribution-free."""
    w = idle_window(th)
    used = min(x["used_mib"] for x in w)
    residual = used - prelaunch_used_mib
    reasons = []
    if residual > th.postrun_residual_max_mib:
        reasons.append(f"{residual} MiB more GPU memory in use after our engine exited than before launch "
                       f"> {th.postrun_residual_max_mib} MiB")
    util = max(x["util_pct"] for x in w)
    if util > th.idle_util_max_pct:
        reasons.append(f"GPU utilization {util}% after our engine exited > {th.idle_util_max_pct}%")
    return {"tripped": bool(reasons), "reasons": reasons, "residual_mib": residual, "util_pct_max": util, "samples": w}


def idle_window(th: GuardThresholds, period_s: float = 0.25) -> list[dict]:
    time.sleep(th.idle_settle_s)
    out, t_end = [], time.time() + th.idle_window_s
    while time.time() < t_end:
        out.append(gpu_sample())
        time.sleep(period_s)
    return out


def prelaunch_check(th: GuardThresholds) -> dict:
    """No engine of ours is running: everything on the GPU is foreign."""
    w = idle_window(th)
    used = max(s["used_mib"] for s in w)
    util = max(s["util_pct"] for s in w)
    reasons = []
    if used > th.foreign_mem_abs_max_mib:
        reasons.append(f"{used} MiB of GPU memory in use before launch > {th.foreign_mem_abs_max_mib} MiB")
    if util > th.idle_util_max_pct:
        reasons.append(f"GPU utilization {util}% before launch > {th.idle_util_max_pct}%")
    return {"tripped": bool(reasons), "reasons": reasons, "used_mib_max": used, "util_pct_max": util,
            "samples": w, "thresholds": asdict(th)}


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
    if not cpu:
        return {}
    keys = ("host_busy_cores", "engine_cores", "client_cores", "foreign_cores", "steal_pct")
    return {k: {"mean": round(sum(c[k] for c in cpu) / len(cpu), 3), "max": max(c[k] for c in cpu)} for k in keys}
