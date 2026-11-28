"""Night run 2026-11-27 (Goal 1) host/GPU telemetry sidecar: one JSON line every `--period` s until killed.

GPU (NVML): temperature, SM/memory/graphics clocks, power, energy counter, utilization, memory used, throttle
reasons, pstate, fan, process counts visible to WSL. Host (WSL2 VM): /proc/meminfo (free, available, page cache,
dirty, swap), loadavg, /proc/stat CPU busy/iowait/steal deltas, cpu MHz as reported by /proc/cpuinfo, PSI.

    .venv-bench/bin/python scripts/nightrun/telemetry.py results/nightrun-2026-11-27/telemetry.jsonl
"""
import json
import sys
import time

import pynvml as N

MEMKEYS = ("MemTotal", "MemFree", "MemAvailable", "Buffers", "Cached", "Dirty", "Writeback", "SwapTotal", "SwapFree",
           "Active(file)", "Inactive(file)", "Shmem")


def meminfo():
    out = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":", 1)
        if k in MEMKEYS:
            out[k] = int(v.split()[0]) // 1024          # MiB
    return out


def cpustat():
    f = open("/proc/stat").readline().split()[1:]
    return [int(x) for x in f]          # user nice system idle iowait irq softirq steal ...


def psi(kind):
    try:
        some = open(f"/proc/pressure/{kind}").readline().split()
        return float(some[1].split("=")[1])            # avg10
    except OSError:
        return None


def cpu_mhz():
    v = [float(l.split(":")[1]) for l in open("/proc/cpuinfo") if l.startswith("cpu MHz")]
    return {"mean": round(sum(v) / len(v), 1), "min": min(v), "max": max(v)} if v else None


def main():
    path, period = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    N.nvmlInit()
    h = N.nvmlDeviceGetHandleByIndex(0)
    prev = cpustat()
    with open(path, "a", buffering=1) as f:
        while True:
            t = time.time()
            g = {}
            for name, fn in (("temp_c", lambda: N.nvmlDeviceGetTemperature(h, N.NVML_TEMPERATURE_GPU)),
                             ("sm_mhz", lambda: N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_SM)),
                             ("mem_mhz", lambda: N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_MEM)),
                             ("gr_mhz", lambda: N.nvmlDeviceGetClockInfo(h, N.NVML_CLOCK_GRAPHICS)),
                             ("power_w", lambda: N.nvmlDeviceGetPowerUsage(h) / 1000),
                             ("energy_mj", lambda: N.nvmlDeviceGetTotalEnergyConsumption(h)),
                             ("util", lambda: N.nvmlDeviceGetUtilizationRates(h).gpu),
                             ("util_mem", lambda: N.nvmlDeviceGetUtilizationRates(h).memory),
                             ("mem_used_mib", lambda: N.nvmlDeviceGetMemoryInfo(h).used // 2**20),
                             ("throttle", lambda: N.nvmlDeviceGetCurrentClocksThrottleReasons(h)),
                             ("pstate", lambda: N.nvmlDeviceGetPerformanceState(h)),
                             ("fan_pct", lambda: N.nvmlDeviceGetFanSpeed(h)),
                             ("procs_compute", lambda: len(N.nvmlDeviceGetComputeRunningProcesses(h))),
                             ("procs_graphics", lambda: len(N.nvmlDeviceGetGraphicsRunningProcesses(h)))):
                try:
                    g[name] = fn()
                except Exception as e:  # recorded, not fatal
                    g[name] = f"err: {type(e).__name__}"
            cur = cpustat()
            d = [b - a for a, b in zip(prev, cur)]
            prev = cur
            tot = sum(d) or 1
            host = {"mem": meminfo(), "load1": float(open("/proc/loadavg").read().split()[0]),
                    "cpu_busy_pct": round(100 * (tot - d[3] - d[4]) / tot, 2), "cpu_iowait_pct": round(100 * d[4] / tot, 2),
                    "cpu_steal_pct": round(100 * d[7] / tot, 2) if len(d) > 7 else None, "cpu_mhz": cpu_mhz(),
                    "psi_cpu": psi("cpu"), "psi_mem": psi("memory"), "psi_io": psi("io")}
            f.write(json.dumps({"t": round(t, 2), "gpu": g, "host": host}) + "\n")
            time.sleep(max(0.0, period - (time.time() - t)))


if __name__ == "__main__":
    main()
