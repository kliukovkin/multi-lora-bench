"""NVML energy accounting (night run 2026-11-27, Goal 1b), off unless `bench.matrix --nvml-energy`.

Reads nvmlDeviceGetTotalEnergyConsumption (mJ since driver load) at the start and end of a measurement window,
and in parallel integrates nvmlDeviceGetPowerUsage sampled every 50 ms, so the two NVML sources can be compared
(on this WSL2 box the counter is inflated by frequent reads: unpolled it matches power.draw, read every 50 ms it
runs ~1.8x high; scripts/nightrun/nvml_counter_check.py). So the counter is read only at the window boundaries;
the 50 ms thread samples power only. Never feeds goodput: results go into a separate `energy` key of the probe
summary.
"""

from __future__ import annotations

import threading
import time

_NVML = None


def _h():
    global _NVML
    if _NVML is None:
        import pynvml as N
        N.nvmlInit()
        _NVML = (N, N.nvmlDeviceGetHandleByIndex(0))
    return _NVML


def read_counter() -> tuple[float, int]:
    N, h = _h()
    return time.monotonic(), N.nvmlDeviceGetTotalEnergyConsumption(h)


class EnergyMeter(threading.Thread):
    def __init__(self, period_s: float = 0.05):
        super().__init__(daemon=True)
        self.period_s = period_s
        self.samples: list[tuple[float, int]] = []      # (monotonic, power mW); the counter is NOT polled
        self._halt = threading.Event()

    def run(self):
        N, h = _h()
        while not self._halt.is_set():
            self.samples.append((time.monotonic(), N.nvmlDeviceGetPowerUsage(h)))
            self._halt.wait(self.period_s)

    def start(self):
        self.t0, self.e0 = read_counter()
        self.wall0 = time.time()
        super().start()
        return self

    def stop(self) -> dict:
        self._halt.set()
        self.join()
        t1, e1 = read_counter()
        s = self.samples
        dt = t1 - self.t0
        power_j = sum((b[0] - a[0]) * a[1] / 1000.0 for a, b in zip(s, s[1:]))
        span = (s[-1][0] - s[0][0]) if len(s) > 1 else 0.0
        return {"window_s": round(dt, 3), "wall_start": self.wall0, "counter_j": (e1 - self.e0) / 1000.0,
                "counter_mean_w": (e1 - self.e0) / 1000.0 / dt if dt > 0 else None,
                "power_integral_j": power_j, "power_mean_w": power_j / span if span > 0 else None,
                "power_max_w": max((x[1] for x in s), default=0) / 1000.0, "n_samples": len(s),
                "counter_reads": 2, "power_sample_period_s": self.period_s}


def per_work(e: dict, output_tokens: int, requests: int, idle_w: float | None = None) -> dict:
    """J per output token and per request for both NVML sources; `*_net_*` subtracts idle power x window."""
    out = dict(e)
    out.update({"output_tokens": output_tokens, "requests": requests, "idle_power_w": idle_w})
    for src in ("counter", "power_integral"):
        j = e[f"{src}_j"]
        out[f"{src}_j_per_token"] = j / output_tokens if output_tokens else None
        out[f"{src}_j_per_request"] = j / requests if requests else None
    if idle_w is not None:
        net = e["power_integral_j"] - idle_w * e["window_s"]
        out["power_net_j_per_token"] = net / output_tokens if output_tokens else None
    return out
