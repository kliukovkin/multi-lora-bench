"""Characterise nvmlDeviceGetTotalEnergyConsumption on this box (run with the GPU idle, no engine of ours):
units, update period and increment when polled, and the counter's mean power vs power.draw at several polling
intervals (on WSL2 the counter is inflated by frequent reads). Writes JSON to argv[1]."""
import json
import statistics as st
import sys
import time

import pynvml as N

N.nvmlInit()
h = N.nvmlDeviceGetHandleByIndex(0)
out = {"driver": N.nvmlSystemGetDriverVersion(), "name": N.nvmlDeviceGetName(h), "units": "mJ since driver load",
       "t": time.time(), "polling": []}
last, ch, t0 = N.nvmlDeviceGetTotalEnergyConsumption(h), [], time.monotonic()
while time.monotonic() - t0 < 5:
    e = N.nvmlDeviceGetTotalEnergyConsumption(h)
    if e != last:
        ch.append((time.monotonic(), e - last))
        last = e
    time.sleep(0.002)
per = [b[0] - a[0] for a, b in zip(ch, ch[1:])]
out["polled_2ms"] = {"updates": len(ch), "period_median_s": st.median(per), "period_min_s": min(per),
                     "period_max_s": max(per), "increment_min_mj": min(c[1] for c in ch),
                     "increment_median_mj": st.median(c[1] for c in ch)}
for poll in (None, 1.0, 0.25, 0.05, 0.01, 0.002, None):
    t0, e0, p = time.monotonic(), N.nvmlDeviceGetTotalEnergyConsumption(h), []
    while time.monotonic() - t0 < 15:
        if poll:
            N.nvmlDeviceGetTotalEnergyConsumption(h)
            time.sleep(poll)
        else:
            time.sleep(0.5)
        p.append(N.nvmlDeviceGetPowerUsage(h))
    t1, e1 = time.monotonic(), N.nvmlDeviceGetTotalEnergyConsumption(h)
    out["polling"].append({"poll_s": poll, "counter_mean_w": round((e1 - e0) / 1000 / (t1 - t0), 2),
                           "power_draw_mean_w": round(st.mean(p) / 1000, 2)})
    print(out["polling"][-1], flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
