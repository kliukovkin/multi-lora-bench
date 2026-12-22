"""Unit tests for the foreign-load guard decision logic (bench/guard.py); no GPU needed."""

import os

import pytest

from bench.goodput import search
from bench.guard import GuardThresholds, GuardTripped, cpu_rates, evaluate, postrun_verdict, summarize_calibration

TH = GuardThresholds(margin_mib=256, idle_util_max_pct=5.0)


def s(used, util=0):
    return {"t": 0, "used_mib": used, "total_mib": 16303, "util_pct": util}


# Calibration: desktop moved 1908..2275 MiB with nothing of ours running (stage 0, 2026-11-24)
# -> swing 367, baseline = window max 2275, limit = 367 + 256 = 623 MiB; not tripped.
def test_calibration_band():
    c = summarize_calibration([s(1908), s(2275), s(1950)], TH)
    assert (c["swing_mib"], c["baseline_mib"], c["mem_limit_mib"], c["tripped"]) == (367, 2275, 623, False)


# Calibration refuses to launch above the absolute ceiling (2560 MiB) or with a busy GPU (> 5 %).
def test_calibration_trips():
    assert summarize_calibration([s(2000), s(3200)], TH)["tripped"]
    assert not summarize_calibration([s(2590), s(2611)], TH)["tripped"]   # 2026-11-26 static desktop level (C35)
    assert summarize_calibration([s(2000, 0), s(2000, 30)], TH)["tripped"]


# Engine warmed up and idle at 12450 MiB; desktop noise of +300 MiB with swing 367 stays under 623 -> clean.
def test_desktop_noise_does_not_trip():
    v = evaluate([s(12450, 99), s(12750, 99)], ref_used_mib=12450, swing_mib=367, th=TH,
                 idle_windows=[[s(12450, 0)] * 3, [s(12460, 1)] * 3])
    assert not v["tripped"] and v["mem_growth_over_ref_mib"] == 300 and v["mem_limit_mib"] == 623


# A game allocates 1.5 GiB mid-probe: growth 1500 > 623 -> tripped.
def test_foreign_memory_growth_trips():
    v = evaluate([s(12450)] * 5 + [s(13950)] * 5, 12450, 367, TH)
    assert v["tripped"] and v["mem_growth_over_ref_mib"] == 1500


# The limit is swing + margin: with swing 0 it is exactly 256; 256 passes, 257 trips.
def test_memory_threshold_edge():
    assert not evaluate([s(12450 + 256)], 12450, 0, TH)["tripped"]
    assert evaluate([s(12450 + 257)], 12450, 0, TH)["tripped"]


# During warmup (no reference yet) the memory test is skipped; idle utilization is still checked.
def test_warmup_skips_memory_test():
    assert not evaluate([s(12000), s(12400)], None, 0, TH)["tripped"]
    assert evaluate([s(12000)], None, 0, TH, idle_windows=[[s(12000, 30)]])["tripped"]


# GPU busy (40%) while our engine is idle -> tripped; 3% is fine.
def test_idle_utilization_trips():
    assert evaluate([s(12450, 100)], 12450, 367, TH, idle_windows=[[s(12450, 40)]])["tripped"]
    assert not evaluate([s(12450, 100)], 12450, 367, TH, idle_windows=[[s(12450, 3)]])["tripped"]


# Post-run: the failed check of 2026-11-24 (window min 2233 vs baseline 2275, swing 367) is clean now;
# a game holding 1.5 GiB (min 3800) trips; the window minimum ignores a single compositor spike.
def test_postrun_verdict():
    assert not postrun_verdict([s(2233)] * 5, 2275, 367, TH)["tripped"]
    r = postrun_verdict([s(3800)] * 5, 2275, 367, TH)
    assert r["tripped"] and r["residual_mib"] == 1525
    assert not postrun_verdict([s(1908), s(3800), s(1910)], 2275, 367, TH)["tripped"]


# CPU attribution: 6 cores busy, engine 1.5, client 0.5 -> 4 foreign cores; steal share of all ticks.
def test_cpu_rates():
    tick = __import__("bench.guard", fromlist=["TICK"]).TICK
    a = {"t": 0.0, "busy": 0, "steal": 0, "all": 0, "engine": 0, "client": 0}
    b = {"t": 1.0, "busy": 6 * tick, "steal": tick, "all": 24 * tick, "engine": 1.5 * tick, "client": 0.5 * tick}
    r = cpu_rates(a, b)
    assert r["foreign_cores"] == 4.0 and abs(r["steal_pct"] - 100 / 24) < 1e-3  # rounded to 3 decimals


# A guard trip inside a goodput search aborts it immediately: no retry, goodput undetermined, history kept.
def test_goodput_aborts_on_guard(tmp_path):
    calls = []

    def probe(rate, d):
        d.mkdir()
        calls.append(rate)
        if rate >= 4:
            raise GuardTripped("game started")
        return {"valid": True, "invalid_reasons": [], "slo_attainment": 1.0, "ttft_s": None, "tpot_s": None,
                "send_lag_s": None}
    try:
        search(probe, tmp_path, lo=1, hi=4)
        raise AssertionError("expected GuardTripped")
    except GuardTripped:
        pass
    assert calls == [1, 4]
    import json
    g = json.loads((tmp_path / "goodput.json").read_text())
    assert g["goodput_rps"] is None and g["status"].startswith("aborted") and g["best_valid_rps_before_abort"] == 1


# The sampling thread starts, collects GPU and CPU samples, and stops cleanly (regression: an attribute
# named _stop shadowed threading.Thread._stop and crashed join()).
@pytest.mark.skipif(not os.path.exists('/proc/stat'), reason='the CPU sampler reads /proc (Linux)')
def test_monitor_thread(monkeypatch):
    import time
    import bench.guard as g
    monkeypatch.setattr(g, "gpu_sample", lambda: {"t": time.time(), "used_mib": 1, "total_mib": 2, "util_pct": 0})
    m = g.Monitor(engine_pgid=None, period_s=0.02)
    m.start()
    time.sleep(0.2)
    m.stop()
    assert not m.is_alive() and len(m.gpu) >= 3 and len(m.cpu) == len(m.gpu)
    assert set(g.cpu_summary(m.cpu)) == {"host_busy_cores", "engine_cores", "client_cores", "foreign_cores", "steal_pct"}


def test_cpu_summary_skips_empty_intervals():
    from bench.guard import cpu_rates, cpu_summary
    a = {"t": 10.0, "mono": 5.0, "busy": 0, "steal": 0, "all": 0, "engine": 0, "client": 0}
    b = {**a, "t": 9.0, "mono": 6.0, "busy": 100, "all": 200}       # wall clock stepped back, monotonic did not
    assert cpu_rates(a, b)["host_busy_cores"] > 0
    assert cpu_summary([{"t": 1.0}, {"t": 2.0, **cpu_rates(a, b)}])["host_busy_cores"]["max"] > 0
    assert cpu_summary([{"t": 1.0}]) == {}
