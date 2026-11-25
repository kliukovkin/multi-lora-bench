"""Unit tests for the foreign-load guard decision logic (bench/guard.py); no GPU needed."""

from bench.goodput import search
from bench.guard import GuardThresholds, GuardTripped, cpu_rates, evaluate

TH = GuardThresholds(foreign_mem_growth_max_mib=256, idle_util_max_pct=5.0)


def s(used, util=0):
    return {"t": 0, "used_mib": used, "total_mib": 16303, "util_pct": util}


# Desktop 1600 MiB + engine 10000 MiB, total stays at 11600 -> no foreign growth, not tripped.
def test_quiet_machine():
    v = evaluate([s(11600, 99)] * 10, baseline_foreign_mib=1600, engine_footprint_mib=10000, th=TH,
                 idle_windows=[[s(11600, 0)] * 3, [s(11600, 1)] * 3])
    assert not v["tripped"] and v["foreign_mem_growth_max_mib"] == 0


# A game allocates 1.5 GiB mid-run: total 13100 -> foreign growth 1500 MiB > 256 -> tripped.
def test_foreign_memory_growth_trips():
    v = evaluate([s(11600)] * 5 + [s(13100)] * 5, 1600, 10000, TH)
    assert v["tripped"] and v["foreign_mem_growth_max_mib"] == 1500


# Exactly at the threshold does not trip; one MiB above does.
def test_memory_threshold_edge():
    assert not evaluate([s(11600 + 256)], 1600, 10000, TH)["tripped"]
    assert evaluate([s(11600 + 257)], 1600, 10000, TH)["tripped"]


# GPU busy (40%) while our engine is idle -> someone else is using it -> tripped; busy during the probe alone is fine.
def test_idle_utilization_trips():
    assert evaluate([s(11600, 100)], 1600, 10000, TH, idle_windows=[[s(11600, 40)]])["tripped"]
    assert not evaluate([s(11600, 100)], 1600, 10000, TH, idle_windows=[[s(11600, 3)]])["tripped"]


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
