"""C43: memory-only trips retry then skip the cell; utilization trips wait for quiet, persistent ones stop."""
import pytest

from bench import guard as G
from bench import matrix as M


class _Ev:
    def __init__(self):
        self.rows = []

    def add(self, **kw):
        self.rows.append(kw)


class _Ctx:
    cell_id = "c"

    def __init__(self):
        self.events = _Ev()


def _seq(*guards):
    it = iter(guards)

    def once():
        g = next(it)
        return {"guard": g}, "out", g
    return once


OK = {"tripped": False, "reasons": []}
MEM = {"tripped": True, "mem_tripped": True, "util_tripped": False, "reasons": ["mem"]}
UTIL = {"tripped": True, "mem_tripped": False, "util_tripped": True, "reasons": ["util"]}


def test_mem_trip_retries_then_succeeds(monkeypatch):
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    ctx = _Ctx()
    s = M.guarded_retry(ctx, "k", _seq(MEM, MEM, OK))
    assert s["guard"] is OK and len(ctx.events.rows) == 2


def test_mem_trip_four_times_skips_cell(monkeypatch):
    monkeypatch.setattr(M.time, "sleep", lambda s: None)
    with pytest.raises(G.CellSkip):
        M.guarded_retry(_Ctx(), "k", _seq(MEM, MEM, MEM, MEM))


def test_util_trip_persistent_stops(monkeypatch):
    monkeypatch.setattr(G, "wait_util_quiet", lambda th: {"quiet": False, "waited_s": 600})
    with pytest.raises(G.GuardTripped):
        M.guarded_retry(_Ctx(), "k", _seq(UTIL, OK))


def test_util_trip_quiet_retries(monkeypatch):
    monkeypatch.setattr(G, "wait_util_quiet", lambda th: {"quiet": True, "waited_s": 60})
    assert M.guarded_retry(_Ctx(), "k", _seq(UTIL, OK))["guard"] is OK


def test_evaluate_kinds():
    th = G.GuardThresholds()
    gpu = [{"used_mib": 1000 + 700, "util_pct": 0}]
    v = G.evaluate(gpu, ref_used_mib=1000, swing_mib=0, th=th, idle_windows=[[{"used_mib": 1000, "util_pct": 2}]])
    assert not v["tripped"]                       # 700 < 768 margin
    v = G.evaluate([{"used_mib": 1800, "util_pct": 0}], 1000, 0, th, [[{"used_mib": 1000, "util_pct": 20}]])
    assert v["mem_tripped"] and v["util_tripped"]


def test_send_lag_only_fail_counts_as_fail(tmp_path):
    from bench.goodput import search

    def probe(rate, d):
        if rate <= 8:
            return {"valid": True, "invalid_reasons": [], "slo_attainment": 1.0, "ttft_s": {}, "tpot_s": {},
                    "send_lag_s": {}, "stationary": True}
        return {"valid": False, "invalid_reasons": ["late"], "slo_attainment": 0.14, "ttft_s": {}, "tpot_s": {},
                "send_lag_s": {}, "stationary": False, "invalid_only_send_lag": True,
                "attainment_ub_if_late_passed": 0.16}
    r = search(probe, tmp_path, lo=8, hi=12, rel_precision=0.5, max_probes=4, mkdir=False)
    assert r["goodput_rps"] == 8 and r["upper_bound_rps"] == 12


def test_cell_reopen(tmp_path):
    ev = M.Events(tmp_path / "e.jsonl")
    ev.add(event="cell_done", cell="x")
    assert ev.cell_done("x")
    ev.add(event="cell_reopen", cell="x", reason="t")
    assert not ev.cell_done("x")
