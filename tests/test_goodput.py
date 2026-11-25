"""Unit tests for the goodput search logic (bench/goodput.py) with a fake probe."""

from bench.goodput import search


def fake(threshold, invalid_at=()):
    def probe(rate, d):
        d.mkdir()
        valid = not any(abs(rate - x) < 1e-9 for x in invalid_at)
        return {"valid": valid, "invalid_reasons": [] if valid else ["x"], "slo_attainment": 1.0 if rate <= threshold else 0.5,
                "ttft_s": None, "tpot_s": None, "send_lag_s": None}
    return probe


# True goodput 5.3 req/s, start bracket [1, 2]: result is within 10% below 5.3 and the bracket contains it.
def test_converges(tmp_path):
    r = search(fake(5.3), tmp_path, lo=1, hi=2, rel_precision=0.10, max_probes=20)
    assert r["status"] == "ok"
    assert r["goodput_rps"] <= 5.3 < r["upper_bound_rps"]
    assert r["upper_bound_rps"] / r["goodput_rps"] - 1 <= 0.10


# Lower bound already fails -> search halves downwards (Task 5).
def test_below_lower_descends(tmp_path):
    # Task 5: a failing lower bound halves downwards, then bisects inside the bracket
    r = search(fake(0.5), tmp_path, lo=1, hi=2, max_probes=20)
    assert r["status"] == "ok" and r["upper_bound_rps"] / r["goodput_rps"] - 1 <= 0.10
    assert r["goodput_rps"] <= 0.5 < r["upper_bound_rps"]


def test_below_lower_gives_up_after_64x(tmp_path):
    r = search(fake(0.001), tmp_path, lo=1, hi=2, max_probes=20)
    assert r["goodput_rps"] is None and r["status"].startswith("below")


# An invalid probe is retried once; invalid twice -> undetermined, never counted as pass or fail.
def test_invalid_probe_is_not_a_fail(tmp_path):
    r = search(fake(10, invalid_at=(4,)), tmp_path, lo=1, hi=2)
    assert r["status"].startswith("undetermined")
    assert [p["rate"] for p in r["probes"]].count(4) == 2
    assert all("pass" not in p for p in r["probes"] if not p["valid"])


# Matrix mode: the probe creates its own directory and gets d=None (regression: d.name crashed).
def test_search_without_dirs(tmp_path):
    def probe(rate, d):
        assert d is None
        return {"valid": True, "invalid_reasons": [], "slo_attainment": 1.0 if rate <= 5 else 0.5,
                "ttft_s": None, "tpot_s": None, "send_lag_s": None, "stationary": True}
    r = search(probe, tmp_path, lo=1, hi=2, mkdir=False, max_probes=20)
    assert r["status"] == "ok" and r["goodput_rps"] <= 5 < r["upper_bound_rps"]
    assert not (tmp_path / "probes").exists()
