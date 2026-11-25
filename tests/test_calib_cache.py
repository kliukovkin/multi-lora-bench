"""Unit tests for the calibration cache (bench/engines/calib_cache.py): append-only, newest entry wins."""

import bench.engines.calib_cache as cc


# Two stores under one key and one under another: lookup returns the newest for each; the file only grows.
def test_lookup_newest(tmp_path, monkeypatch):
    monkeypatch.setattr(cc, "CACHE", tmp_path / "cache.jsonl")
    assert cc.lookup("k1") is None
    cc.store("k1", {"budget_adjust_gib": -1.0})
    cc.store("k2", {"budget_adjust_gib": -2.0})
    cc.store("k1", {"budget_adjust_gib": -1.5})
    assert cc.lookup("k1")["budget_adjust_gib"] == -1.5 and cc.lookup("k2")["budget_adjust_gib"] == -2.0
    assert len((tmp_path / "cache.jsonl").read_text().splitlines()) == 3
