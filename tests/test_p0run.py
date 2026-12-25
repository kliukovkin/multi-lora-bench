"""A whole P0 matrix, toy size, through the real cell runner (bench/p0run.py) and the real load generator,
against the toy engine: reference search, matched rate, warm-up to steady state, cold runs, canary probes,
residency. No GPU."""

import json

import numpy as np
import pytest

from bench import canary as K
from bench import catalog as C
from bench.loadgen.toyengine import TOY_CONFIG, TOY_VOCAB, ToyDriver, ToyModel, reference_scorer, toy_canary
from bench.p0run import EventLog, headline, run_matrix

VOCAB = np.arange(TOY_VOCAB)


def cell(cid, engine, wl, n, sampler, state, seeds, **kw):
    return {"id": cid, "engine": engine, "profile": "census", "workload": wl, "n_adapters": n, "sampler": sampler,
            "state": state, "seeds": seeds, "setting": "s16-h64", "engine_config": {"max_loras": 16, "max_cpu_loras": 64},
            "stage": 1, "goodput_search": state == "warm", **kw}


def toy_matrix(cells):
    refs = [c["id"] for c in cells if c.get("reference")]
    return {"name": "toy", "cells": cells, "defaults": {
        "input_len": 20, "output_len": 4, "arrival": "gamma", "cv": 2.0, "ttft_slo": 5.0, "tpot_slo": 5.0,
        "target_attainment": 0.95, "probe_fraction": 0.05, "probe_cross_fraction": 0.25, "duration_s": 2.0,
        "drain_timeout_s": 30.0, "cold": {"min_catalog_touched": 0.20},
        "warm": {"window_s": 1.0, "windows": 3, "tolerance": 0.08, "max_windows": 12},
        "matched_rate": {"from": refs, "fraction": 0.7}, "goodput": {"lo": 80, "hi": 160, "duration": 1.0,
                                                                    "rel_precision": 0.5, "max_probes": 2}}}


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    d = tmp_path_factory.mktemp("cat")
    m = C.generate(d, "toy/model", TOY_CONFIG, 48, "census", seed=31, **toy_canary())
    model = ToyModel()
    return d, model, K.build_table(m, VOCAB, 20, reference_scorer(model, d))


def test_toy_p0_matrix_end_to_end(cat, tmp_path):
    d, model, table = cat
    cells = [cell("a-n48-cold-s0", "a", "n48", 48, "zipf:1.0", "cold", [0]),         # first: must be deferred
             cell("a-t32-warm", "a", "t32", 32, "uniform", "warm", [0], reference=True),
             cell("b-t32-warm", "b", "t32", 32, "uniform", "warm", [0], reference=True),
             cell("a-n48-warm", "a", "n48", 48, "zipf:1.0", "warm", [0, 1])]
    m = toy_matrix(cells)
    ev = EventLog(tmp_path / "toy.events.jsonl")
    drivers = []

    def make(c):
        drivers.append(ToyDriver(model))
        return drivers[-1]
    res = run_matrix(m, make, {"census": (d, table)}, VOCAB, ev, tmp_path / "results")
    kinds = [(e["event"], e.get("cell")) for e in ev.events]
    # the cold cell came first, had no rate, and ran in the second pass
    assert kinds.index(("cell_deferred", "a-n48-cold-s0")) < kinds.index(("cell_done", "a-t32-warm"))
    assert all(("cell_done", c["id"]) in kinds for c in cells) and not any(k == "cell_failed" for k, _ in kinds)
    # matched rate: once, 0.7 x the lower reference goodput, used by every scored run
    matched = [e for e in ev.events if e["event"] == "matched_rate"]
    refs = {e["cell"]: e["goodput_rps"] for e in ev.events if e["event"] == "reference_goodput"}
    assert len(matched) == 1 and set(refs) == {"a-t32-warm", "b-t32-warm"}
    rate = matched[0]["matched"]["rate"]
    assert rate == pytest.approx(0.7 * min(refs.values()))
    for r in res.values():
        assert r["valid"], r["invalid_reasons"]
        assert r["matched_rate"]["rate"] == rate and all(s["offered_rate"] == rate for s in r["runs"].values())
        assert all(s["canary"]["ok"] and s["canary"]["n_own"] > 0 and s["n_completion_mismatch"] == 0 for s in r["runs"].values())
        assert r["engine_row"]["registration"] and r["catalog"]["hash"] == table["catalog_hash"]
    warm, cold = res["a-n48-warm"], res["a-n48-cold-s0"]
    # warm: steady state reached from the engine's load events; 2 seeds; a goodput number
    assert warm["warm"]["reached"] and warm["warm"]["hit_rate_source"] == "engine load events"
    assert set(warm["runs"]) == {"0", "1"} and warm["goodput"]["goodput_rps"] >= 80
    # cold: the storage state is named, a fifth of the catalog was touched, cold requests are counted as such
    assert cold["cold_state"]["method"] and "read_rate" in cold["cold_state"] and "warm" not in cold
    c0, w0 = cold["runs"]["0"], warm["runs"]["0"]
    assert c0["catalog_touched_fraction"] >= 0.2 and c0["residency"]["source"] == "engine load events"
    assert c0["residency"]["cold_share"] > w0["residency"]["cold_share"] and c0["residency"]["counts"]["cold"] >= 10
    assert c0["residency"]["latency"]["cold"]["ttft_s"]["p95"] > 0
    # every run of a cell is a fresh engine. The first reference cell searched, then had to wait for the second
    # one's goodput: in the second pass it starts again, warms up again and reuses its search result.
    assert [dr.starts for dr in drivers] == [0, 1, 1, 1, 1, 1] and res["a-t32-warm"]["goodput"]["reused"] is True
    assert kinds.count(("cell_deferred", "a-t32-warm")) == 1 and kinds.count(("goodput", "a-t32-warm")) == 1
    out = json.loads((tmp_path / "results").glob("*a-n48-warm*").__next__().joinpath("result.json").read_text())
    assert out["valid"] and out["state"] == "warm"
    rows = {r["cell"]: r for r in headline(m, ev)}
    assert rows["a-t32-warm"]["goodput_retained"] == 1.0 and rows["a-n48-warm"]["goodput_retained"] > 0
    # resume: nothing is run again
    n = len(ev.events)
    assert run_matrix(m, make, {"census": (d, table)}, VOCAB, EventLog(ev.path), tmp_path / "results") == {}
    assert len(EventLog(ev.path).events) == n


# An engine that serves a neighbour's weights fails its cell; the reason is in the event log.
def test_wrong_adapter_fails_the_cell(cat, tmp_path):
    d, model, table = cat
    cells = [cell("a-t32-warm", "a", "t32", 32, "uniform", "warm", [0], reference=True)]
    ev = EventLog(tmp_path / "e.jsonl")
    res = run_matrix(toy_matrix(cells), lambda c: ToyDriver(model, bug="swap"), {"census": (d, table)}, VOCAB, ev, tmp_path / "r")
    assert not res["a-t32-warm"]["valid"] and any("canary" in x for x in res["a-t32-warm"]["invalid_reasons"])
    failed = [e for e in ev.events if e["event"] == "cell_failed"]
    assert len(failed) == 1 and "canary" in failed[0]["reason"]


# An engine without load events: residency is "unknown" in every run, and warm-up stops on the simulated cache.
def test_no_load_events_means_unknown(cat, tmp_path):
    d, model, table = cat
    cells = [cell("a-t32-warm", "a", "t32", 32, "uniform", "warm", [0], reference=True)]
    res = run_matrix(toy_matrix(cells), lambda c: ToyDriver(model, expose_events=False), {"census": (d, table)}, VOCAB,
                     EventLog(tmp_path / "e.jsonl"), tmp_path / "r")["a-t32-warm"]
    assert res["valid"] and res["warm"]["reached"] and res["warm"]["hit_rate_source"].startswith("simulated LRU")
    s = res["runs"]["0"]
    assert s["residency"]["source"].startswith("unknown") and s["residency"]["counts"] == {"unknown": s["n_planned"]}
    assert s["residency"]["cold_share"] is None and s["canary"]["ok"]


# A canary table of another catalog is refused before anything runs.
def test_table_of_another_catalog_is_refused(cat, tmp_path):
    d, model, table = cat
    with pytest.raises(ValueError):
        run_matrix(toy_matrix([cell("a-t32-warm", "a", "t32", 32, "uniform", "warm", [0], reference=True)]),
                   lambda c: ToyDriver(model), {"census": (d, {**table, "catalog_hash": "0" * 64})}, VOCAB,
                   EventLog(tmp_path / "e.jsonl"), tmp_path / "r")


# An engine that does not start fails its cell and the matrix goes on; the cell is tried once more in a later
# invocation and then left. A deadline that the next cell cannot meet stops the matrix before it starts.
def test_engine_error_and_deadline(cat, tmp_path):
    d, model, table = cat
    cells = [cell("a-t32-warm", "a", "t32", 32, "uniform", "warm", [0], reference=True)]
    m, ev = toy_matrix(cells), EventLog(tmp_path / "e.jsonl")

    class Broken:
        def __getattr__(self, name):
            raise RuntimeError("engine exited during startup")
    for expected in (1, 2, 2):
        res = run_matrix(m, lambda c: Broken(), {"census": (d, table)}, VOCAB, ev, tmp_path / "r")
        assert sum(1 for e in ev.events if e["event"] == "cell_failed") == expected
    assert res == {}                                     # third invocation: left alone
    assert "engine exited" in ev.events[-1]["reason"]
    ev2 = EventLog(tmp_path / "e2.jsonl")
    soon = __import__("time").strftime("%H:%M", __import__("time").localtime(__import__("time").time() + 120))
    assert run_matrix(m, lambda c: ToyDriver(model), {"census": (d, table)}, VOCAB, ev2, tmp_path / "r2", deadline=soon) == {}
    assert [e["event"] for e in ev2.events] == ["stopped_at_deadline"]


# A cell in which another process worked on the GPU (before its launch or in any of its runs) is run again,
# however often that happened; a failure on a quiet card still counts towards the limit of two (the test above).
def test_foreign_load_failures_do_not_use_up_a_cell(cat, tmp_path):
    d, model, table = cat
    cells = [cell("a-t32-warm", "a", "t32", 32, "uniform", "warm", [0], reference=True)]
    m, ev = toy_matrix(cells), EventLog(tmp_path / "e.jsonl")

    class CellSkip(RuntimeError):
        pass

    class Busy:
        def __getattr__(self, name):
            raise CellSkip("pre-launch guard: GPU utilization 40% before launch > 5.0%")
    for expected in (1, 2, 3):
        run_matrix(m, lambda c: Busy(), {"census": (d, table)}, VOCAB, ev, tmp_path / "r")
        assert [e.get("foreign_load") for e in ev.events if e["event"] == "cell_failed"] == [True] * expected

    def disturbed(c):                                    # the neighbour works during every run of this engine
        drv = ToyDriver(model)
        real = drv.run

        def run(plan, spec):
            recs, meta, _ = real(plan, spec)
            return recs, meta, ["foreign-load guard: 1 other process(es) used the GPU during the run"]
        drv.run = run
        return drv
    ev2 = EventLog(tmp_path / "e2.jsonl")
    for _ in range(3):
        res = run_matrix(m, disturbed, {"census": (d, table)}, VOCAB, ev2, tmp_path / "r2")
        assert res and not res["a-t32-warm"]["valid"]
    failed = [e for e in ev2.events if e["event"] == "cell_failed"]
    assert len(failed) == 3 and all(e["foreign_load"] for e in failed)       # whatever reason the cell itself gave
    res = run_matrix(m, lambda c: ToyDriver(model), {"census": (d, table)}, VOCAB, ev2, tmp_path / "r2")
    assert res["a-t32-warm"]["valid"]                    # the card is quiet: the cell runs and is valid


# A reference search that gives no rate fails its cell and writes no goodput: nothing is held, the other
# cells wait without starting an engine, and the next invocation searches again.
def test_undetermined_reference_search_does_not_block(cat, tmp_path, monkeypatch):
    import bench.p0run as R
    d, model, table = cat
    cells = [cell("a-t32-warm", "a", "t32", 32, "uniform", "warm", [0], reference=True),
             cell("a-n48-warm", "a", "n48", 48, "zipf:1.0", "warm", [0])]
    m, ev, drivers = toy_matrix(cells), EventLog(tmp_path / "e.jsonl"), []
    real_search = R.search

    def make(c):
        drivers.append(ToyDriver(model))
        return drivers[-1]
    monkeypatch.setattr(R, "search", lambda *a, **k: {"goodput_rps": None, "upper_bound_rps": None,
                                                      "status": "undetermined: invalid probe at lower bound"})
    res = run_matrix(m, make, {"census": (d, table)}, VOCAB, ev, tmp_path / "r")
    assert not res["a-t32-warm"]["valid"] and "goodput search gave no rate" in res["a-t32-warm"]["invalid_reasons"][0]
    assert not any(e["event"] in ("goodput", "reference_goodput", "matched_rate") for e in ev.events)
    assert "deferred" in res["a-n48-warm"] and [dr.starts for dr in drivers] == [1, 0, 0]   # the waiting cell never started
    monkeypatch.setattr(R, "search", real_search)
    res = run_matrix(m, make, {"census": (d, table)}, VOCAB, ev, tmp_path / "r")
    assert res["a-t32-warm"]["valid"] and res["a-n48-warm"]["valid"]


# An engine whose start fails half way is stopped; a run without canary probes is refused before anything starts.
def test_half_started_engine_is_stopped_and_probes_are_required(cat, tmp_path):
    d, model, table = cat
    cells = [cell("a-t32-warm", "a", "t32", 32, "uniform", "warm", [0], reference=True)]
    m, ev = toy_matrix(cells), EventLog(tmp_path / "e.jsonl")
    from bench.p0run import Driver

    class HalfStart(Driver):
        stopped = 0

        def start(self, cell, adapters):
            raise RuntimeError("server spawned, never became healthy")

        def stop(self):
            HalfStart.stopped += 1
    run_matrix(m, lambda c: HalfStart(), {"census": (d, table)}, VOCAB, ev, tmp_path / "r")
    assert HalfStart.stopped == 1 and ev.events[-1]["event"] == "cell_failed" and "never became healthy" in ev.events[-1]["reason"]
    m["defaults"]["probe_fraction"] = 0.0
    with pytest.raises(ValueError):
        run_matrix(m, lambda c: ToyDriver(model), {"census": (d, table)}, VOCAB, EventLog(tmp_path / "e2.jsonl"), tmp_path / "r2")
