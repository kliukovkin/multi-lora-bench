"""Validity rule 1 of pilot P0 (bench/canary.py): the right adapter, in the right revision, answered.
A toy engine that really reads the adapter files stands in for vLLM / SGLang (bench/loadgen/toyengine.py);
the client side is the real load generator. No GPU, no torch, no PEFT."""

import asyncio
import math
import sys

import numpy as np
import pytest
from aiohttp import web

from bench import canary as K
from bench import catalog as C
from bench.loadgen.runner import SLO, LoadSpec, build_plan, run_plan, summarize
from bench.loadgen.toyengine import TOY_CONFIG, TOY_VOCAB, ToyEngine, ToyModel, reference_scorer, toy_canary

VOCAB = np.arange(TOY_VOCAB)
IN, OUT = 24, 6


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    d = tmp_path_factory.mktemp("cat")
    model = ToyModel()
    m = C.generate(d, "toy/model", TOY_CONFIG, 40, "census", seed=11, **toy_canary(model))
    return d, m, model, K.build_table(m, VOCAB, IN, reference_scorer(model, d))


def run(engine: ToyEngine, d, names, table, spec, plan=None):
    """One open-loop run of the real client against the toy engine; returns (records, summary)."""
    for n in names:
        engine.register(n, d / n)

    async def go():
        runner = web.AppRunner(engine.app())
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        try:
            p = plan if plan is not None else build_plan(spec, names, VOCAB, table)
            return await run_plan(p, spec, f"http://127.0.0.1:{port}", lambda a: a or "base")
        finally:
            await runner.cleanup()
    recs, meta = asyncio.run(go())
    return recs, summarize(recs, spec, SLO(ttft_s=30, tpot_s=30), meta, catalog=names, canary=table, lag_gate="record")


def spec(**kw):
    return LoadSpec(**{"rate": 150.0, "duration_s": 4.0, "input_len": IN, "output_len": OUT, "sampler": "zipf:1.0",
                       "arrival": "gamma", "cv": 2.0, "seed": 3, "probe_fraction": 0.05, **kw})


# The probe prompt is fixed per adapter (not per revision) and different between adapters.
def test_probe_is_deterministic_per_adapter():
    a, b = K.probe_ids(1, 5, VOCAB, 32), K.probe_ids(1, 5, VOCAB, 32)
    assert a.tolist() == b.tolist() and a.tolist() != K.probe_ids(1, 6, VOCAB, 32).tolist()
    assert a.tolist() != K.probe_ids(2, 5, VOCAB, 32).tolist() and len(a) == 32
    # an adapter has further probe prompts (for when its canary reads too little from the first)
    assert K.probe_ids(1, 5, VOCAB, 32, 0).tolist() == a.tolist() != K.probe_ids(1, 5, VOCAB, 32, 1).tolist()


# The tolerance comes from the bf16-against-fp32 difference of every adapter; every reference leads by three
# times it and by 90 % of its pair's saturated lead, in fp32 and in bf16, and no wrong answer (the base model,
# a neighbour's weights) puts an adapter's token on top.
def test_tolerance_is_calibrated(cat):
    d, m, model, table = cat
    t = table["tolerance"]
    assert t["nats"] == max(3 * t["bf16_vs_fp32_max"], 1.0) and t["calibrated_on"] == 40
    assert t["margin_nats"] == 2 * t["nats"] and t["reference_lead_required"] == 3 * t["nats"]
    assert t["own_lead_min"] >= t["reference_lead_required"] and t["own_lead_min_bf16"] >= t["margin_nats"]
    assert t["wrong_answers"] == 80 and t["wrong_from_neighbours"] == 40 and (t["wrong_lead_max"] is None or t["wrong_lead_max"] <= 0)
    assert table["catalog_hash"] == m["catalog_hash"] and len(table["entries"]) == 40 and "underpowered" not in table
    score = reference_scorer(model, d)
    for e in m["entries"]:
        r = table["entries"][e["name"]]
        assert r["token"] in e["canary_tokens"] and r["lead"] >= t["reference_lead_required"] and 0 <= r["variant"] < K.MAX_PROBES
        sat = e["canary_leads"][e["canary_tokens"].index(r["token"])]
        assert r["saturated"] == sat >= m["canary"]["min_lead"] and min(r["lead"], r["lead_bf16"]) >= K.SATURATED_SHARE * sat
        assert abs(r["lead_bf16"] - r["lead"]) <= min(t["bf16_vs_fp32_max"], K.STABLE_SHARE * sat)
        p = K.probe_ids(m["seed"], e["index"], VOCAB, IN, r["variant"])
        assert K.lead(r["token"], K.top_k(score(e["name"], p, "bf16"), K.K_REQUEST)) >= t["margin_nats"]      # own
        assert K.lead(r["token"], K.top_k(score(None, p, "bf16"), K.K_REQUEST)) <= 0                          # base model
    assert sum(t["probe_prompt_used"].values()) == 40
    pairs = [tuple(e["canary_tokens"]) for e in m["entries"]]
    assert len({t for p in pairs for t in p}) == 80                    # no two adapters share a token


# Adapters whose canary barely moves the model cannot be told from the base model: the table is refused, not
# built with a blind check. And a catalog without token pairs (the first design) has no table at all.
def test_weak_adapters_are_refused(tmp_path):
    model = ToyModel()
    m = C.generate(tmp_path, "toy/model", TOY_CONFIG, 8, "small", seed=1, **{**toy_canary(model), "canary_gain": 1e-3})
    with pytest.raises(K.Underpowered):
        K.build_table(m, VOCAB, IN, reference_scorer(model, tmp_path))
    with pytest.raises(K.Underpowered):               # not even as a wiring table: the bf16 answers lose the token
        K.build_table(m, VOCAB, IN, reference_scorer(model, tmp_path), allow_underpowered=True)
    old = {**m, "entries": [{k: v for k, v in e.items() if k != "canary_tokens"} for e in m["entries"]]}
    with pytest.raises(K.Underpowered):
        K.build_table(old, VOCAB, IN, reference_scorer(model, tmp_path), allow_underpowered=True)


# A reference is not taken on a probe prompt where the adapter's token leads in fp32 but not in bf16 (the
# number the canary reads from the prompt is near zero and rounding flips its sign): the next prompt is taken.
def test_reference_needs_the_bf16_answer_too(cat):
    d, m, model, table = cat
    inner = reference_scorer(model, d)
    e = m["entries"][0]
    first = K.probe_ids(m["seed"], e["index"], VOCAB, IN, table["entries"][e["name"]]["variant"])
    up, down = e["canary_tokens"]

    def flipped(name, ids, precision):                # on that prompt the bf16 answer puts the other token of the pair on top
        lp = inner(name, ids, precision).copy()
        if name == e["name"] and precision == "bf16" and np.array_equal(ids, first):
            lp[[up, down]] = lp[[down, up]]
        return lp
    t = K.build_table({**m, "entries": m["entries"][:4]}, VOCAB, IN, flipped, calibrate_on=4)
    assert t["entries"][e["name"]]["variant"] > table["entries"][e["name"]]["variant"]
    assert t["entries"][e["name"]]["lead_bf16"] >= t["tolerance"]["margin_nats"]


# The reply formats the client reads: vLLM completions with token ids, SGLang's native list, plain mapping.
def test_parse_api_formats():
    vllm = {"choices": [{"logprobs": {"top_logprobs": [{"token_id:5": -0.1, "token_id:9": -2.5}]}}]}
    assert K.parse_top_logprobs(vllm) == {5: -0.1, 9: -2.5}
    sgl = {"meta_info": {"output_top_logprobs": [[[-0.1, 5, " a"], [-2.5, 9, " b"]], [[-1.0, 1, "x"]]]}}
    assert K.parse_top_logprobs(sgl) == {5: -0.1, 9: -2.5}
    assert K.parse_top_logprobs({"5": -0.1}) == {5: -0.1}
    assert K.parse_top_logprobs({"choices": [{"logprobs": {"top_logprobs": [{" the": -0.1}]}}]}) is None   # texts only
    assert K.parse_top_logprobs({"choices": [{"text": "x"}]}) is None and K.parse_top_logprobs(None) is None
    # the lead of a token: over the best other token; minus infinity when absent; NaN when nothing can be read
    assert K.lead(5, {5: -0.1, 9: -2.5, 7: -4.0}) == pytest.approx(2.4) and K.lead(9, {5: -0.1, 9: -2.5}) == pytest.approx(-2.4)
    assert K.lead(4, {5: -0.1, 9: -2.5}) == -math.inf
    assert math.isnan(K.lead(5, None)) and math.isnan(K.lead(5, {5: -0.1})) and math.isnan(K.lead(5, {5: -0.1, 9: float("nan")}))


# Probes are at least 1 % of the stream, every popularity class has own probes, and some are cross probes.
def test_probes_are_part_of_the_stream(cat):
    d, m, _, table = cat
    names = m["adapters"]
    s = spec(rate=400.0, duration_s=20.0, probe_fraction=0.01)
    plan = build_plan(s, names, VOCAB, table)
    probes = [p for p in plan if p.probe]
    assert len(probes) >= 0.01 * len(plan) and {p.probe for p in probes} == {"own", "cross"}
    for p in probes:
        want = K.probe_ids(m["seed"], table["entries"][p.probe_of]["index"], VOCAB, IN, table["entries"][p.probe_of]["variant"])
        assert np.array_equal(p.prompt, want) and (p.probe_of == p.adapter) == (p.probe == "own")
    again = build_plan(s, names, VOCAB, table)
    assert [(p.id, p.probe, p.probe_of) for p in again if p.probe] == [(p.id, p.probe, p.probe_of) for p in probes]
    plain = build_plan(LoadSpec(**{**s.__dict__, "probe_fraction": 0.0}), names, VOCAB)
    assert [p.adapter for p in plain] == [p.adapter for p in plan] and [p.scheduled_s for p in plain] == [p.scheduled_s for p in plan]
    with pytest.raises(ValueError):
        build_plan(s, names, VOCAB)                      # probes asked for, no table


# A correct engine: every own probe matches, no cross probe does, and it holds while adapters are evicted
# from a host cache of 4 and loaded again from disk.
def test_own_matches_cross_does_not_also_after_eviction_and_reload(cat):
    d, m, model, table = cat
    eng = ToyEngine(model, max_cpu_loras=4)
    recs, s = run(eng, d, m["adapters"], table, spec())
    c = s["canary"]
    assert s["valid"], s["invalid_reasons"]
    assert c["ok"] and c["n_own"] >= 10 and c["n_cross"] >= 2 and c["n_own_mismatch"] == 0 == c["n_cross_match"]
    assert c["own_lead_min"] >= c["margin_nats"] == 2 * c["tolerance_nats"]
    assert c["cross_lead_max"] is None or c["cross_lead_max"] <= 0          # None: the token was in no cross answer
    assert c["probe_fraction"] >= 0.05 and all(v > 0 for v in c["own_probes_by_class"].values())
    loads = [e["adapter"] for e in eng.events if e["event"] == "load"]
    reloaded = {a for a in loads if loads.count(a) > 1}
    assert any(e["event"] == "evict" for e in eng.events) and reloaded
    assert any(r.probe == "own" and r.adapter in reloaded for r in recs)


# Three ways an engine serves the wrong weights; each one makes the run invalid.
@pytest.mark.parametrize("bug", ["base", "swap"])
def test_wrong_adapter_or_base_model_is_caught(cat, bug):
    d, m, model, table = cat
    _, s = run(ToyEngine(model, bug=bug), d, m["adapters"], table, spec())
    assert not s["valid"] and not s["canary"]["ok"] and s["canary"]["n_own_mismatch"] > 0
    assert any(r.startswith("canary:") for r in s["invalid_reasons"])


# Rewrite under the same name: a correct engine (reads the file again) answers with the new revision; an
# engine that keeps the old weights is caught; the old reference no longer matches the new weights.
def test_same_name_rewrite_new_revision_answers(tmp_path):
    model = ToyModel()
    m = C.generate(tmp_path, "toy/model", TOY_CONFIG, 6, "census", seed=21, **toy_canary(model))
    names = m["adapters"]
    score = reference_scorer(model, tmp_path)
    table = K.build_table(m, VOCAB, IN, score)
    sp = spec(sampler="uniform", probe_fraction=0.5, duration_s=2.0)
    good, stale = ToyEngine(model, max_cpu_loras=2), ToyEngine(model, max_cpu_loras=2, bug="stale")
    assert run(good, tmp_path, names, table, sp)[1]["canary"]["ok"]
    assert run(stale, tmp_path, names, table, sp)[1]["canary"]["ok"]            # nothing rewritten yet
    old = K.update_entry(table, C.rewrite(tmp_path, names[0], model.unemb), VOCAB, score)
    new = table["entries"][names[0]]
    assert new["revision"] == 1 and new["token"] != old["token"]
    assert not set(C.load_manifest(tmp_path)["entries"][0]["canary_tokens"]) & {t for e in m["entries"] for t in e["canary_tokens"]}
    fresh = lambda v: K.top_k(score(names[0], K.probe_ids(m["seed"], 0, VOCAB, IN, v), "bf16"), K.K_REQUEST)   # noqa: E731
    assert K.lead(new["token"], fresh(new["variant"])) >= table["tolerance"]["margin_nats"]     # the new weights pass the new reference
    assert K.lead(old["token"], fresh(old["variant"])) <= 0                                     # and not the old one
    good.cache.clear()                               # the engine was told to reload (or evicted it)
    after = run(good, tmp_path, names, table, sp)[1]
    assert after["valid"] and after["canary"]["ok"]
    bad = run(stale, tmp_path, names, table, sp)[1]
    assert not bad["valid"] and bad["canary"]["n_own_mismatch"] > 0


# Exact output: ignore_eos and min_tokens are sent, and a request with fewer tokens than asked fails.
def test_fewer_tokens_than_asked_fails(cat):
    d, m, model, table = cat
    sp = spec(probe_fraction=0.0)
    plan = build_plan(sp, m["adapters"], VOCAB)
    from bench.loadgen.runner import _body
    b = _body(plan[0], "x", OUT, None)
    assert b["ignore_eos"] is True and b["max_tokens"] == b["min_tokens"] == OUT and "logprobs" not in b
    recs, s = run(ToyEngine(model, bug="short"), d, m["adapters"], None, sp)
    short = [r for r in recs if r.completion_tokens == OUT - 1]
    assert short and all(r.slo_fail == "length" for r in short)
    assert not s["valid"] and s["n_completion_mismatch"] == len(short) and s["slo_fail_terms"]["length"] == len(short)
    assert any("completion_tokens" in r for r in s["invalid_reasons"])
    _, ok = run(ToyEngine(model), d, m["adapters"], None, sp)
    assert ok["valid"] and ok["n_completion_mismatch"] == 0


# The client side of the check imports neither torch nor PEFT nor transformers.
def test_client_needs_no_torch():
    assert not {"torch", "peft", "transformers", "safetensors"} & set(sys.modules)


# What is not evidence does not pass: NaN, an empty reference, probes that never answered, no cross probe.
def test_no_evidence_is_not_a_pass(cat):
    _, m, _, table = cat
    a, b = m["adapters"][0], m["adapters"][1]
    tok, margin = table["entries"][a]["token"], table["tolerance"]["margin_nats"]
    good = {tok: -1e-9, 5: -margin - 1.0, 6: -margin - 2.0}
    own = {"adapter": a, "probe": "own", "probe_of": a, "top": good, "error": None}
    cross = {"adapter": b, "probe": "cross", "probe_of": a, "top": {5: -0.1, 6: -3.0}, "error": None}
    assert K.verdict([own, cross], table)["ok"]
    # on top, but by less than the margin: not a pass for an own probe; a cross probe whose token is on top at all fails
    assert not K.verdict([{**own, "top": {tok: -0.1, 5: -0.1 - margin / 2}}, cross], table)["ok"]
    assert not K.verdict([own, {**cross, "top": {tok: -0.6, 5: -0.9}}], table)["ok"]
    assert K.verdict([own, {**cross, "top": {tok: -0.9, 5: -0.6}}], table)["ok"]          # present, not on top
    assert not K.verdict([own, {**cross, "top": {5: float("nan"), 6: -1.0}}], table)["ok"]  # a NaN is not a clear miss
    v = K.verdict([own], table)
    assert not v["ok"] and any("cross" in r for r in v["reasons"]) and K.verdict([own], table, require_cross=False)["ok"]
    timed_out = [{**cross, "error": "not finished within drain timeout", "top": None}] * 3
    v = K.verdict([own] + timed_out, table, n_requests=200)
    assert not v["ok"] and v["n_probes"] == 1 and any("below 1%" in r for r in v["reasons"])
    assert not K.verdict([{**own, "top": {t: float("nan") for t in good}}, cross], table)["ok"]
    assert not K.verdict([own, cross], {**table, "tolerance": {"nats": float("inf"), "margin_nats": float("inf")}})["ok"]
    assert not K.verdict([own, cross], {**table, "tolerance": {"nats": 1.0}})["ok"]          # a table without a margin
    # every class with two or more probes has a cross probe, even with a small cross share
    names = [m["adapters"][i % 8] for i in range(400)]
    picks = K.choose_probes(names, ["head" if i % 2 else "tail" for i in range(400)], 0.01, seed=1, cross_fraction=0.01)
    assert sum(1 for k, _ in picks.values() if k == "cross") >= 2


# Scoring several adapters at once, and continuing from answers kept from an earlier build, give the same table.
def test_batched_and_resumed_builds_give_the_same_table(cat):
    d, m, model, table = cat
    inner = reference_scorer(model, d)
    calls = []

    def batch(names, prompts, precision):
        calls.append(len(names))
        return [inner(n, p, precision) for n, p in zip(names, prompts)]
    seen = {}
    t = K.build_table(m, VOCAB, IN, inner, score_batch=batch, batch=8, seen=seen)
    assert t == table and max(calls) > 1 and any(k[2] > 0 for k in seen)          # later probe prompts are batched too
    def never(*a):
        raise AssertionError("everything was in the answers kept")
    assert K.build_table(m, VOCAB, IN, never, score_batch=never, batch=8, seen=dict(seen)) == table


# The base model is part of the calibration: a table is only built if the base is far from every reference.
def test_base_model_is_in_the_separation(cat):
    d, m, model, table = cat
    seen = []
    from bench.loadgen.toyengine import reference_scorer
    inner = reference_scorer(model, d)

    def spy(name, ids, precision):
        seen.append(name)
        return inner(name, ids, precision)
    K.build_table({**m, "entries": m["entries"][:4]}, VOCAB, IN, spy, calibrate_on=4)
    assert seen.count(None) >= 4                      # once per adapter and probe prompt taken
    assert sum(1 for n in seen if n is not None) >= 3 * 4       # fp32 and bf16 of its own, and a neighbour's weights
