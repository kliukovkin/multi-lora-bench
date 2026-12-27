"""Pilot P0 logic (bench/p0.py): matched rate, warm = steady state, residency from load events, cold runs,
the matrix and its estimate. No GPU."""

import json
import os
from pathlib import Path

import pytest

from bench import p0 as P
from bench.loadgen.toyengine import ToyEngine

REPO = Path(__file__).resolve().parents[1]


# One rate for every cell: a fraction of the lowest T-32 warm goodput; searched once, then held.
def test_matched_rate_once_then_held():
    m = P.matched_rate({"vllm-t32": 8.0, "sglang-t32": 6.0}, fraction=0.7)
    assert m["rate"] == pytest.approx(4.2) and m["from_cell"] == "sglang-t32"
    with pytest.raises(ValueError):
        P.matched_rate({"vllm-t32": 8.0, "sglang-t32": None})          # a reference without a result: no rate
    with pytest.raises(ValueError):
        P.matched_rate({})
    spec = {"from": ["vllm-t32", "sglang-t32"], "fraction": 0.7}
    ev = [{"event": "reference_goodput", "cell": "vllm-t32", "goodput_rps": 8.0}]
    with pytest.raises(ValueError):
        P.resolve_matched_rate(ev, spec)                                # the second reference has not run
    ev.append({"event": "reference_goodput", "cell": "sglang-t32", "goodput_rps": 6.0})
    got = P.resolve_matched_rate(ev, spec)
    ev += [{"event": "matched_rate", "matched": got}, {"event": "reference_goodput", "cell": "sglang-t32", "goodput_rps": 9.0}]
    assert P.resolve_matched_rate(ev, spec)["rate"] == pytest.approx(4.2)   # held, not searched again
    assert P.goodput_retained(3.0, 6.0) == 0.5 and P.goodput_retained(None, 6.0) is None


# Warm: the hit rate of 3 consecutive 60 s windows within 0.02; a rate that is still climbing is not warm.
def test_steady_state_three_windows():
    climbing = [0.10, 0.30, 0.50, 0.62, 0.70, 0.75]
    assert not P.steady_state(climbing)["reached"]
    s = P.steady_state(climbing + [0.76, 0.765, 0.77, 0.99])
    assert s["reached"] and s["after_windows"] == 8 and s["windows"] == 3     # 0.75, 0.76, 0.765
    assert not P.steady_state([0.8, None, 0.8, 0.8])["reached"] and not P.steady_state([0.8, 0.8])["reached"]
    assert not P.steady_state([0.0, 0.0, 0.0, 0.0])["reached"]          # a cache that never hits is not warm
    # the band is never below the sampling noise of a window: 300 requests at 0.8 -> 3 x 0.023
    assert P.steady_tolerance(0.8, 300) == pytest.approx(3 * (0.16 / 300) ** 0.5) and P.steady_tolerance(0.8, 1e6) == 0.02
    noisy = [0.78, 0.83, 0.80]
    assert not P.steady_state(noisy)["reached"] and P.steady_state(noisy, n_per_window=300)["reached"]
    assert not P.steady_state([0.5, 0.65, 0.8], n_per_window=300)["reached"]   # still climbing
    times = [i * 0.5 for i in range(360)]                               # 180 s, 2 req/s
    hits = [t >= 60 for t in times]
    assert P.hit_rates(times, hits) == [0.0, 1.0, 1.0]
    seq = iter([0.2, 0.5, 0.7, 0.71, 0.705, 0.9])
    w = P.warm_until_steady(lambda i: next(seq), max_windows=10)
    assert w["reached"] and w["after_windows"] == 5
    assert not P.warm_until_steady(lambda i: i / 10, max_windows=6)["reached"]


# Residency comes from the engine's load and evict events; without events it is "unknown", never a guess.
def test_residency_from_load_events_else_unknown():
    reqs = [{"adapter": "a", "t": 10.0}, {"adapter": "a", "t": 12.0}, {"adapter": "b", "t": 13.0},
            {"adapter": "a", "t": 20.0}, {"adapter": None, "t": 21.0}]
    assert P.residency(reqs, None) == ["unknown"] * 5 and P.residency(reqs, []) == ["unknown"] * 5
    ev = [{"t": 11.0, "event": "load", "adapter": "a"}, {"t": 15.0, "event": "evict", "adapter": "a"},
          {"t": 14.0, "event": "load", "adapter": "b"}]
    # first touch of a: cold; repeat: resident; b arrives before its load: cold; a again after eviction: cold
    assert P.residency(reqs, ev) == ["cold", "resident", "cold", "cold", "base"]
    assert P.residency(reqs, ev, resident_at_start={"a"})[0] == "resident"
    # events that cannot be the whole story give "unknown": other names, or more loaded than the cache holds
    assert P.residency(reqs, [{"t": 1.0, "event": "load", "adapter": "GB"}]) == ["unknown"] * 5
    many = [{"t": 1.0 + i, "event": "load", "adapter": x} for i, x in enumerate("abc")]
    assert P.residency(reqs, many, capacity=2) == ["unknown"] * 5
    assert P.residency(reqs, many, capacity=3)[:2] == ["resident", "resident"]
    # the real lines of vLLM 0.34 and SGLang 0.5.23 (from this repository's logs): no year, no milliseconds
    real = ["(APIServer pid=1) INFO 11-24 19:58:55 [serving.py:229] Loaded new LoRA adapter: name 'lora0000', path 'x'",
            "[2026-11-25 03:50:45] LoRA adapter loading completes: LoRARef(lora_id=ab, lora_name=a0000, lora_path=/x/a0000, pinned=False). avail mem=6.48 GB",
            "[2026-11-25 03:50:45] Start load Lora adapter. Lora name=a0000, path=/x/a0000"]
    got_real = P.load_events(real, year=2026)
    assert [(e["event"], e["adapter"]) for e in got_real] == [("load", "lora0000"), ("load", "a0000")]
    assert __import__("time").localtime(got_real[0]["t"])[:5] == (2026, 11, 24, 19, 58)
    eng = ToyEngine()
    eng.events = [{"t": 1766400000.25, "event": "load", "adapter": "lora0007"},
                  {"t": 1766400001.5, "event": "evict", "adapter": "lora0007"}]
    got = P.load_events(eng.log_lines() + ["no timestamp: Loaded new LoRA adapter: name 'x'"])
    assert [(e["event"], e["adapter"]) for e in got] == [("load", "lora0007"), ("evict", "lora0007")]
    assert got[0]["t"] == pytest.approx(1766400000.25, abs=0.002)
    assert P.load_events(["2026-12-22 10:00:00,000 INFO something else"]) == []
    assert P.simulated_hit_rate(["a", "b", "a", "c", "b", None], capacity=2) == pytest.approx(1 / 5)


# Both engines stamp whole seconds. A load counts from the end of its second: the request that caused it, and
# any request in that second, is cold. An eviction counts from the start of its second.
def test_whole_second_stamps_do_not_make_a_first_touch_resident():
    import time
    t0 = time.mktime(time.strptime("2026-12-23 06:00:00", "%Y-%m-%d %H:%M:%S"))
    sglang = ["[2026-12-23 06:00:00] LoRA adapter loading completes: LoRARef(lora_id=id7, lora_name=lora0007, lora_path=/x, pinned=False).",
              "[2026-12-23 06:00:00] LoRA adapter loading completes: LoRARef(lora_id=id8, lora_name=lora0008, lora_path=/x, pinned=False).",
              "[2026-12-23 06:00:10] LoRA adapter 'id7': loaded weights for target modules ['q_proj']",
              "[2026-12-23 06:00:20] Evicting LoRA id7 from buffer slot 3.",
              "[2026-12-23 06:00:30] LoRA adapter 'id8': loaded weights for target modules ['q_proj']",
              "[2026-12-23 06:00:30] Evicting LoRA id8 from buffer slot 2."]
    ev = P.load_events(sglang, "sglang")
    assert [(e["event"], e["adapter"], e["t"] - t0, e["res"]) for e in ev] == [
        ("load", "lora0007", 10.0, 1.0), ("evict", "lora0007", 20.0, 1.0), ("load", "lora0008", 30.0, 1.0), ("evict", "lora0008", 30.0, 1.0)]
    at = lambda a, s: {"adapter": a, "t": t0 + s}                                    # noqa: E731
    reqs = [at("lora0007", 10.2),      # the first touch, in the second of its own load: cold (was "resident")
            at("lora0007", 10.9),      # same second: the stamp does not say which came first: cold
            at("lora0007", 11.0),      # the second is over: resident
            at("lora0007", 19.9),      # resident until the second of the eviction starts
            at("lora0007", 20.1),      # in the second of the eviction: cold
            at("lora0008", 30.5), at("lora0008", 31.5)]   # loaded and evicted within one second: never resident
    assert P.residency(reqs, ev) == ["cold", "cold", "resident", "resident", "cold", "cold", "cold"]
    vllm = ["(APIServer pid=1) INFO 12-23 06:00:00 [serving.py:229] Loaded new LoRA adapter: name 'lora0001', path 'x'",
            "(EngineCore pid=2) DEBUG 12-23 06:00:05 [lora_model_runner_mixin.py:1] Activating LoRA. int id: 1, slot index: 0"]
    ev = P.load_events(vllm, "vllm", year=2026)
    assert P.residency([at("lora0001", 5.4), at("lora0001", 6.0)], ev) == ["cold", "resident"]
    # a stamp with milliseconds keeps its place: 1 ms after the load the adapter is resident
    exact = [{"t": t0 + 10.200, "res": 0.001, "event": "load", "adapter": "a"}]
    assert P.residency([at("a", 10.2), at("a", 10.201)], exact) == ["cold", "resident"]


# A card shared with a model that stays loaded: its resident memory is allowed, its work during a run is not.
def test_shared_card_another_process_at_work_is_seen():
    from bench import p0engine as R
    ours = lambda pid: pid in (10, 11)                                                # noqa: E731
    seen = {}
    assert R.new_foreign(seen, [(77, 1000, 35)], ours) == [(77, 35)] and seen == {77: 1000}     # the neighbour works
    assert R.new_foreign(seen, [(77, 1000, 35)], ours) == []                          # the same sample again: nothing new
    assert R.new_foreign(seen, [(77, 2000, 12), (10, 2000, 90)], ours) == [(77, 12)]  # a new one; our engine is not foreign
    assert R.new_foreign(seen, [(77, 3000, 0), (11, 3000, 80)], ours) == []           # a sample with no utilization
    assert R.new_foreign(seen, [], ours) == []                                        # NVML: "not found" while nobody works
    w = R.NeighbourWatch.__new__(R.NeighbourWatch)                                    # the sentence a run gets
    w.hits, w.polls = [(77, 35), (77, 12)], 3
    w._halt, w.join, w._poll = type("E", (), {"set": lambda s: None})(), lambda timeout=0: None, lambda record=True: None
    assert "1 other process(es) used the GPU during the run (2 samples, up to 35 %)" in w.stop()[0]
    w.hits = []
    assert w.stop() == []


# Before any clock starts the driver sends one base-model request with a probe's fields (vLLM stalls once on the
# first request with logprobs); it names no adapter.
def test_probe_path_is_warmed_with_the_probe_fields():
    from bench import canary as K
    from bench import p0engine as R
    b = R.probe_warm_body("Qwen/Qwen3-1.7B", None)
    assert b["model"] == "Qwen/Qwen3-1.7B" and b["stream"] is True and b["max_tokens"] == b["min_tokens"] == 8
    assert all(b[k] == v for k, v in K.REQUEST_FIELDS.items()) and b["logprobs"] == K.K_REQUEST
    s = R.probe_warm_body("base", {"_probe_fields": R.SGLANG_PROBE_FIELDS, "x": 1})
    assert s["skip_special_tokens"] is False and s["logprobs"] == K.K_REQUEST and s["x"] == 1
    assert "_probe_fields" not in s and "return_tokens_as_token_ids" not in s


# A cold run lasts at least 600 s and long enough to touch 20 % of the catalog.
def test_cold_duration_touches_a_fifth_of_the_catalog():
    assert P.coverage_duration(32, "uniform", 5.0) == 600.0
    assert P.coverage_duration(8192, "zipf:1.0", 10.0) == 600.0
    d = P.coverage_duration(8192, "zipf:1.0", 2.0)
    assert d > 600 and P.expected_distinct(8192, "zipf:1.0", 2.0 * d) >= 1.05 * 0.2 * 8192    # 5 % above the need
    assert P.expected_distinct(8192, "zipf:1.0", 2.0 * (d - 5)) < 1.05 * 0.2 * 8192
    assert P.coverage_duration(8192, "zipf:1.0", 2.0, margin=1.0) < d
    assert P.expected_distinct(4, "uniform", 1) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        P.coverage_duration(8192, "zipf:1.0", 0.001)


# The cold state names its eviction method and says whether it was confirmed; without the system call it
# says "none" instead of claiming a cold cache.
def test_cold_state_names_its_method(tmp_path):
    files = []
    for i in range(3):
        f = tmp_path / f"a{i}.bin"
        f.write_bytes(os.urandom(1 << 16))
        files.append(f)
    rep = P.cold_state(files, host_ram_bytes=1 << 34)
    assert rep["files"] == 3 and rep["bytes"] == 3 << 16 and rep["working_set_larger_than_ram"] is False
    if hasattr(os, "posix_fadvise"):
        assert rep["method"].startswith("per-file eviction") and rep["confirmed"] in (True, False, None)
    else:
        assert rep["method"] == "none" and rep["confirmed"] is None and "not available" in rep["note"]
    frac = P._resident_fraction(files)
    assert frac is None or 0.0 <= frac <= 1.0
    r = P.read_rate(files)
    assert r["bytes"] == 3 << 16 and r["mib_per_s"] > 0


# matrices/p0.json is what bench.p0 builds, and holds the cells the plan names.
def test_matrix_file_matches_the_plan():
    m = P.build_matrix()
    assert json.loads((REPO / "matrices" / "p0.json").read_text()) == m
    cells, d = m["cells"], m["defaults"]
    assert len({c["id"] for c in cells}) == len(cells)
    assert {c["engine"] for c in cells} == {"vllm", "sglang"} and m["engines"]["vllm"]["version"] == "0.35"
    assert {(c["n_adapters"], c["sampler"]) for c in cells} == {(32, "uniform"), (128, "zipf:1.0"), (1024, "zipf:1.0"),
                                                                 (8192, "zipf:1.0")}
    assert {c["state"] for c in cells} == {"cold", "warm"}
    for profile in ("census", "small"):
        assert len({c["setting"] for c in cells if c["profile"] == profile}) == 3
    assert all(c["seeds"] == [0, 1, 2] for c in cells if c["state"] == "warm")
    for c in (c for c in cells if c["state"] == "warm"):
        assert {x["seeds"][0] for x in cells if x["id"].startswith(c["id"][:-5] + "-cold-s")} == {0, 1, 2}
    assert (d["base_model"], d["dtype"], d["input_len"], d["output_len"], d["ignore_eos"]) == ("Qwen/Qwen3-1.7B", "bfloat16", 1600, 200, True)
    assert (d["arrival"], d["cv"], d["ttft_slo"], d["tpot_slo"], d["probe_fraction"]) == ("gamma", 2.0, 1.0, 0.1, 0.01)
    refs = [c for c in cells if c.get("reference")]
    assert sorted(c["id"] for c in refs) == sorted(d["matched_rate"]["from"]) and len(refs) == 2
    assert all(c["workload"] == "t32" and c["state"] == "warm" for c in refs) and cells[0].get("reference")
    assert all(c["profile"] == "small" for c in cells if c["n_adapters"] == 8192)
    assert m["catalogs"]["census"]["n"] == 1024 and m["catalogs"]["small"]["n"] == 8192


# The estimate: hours by stage, disk and memory; the slots of every setting fit a 16 GB card next to the model.
def test_estimate_for_the_5080():
    e = P.estimate(P.build_matrix())
    assert e["cells"] == e["warm_cells"] + e["cold_launches"] == 36 + 108
    assert e["hours_total"] == pytest.approx(sum(e["hours_by_stage"].values()), abs=0.2)
    assert 15 < e["hours_by_stage"]["1"] < 30 and e["hours_total"] < 80
    assert 69 < e["disk_gib"]["census"] < 71 and 48 < e["disk_gib"]["small"] < 50
    assert all(v["gpu_slots_gib"] <= 4.5 for v in e["memory_by_setting"].values())
    assert all(v["host_cache_gib"] <= 10 for v in e["memory_by_setting"].values())


# The two real engines log slot loads and evictions by an internal id (read in their source, see
# ENGINE_LOAD_PATTERNS). The id is tied to a name by a registration line; an id without a name makes the
# whole run's residency "unknown" instead of a partial split.
def test_real_engine_log_lines_map_ids_to_names():
    vllm = [
        "INFO 12-22 10:00:00 [serving.py:229] Loaded new LoRA adapter: name 'lora0000', path '/c/lora0000'",
        "INFO 12-22 10:00:01 [serving.py:333] Resolved and loaded LoRA adapter 'lora0001' using FilesystemResolver",
        "DEBUG 12-22 10:00:02 [model_manager.py:374] Activating LoRA. int id: 2, slot index: 0",
        "DEBUG 12-22 10:00:03 [model_manager.py:71] Removing adapter int id: 2",
        "DEBUG 12-22 10:00:04 [model_manager.py:374] Activating LoRA. int id: 1, slot index: 0",
    ]
    ev = P.load_events(vllm, "vllm", year=2026)
    assert [(e["event"], e["adapter"]) for e in ev] == [("load", "lora0001"), ("evict", "lora0001"), ("load", "lora0000")]
    assert ev[1]["t"] - ev[0]["t"] == pytest.approx(1.0) and P.unmapped(ev) == 0
    assert P.load_events(vllm, "vllm") == []          # no year: the stamp cannot be placed, nothing is guessed
    sgl = [
        "[2026-12-22 10:00:00,100] INFO LoRA adapter loading completes: LoRARef(lora_id='ab12', lora_name='lora0003', lora_path='/c/lora0003', pinned=None). avail mem=9.10 GB",
        "[2026-12-22 10:00:01,200] INFO LoRA adapter 'ab12': loaded weights for target modules ['q_proj'].",
        "[2026-12-22 10:00:02,300] DEBUG Evicting LoRA ab12 from buffer slot 3.",
        "[2026-12-22 10:00:03,000] DEBUG Evicting LoRA ffff from buffer slot 1.",
    ]
    ev = P.load_events(sgl, "sglang")
    assert [(e["event"], e["adapter"]) for e in ev] == [("load", "lora0003"), ("evict", "lora0003"), ("evict", None)]
    assert ev[2]["id"] == "ffff" and P.unmapped(ev) == 1
    reqs = [{"adapter": "lora0003", "t": ev[0]["t"] + 0.5}]
    assert P.residency(reqs, ev) == ["unknown"]        # one unmapped event: no partial split
    assert P.residency(reqs, ev[:2]) == ["resident"]


# SGLang keys top log-probabilities by token text: the parser maps texts back to ids, fragments included.
def test_text_parser_maps_token_texts_to_ids():
    from bench import canary as K

    class Tok:
        pieces = {0: "a", 1: "Ġb", 2: "å", 3: "a"}          # 2 is a lone byte 0xE5 in the byte-level table

        def decode(self, ids):
            return {0: "a", 1: " b", 2: "\ufffd", 3: "a"}[ids[0]]

        def convert_ids_to_tokens(self, i):
            return self.pieces[i]
    t = K.token_texts(Tok(), range(4))
    assert t == {"a": [0, 3], " b": [1], "\xe5": [2]}
    parse = K.text_parser(t)
    chunk = {"choices": [{"logprobs": {"top_logprobs": [{"a": -0.1, " b": -2.0, "\xe5": -3.0, "zz": -9.0}]}}]}
    assert parse(chunk) == {0: -0.1, 3: -0.1, 1: -2.0, 2: -3.0}
    assert parse({"choices": [{"logprobs": {"top_logprobs": [{"token_id:7": -0.5}]}}]}) == {7: -0.5}   # ids still win
    assert parse({"choices": [{}]}) is None


# vLLM's resolver names adapters by abs(hash(name)): ids given beforehand map the log lines.
def test_load_events_with_known_ids():
    from bench import p0 as P
    lines = ["DEBUG 12-22 10:00:01 [worker_manager.py:1] Activating LoRA. int id: 987654321, slot index: 0",
             "INFO 12-22 10:00:01 [serving.py:1] Loaded new LoRA adapter: name 'lora0007', path '/c/lora0007'",
             "DEBUG 12-22 10:00:05 [worker_manager.py:1] Removing adapter int id: 987654321"]
    ev = P.load_events(lines, "vllm", year=2026, id_names={"987654321": "lora0007"})
    assert [(e["event"], e["adapter"]) for e in ev] == [("load", "lora0007"), ("evict", "lora0007")]
    assert P.unmapped(ev) == 0


def test_real_driver_config_and_smoke_matrix(tmp_path):
    import json
    import sys

    from bench import p0engine as R
    from bench.catalog import generate
    from bench.loadgen.toyengine import TOY_CONFIG, toy_canary
    from bench.repo_env import REPO
    m = json.loads((REPO / "matrices" / "p0.json").read_text())
    d = tmp_path / "cat"
    man = generate(d, "Qwen/Qwen3-1.7B", TOY_CONFIG, 200, profile="census", **toy_canary())
    ads = {n: d / n for n in man["adapters"]}
    cell = next(c for c in m["cells"] if c["engine"] == "vllm" and c["state"] == "warm")
    cfg = R.EngineDriver(m, man, d, tmp_path).config(cell, ads)
    assert cfg.engine_venv == ".venv-vllm-0.35" and cfg.max_cpu_loras == cell["engine_config"]["max_cpu_loras"]
    assert cfg.memory_arm == "equal_knob" and cfg.max_lora_rank == man["max_rank"]
    cell = next(c for c in m["cells"] if c["engine"] == "sglang" and c["state"] == "warm")
    drv = R.EngineDriver(m, man, d, tmp_path)
    assert drv.config(cell, ads).max_cpu_loras == 200 and drv._row["host_cap_asked"] == cell["engine_config"]["max_cpu_loras"]
    s = R.smoke_matrix(m)
    assert len(s["cells"]) == 6 and {c["engine"] for c in s["cells"]} == {"vllm", "sglang"}
    assert set(m["defaults"]["matched_rate"]["from"]) <= {c["id"] for c in s["cells"]}
    assert R.RESOLVER_ENV["HF_HUB_OFFLINE"] == "0" and "PYTHONHASHSEED" not in R.RESOLVER_ENV   # seen on vLLM 0.35.0


def test_cpu_ticks_one_pass_counts_this_process_and_its_group():
    import os
    from bench import guard
    sum(range(3_000_000))                              # make sure this process has used some ticks
    eng, cli = guard._proc_cpu_ticks(os.getpgid(0), os.getpid())
    assert cli > 0 and eng >= cli                      # this process is a member of its own group
    assert guard._proc_cpu_ticks(None, os.getpid()) == (0, cli) or guard._proc_cpu_ticks(None, os.getpid())[0] == 0


def test_run_plan_restores_the_switch_interval():
    import asyncio
    import sys
    from bench.loadgen.runner import LoadSpec, run_plan
    was = sys.getswitchinterval()
    spec = LoadSpec.__new__(LoadSpec)
    spec.output_len, spec.request_timeout_s, spec.drain_timeout_s = 8, 1.0, 1.0
    asyncio.run(run_plan([], spec, "http://127.0.0.1:9", {}))
    assert sys.getswitchinterval() == was


def test_a_run_that_only_sent_late_does_not_use_up_an_attempt():
    from bench.p0run import only_send_lag
    assert only_send_lag("seed 0: 14 of 238 sends late by > 5 ms (allowed 5; p99 send lag 11.97 ms)")
    two = ("seed 0: 7 of 238 sends late by > 5 ms (allowed 5; p99 send lag 7.22 ms); "
           "seed 1: 9 of 292 sends late by > 5 ms (allowed 5; p99 send lag 8.54 ms)")
    assert only_send_lag(two)
    assert only_send_lag("; ".join([two] * 5)[:500])            # a stored reason cut at 500 characters
    assert not only_send_lag(two + "; seed 0: own probe failed")
    assert not only_send_lag("RuntimeError: engine did not start") and not only_send_lag(None)


def test_a_long_wait_ends_on_time():
    # one asyncio.sleep(3) wakes about 3 ms late on Linux (timeout slack, 0.1 % of the wait); sleep_until does not
    import asyncio
    import time
    from bench.loadgen.runner import sleep_until

    async def late():
        target = time.perf_counter() + 3.0
        await sleep_until(target)
        return time.perf_counter() - target
    lag = asyncio.run(late())
    assert 0 <= lag < 0.001, lag


def test_slots_busy_reads_only_the_flag():
    from bench.p0engine import slots_busy
    assert not slots_busy([{"id": 0, "is_processing": False, "prompt": "secret"}, {"id": 1, "is_processing": False}])
    assert slots_busy([{"id": 0, "is_processing": False}, {"id": 1, "is_processing": True}])
    assert slots_busy([{"id": 0, "state": 1}]) and not slots_busy([{"id": 0, "state": 0}]) and not slots_busy([])


def test_slots_watch_trips_on_work_and_when_blind():
    import time
    from bench.p0engine import SlotsWatch
    answers = iter([False, False, True])
    w = SlotsWatch("unused", period_s=0.01, read=lambda: next(answers))
    w.start()
    assert w.tripped.wait(2)
    w.stop()

    def unseen():
        raise OSError("no answer")
    w = SlotsWatch("unused", period_s=0.01, read=unseen)
    w.period_s = 0.01
    t = time.monotonic()
    w.start()
    assert w.tripped.wait(10) and time.monotonic() - t >= 4      # blind for 5 s, then it trips
    w.stop()


def test_wait_quiet_needs_a_quiet_stretch():
    from bench.p0engine import SlotsWatch
    busy_then_idle = iter([True] + [False] * 100)
    assert SlotsWatch("unused", period_s=0.01, read=lambda: next(busy_then_idle)).wait_quiet(1.0, limit_s=10)
    assert not SlotsWatch("unused", period_s=0.01, read=lambda: True).wait_quiet(1.0, limit_s=2)


def test_run_unless_abandons_a_run_when_tripped():
    import asyncio
    import threading
    from bench.p0engine import run_unless

    async def long_run():
        await asyncio.sleep(30)
        return "finished"

    async def short_run():
        return ("recs", "meta")
    ev = threading.Event()
    threading.Timer(0.2, ev.set).start()
    assert asyncio.run(run_unless(long_run(), ev)) is None
    assert asyncio.run(run_unless(short_run(), threading.Event())) == ("recs", "meta")
