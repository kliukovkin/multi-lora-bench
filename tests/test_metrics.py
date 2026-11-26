"""Unit tests for engine metrics parsing, LRU slot simulation, stationarity and popularity buckets."""

from bench.engines.metrics import canon, parse, simulate_lru_misses
from bench.loadgen.runner import LoadSpec, Record, stationarity, popularity_buckets

PROM = """# HELP vllm:num_requests_waiting x
vllm:num_requests_waiting{model_name="m"} 3.0
vllm:num_requests_running{model_name="m"} 12.0
vllm:kv_cache_usage_perc{model_name="m"} 0.42
vllm:num_preemptions_total{model_name="m"} 5.0
vllm:lora_requests_info{max_lora="16",running_lora_adapters="a1,a2",waiting_lora_adapters=""} 1.7e9
vllm:prompt_tokens_total{model_name="m"} 99
"""


# Prometheus text: keep queue/kv/lora series, map to canonical names, read the running-adapter label.
def test_parse_and_canon():
    raw = parse(PROM)
    assert not any(k.startswith("vllm:prompt_tokens_total") for k in raw)
    c = canon(raw)
    assert (c["waiting"], c["running"], c["kv_usage"], c["preemptions_total"]) == (3.0, 12.0, 0.42, 5.0)
    assert c["running_lora_adapters"] == ["a1", "a2"]


# LRU with 2 slots over a,b,a,c,b: misses a,b,c,b -> 4; base (None) requests do not touch slots.
def test_lru():
    assert simulate_lru_misses(["a", "b", "a", "c", "b"], 2) == 4
    assert simulate_lru_misses(["a", None, "a"], 1) == 1


def rec(t, ttft):
    return Record(id=0, adapter=None, scheduled_s=t, ttft_s=ttft)


# Flat TTFT over 60 s is stationary; TTFT climbing from 0.1 s to 3 s is not.
def test_stationarity():
    flat = [rec(t, 0.1) for t in range(60)]
    assert stationarity(flat)["stationary"] is True
    rising = [rec(t, 0.1 + 0.05 * t) for t in range(60)]
    assert stationarity(rising)["stationary"] is False


# A growing engine waiting queue (1 -> 30) makes a probe non-stationary even if TTFT is flat.
def test_stationarity_queue():
    flat = [rec(t, 0.1) for t in range(60)]
    q = [(float(t), 1.0 if t < 20 else 30.0) for t in range(60)]
    assert stationarity(flat, engine_waiting=q)["stationary"] is False


# Zipf 1.2 over 128 adapters: head (first 50 % of traffic) is a few adapters, tail (beyond 90 %) is most of them.
def test_popularity_buckets():
    cat = [f"a{i:04d}" for i in range(128)]
    b = popularity_buckets(LoadSpec(rate=1, duration_s=1, input_len=1, output_len=1, sampler="zipf:1.2"), cat)
    n = {k: sum(1 for v in b.values() if v == k) for k in ("head", "middle", "tail")}
    assert sum(n.values()) == 128 and n["head"] < 10 and n["tail"] > n["head"]


# A probe that saturates within its first 10 s (TTFT 1.9 s in window 0, ~3.5 s afterwards; stage-0 SGLang
# uniform-128) is non-stationary even though first third vs last third rises only 1.3x.
def test_stationarity_early_saturation():
    ttft = [1.92, 3.24, 3.07, 3.92, 3.63, 3.11]
    recs = [rec(10 * w + i, v) for w, v in enumerate(ttft) for i in range(10)]
    st = stationarity(recs)
    assert st["stationary"] is False and "first window" in st["reasons"][0]


# C23: 2 of 1149 requests with a 2-token first chunk keep the probe valid (counted); 2 of 100 do not.
def test_first_chunk_tolerance():
    from bench.loadgen.runner import SLO, summarize
    spec = LoadSpec(rate=1, duration_s=1, input_len=4, output_len=8, sampler="uniform")

    def recs(n, bad):
        out = []
        for i in range(n):
            out.append(Record(id=i, adapter=None, scheduled_s=float(i), send_s=float(i), send_lag_s=0.0, ttft_s=0.1,
                              tpot_s=0.01, prompt_tokens=4, completion_tokens=8, n_chunks=8,
                              first_chunk_tokens=2 if i < bad else 1, end_s=float(i) + 1))
        return out
    meta = {"run_end_s": 10.0, "dispatch_end_s": 10.0}
    a = summarize(recs(1149, 2), spec, SLO(), meta)
    assert a["valid"] and a["n_first_chunk_not_one_token"] == 2
    b = summarize(recs(100, 2), spec, SLO(), meta)
    assert not b["valid"]


# parse_fast keeps only wanted series and, for vLLM's high-cardinality lora_requests_info, only the newest
# series (largest timestamp value): here the second one, running a3.
def test_parse_fast_lora_newest():
    from bench.engines.metrics import canon, parse_fast
    text = PROM + 'vllm:lora_requests_info{max_lora="16",running_lora_adapters="a3",waiting_lora_adapters=""} 1.8e9\n'
    raw = parse_fast(text)
    assert canon(raw)["running_lora_adapters"] == ["a3"]
    assert sum(1 for k in raw if k.startswith("vllm:lora_requests_info")) == 1
    assert canon(raw)["waiting"] == 3.0 and not any(k.startswith("vllm:prompt_tokens_total") for k in raw)


# C36: 3 late sends of 239 pass (the 2026-11-26 v0.34.0 smoke probe had 5, the allowed maximum); 6 of 239 fail; at n = 2000,
# 25 late sends (> 1 %) fail and 15 pass -- the same as the old p99 gate at large n.
def test_send_lag_late_count_gate():
    from bench.loadgen.runner import SLO, summarize
    spec = LoadSpec(rate=1, duration_s=1, input_len=4, output_len=8, sampler="uniform")

    def recs(n, late):
        return [Record(id=i, adapter=None, scheduled_s=float(i), send_s=float(i), send_lag_s=0.009 if i < late else 0.0001,
                       ttft_s=0.1, tpot_s=0.01, prompt_tokens=4, completion_tokens=8, n_chunks=8, first_chunk_tokens=1,
                       end_s=float(i) + 1) for i in range(n)]
    meta = {"run_end_s": 10.0, "dispatch_end_s": 10.0}
    assert summarize(recs(239, 3), spec, SLO(), meta)["valid"]
    assert not summarize(recs(239, 6), spec, SLO(), meta)["valid"]
    assert summarize(recs(2000, 15), spec, SLO(), meta)["valid"]
    s = summarize(recs(2000, 25), spec, SLO(), meta)
    assert not s["valid"] and s["n_late_sends"] == 25 and s["late_sends_allowed"] == 20


# C38: lag_gate="record" keeps the probe valid and carries the flag instead.
def test_send_lag_record_mode():
    from bench.loadgen.runner import SLO, summarize
    spec = LoadSpec(rate=1, duration_s=1, input_len=4, output_len=8, sampler="uniform")
    recs = [Record(id=i, adapter=None, scheduled_s=float(i), send_s=float(i), send_lag_s=0.009 if i < 20 else 0.0001,
                   ttft_s=0.1, tpot_s=0.01, prompt_tokens=4, completion_tokens=8, n_chunks=8, first_chunk_tokens=1,
                   end_s=float(i) + 1) for i in range(300)]
    meta = {"run_end_s": 10.0, "dispatch_end_s": 10.0}
    assert not summarize(recs, spec, SLO(), meta)["valid"]
    s = summarize(recs, spec, SLO(), meta, lag_gate="record")
    assert s["valid"] and s["send_lag_flag"].startswith("20 of 300")
