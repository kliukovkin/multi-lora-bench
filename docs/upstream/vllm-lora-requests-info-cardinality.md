# [Bug][Metrics] `vllm:lora_requests_info` grows without bound: one series per distinct adapter set ever seen (2.8 MB `/metrics` after 30 min)

**Versions:** vllm 0.34.0 (latest on PyPI, released 2026-11-16), torch 2.14.0+cu132, Linux x86_64 (WSL2),
NVIDIA RTX 5080, `--enable-lora --max-loras 16 --max-cpu-loras 128`, 128 runtime-registered adapters.

## What happens

`vllm:lora_requests_info` is a gauge whose labels `running_lora_adapters` and `waiting_lora_adapters`
are comma-separated adapter sets, and whose value is the last-update timestamp. Every new combination of
running/waiting adapters creates a new series, and old series are never removed. Under multi-adapter
traffic (Zipf α 1.2 over 128 adapters, ~13 req/s, 16 GPU slots) we measured:

- **9,862 `vllm:lora_requests_info` series and a 2.8 MB, 10,517-line `/metrics` response about 25 minutes
  after server start.** Every other metric together is ~650 lines.
- The response keeps growing for the server's lifetime (932 KB a few minutes into a fresh launch).
- Parsing it costs a Prometheus scraper real CPU: 27 ms per scrape in a Python client. It also bloats
  any TSDB, and the number of series grows combinatorially with the number of adapters.

## Minimal reproduction

```bash
VLLM_ALLOW_RUNTIME_LORA_UPDATING=True python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen3-1.7B --enable-lora --max-loras 16 --max-cpu-loras 128 --max-lora-rank 16 --port 8000
# register N adapters via POST /v1/load_lora_adapter, then send requests across random subsets of them
python scripts/repro/vllm_metrics_cardinality.py     # prints series count and /metrics size every 30 s
curl -s localhost:8000/metrics | grep -c '^vllm:lora_requests_info'
```

## Expected

A bounded number of series. For example, per-adapter gauges (`vllm:lora_running_requests{lora_name=…}`),
as proposed in #13303, or at least removing stale series of the info gauge when the label set changes.

## Related

- vllm-project/vllm#13303 (design discussion: comma-separated adapter labels described as misguided;
  per-adapter labels proposed).
- vllm-project/vllm#45325 (notes each label permutation creates a new series).
- vllm-project/vllm#63261 (open): fixes *which* adapters appear in the labels, not the series growth.
No report quantifying the growth or fixing it was found on 2026-11-25.
