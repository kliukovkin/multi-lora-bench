# [Bug] `/v1/completions` and `/v1/chat/completions`: a bare LoRA adapter name in `model` is served by the base model with HTTP 200

**Versions:** sglang 0.5.23 (latest on PyPI, released 2026-10-30), torch 2.14.1+cu132, Linux x86_64 (WSL2),
NVIDIA RTX 5080. Also checked on `main` 2026-11-25: `python/sglang/srt/entrypoints/openai/serving_base.py`
`_parse_model_parameter` is unchanged.

## What happens

With an adapter registered as `my-adapter` (`--lora-paths`, or `POST /load_lora_adapter`), a completion
request with `"model": "my-adapter"` returns **HTTP 200 with exactly the base model's output**. No adapter
is applied and there is no error or warning. `"model": "<base>:my-adapter"` (or `lora_path`) works.

`_parse_model_parameter` returns `(model, None)` for any name without `:`, so `_resolve_lora_path` falls
back to the (absent) `lora_path`. Meanwhile `_validate_model` documents that adapters may be addressed
**by name** as well as by `base:adapter`, and accepts the bare name. So validation and routing disagree.

This silently invalidates any benchmark or client that uses vLLM's convention (`model = adapter name`),
for example kubernetes-sigs/inference-perf's `lora_traffic_split` (see the linked draft).

## Minimal reproduction

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B --port 8000 \
  --enable-lora --max-lora-rank 16 --lora-target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
curl -s localhost:8000/load_lora_adapter -H 'Content-Type: application/json' \
  -d '{"lora_name":"a1","lora_path":"/path/to/any/peft/adapter"}'
for m in "Qwen/Qwen3-1.7B" "Qwen/Qwen3-1.7B:a1" "a1"; do
  curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' \
    -d "{\"model\":\"$m\",\"prompt\":\"The three most important ideas in distributed systems are\",\"max_tokens\":32,\"temperature\":0}" \
    | python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["text"][:80])'
done
```

Observed (all HTTP 200): base and bare `a1` give **identical** text; `Qwen/Qwen3-1.7B:a1` differs.
A scripted version: `scripts/repro/sglang_bare_adapter_name.py`. Result in
`results/20261125T103544Z_sglang_repro-bare-adapter-name/repro.json`: `bare_equals_base: true`, `routed_differs: true`.

## Expected

Either route a bare name that matches a registered adapter to that adapter (consistent with
`_validate_model` and with `/v1/models`, which lists adapters by bare name), or reject it with 400/404.
Never serve the base model silently.

## Related

- sgl-project/sglang#47661 (open): adds a bare-name fallback for `/v1/responses` only. Its description
  says Chat and Completions "already resolve the adapter with `_resolve_lora_path`", which holds only
  for the `base:adapter` form.
- sgl-project/sglang#11412: the difference between SGLang's and vLLM's LoRA selection.
