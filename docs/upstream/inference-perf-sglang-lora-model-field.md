# [Bug] `lora_traffic_split` against SGLang measures the base model: the bare adapter name is sent as `model`

**Versions:** inference-perf `main` @ 083ff6d (2026-11-25); SGLang 0.5.23 (and `main`).

## What happens

`inference_perf/client/modelserver/openai_client.py` (`process_request`, line 689 at 083ff6d):

```python
effective_model_name = lora_adapter if lora_adapter else self.client.model_name
```

and `apis/completion.py` puts it into the request body as `"model"`. `SGlangModelServerClient`
(`sglang_client.py`) inherits this and does not override it; no `lora_path` is sent. SGLang serves a
`model` without `:` with the **base model** and returns HTTP 200 (see the SGLang draft). So every
`lora_traffic_split` run against SGLang benchmarks the base model, silently, unless the user happens to
configure adapter names in SGLang's `<base>:<adapter>` form. (We did not check whether the startup
`/v1/models` name check would then still pass.)

## Suggested fix

In `SGlangModelServerClient`, send `model = f"{model_name}:{adapter}"` (or `lora_path = adapter`).
Add an end-to-end check that a LoRA request's output differs from the base model's.

## Reproduction

Run inference-perf with `load.lora_traffic_split: [{name: a1, split: 1.0}]` against an SGLang server
that has adapter `a1` registered, and compare the outputs with a base-model run (they're identical).
Or directly: the curl loop in the SGLang draft with `"model":"a1"`.
