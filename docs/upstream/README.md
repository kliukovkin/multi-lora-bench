# Upstream issue drafts: NOT FILED

Drafts only. **Filing, posting or contacting anyone is the owner's decision** (accounts, CLA, publishing).
Each draft records the versions tested, a minimal reproduction, and the upstream state checked on
2026-11-25. Re-check before filing; things move.

| draft | project | upstream state on 2026-11-25 |
|---|---|---|
| [sglang-bare-adapter-name.md](sglang-bare-adapter-name.md) | sgl-project/sglang | unchanged on `main`; open PR #47661 fixes `/v1/responses` only |
| [vllm-lora-requests-info-cardinality.md](vllm-lora-requests-info-cardinality.md) | vllm-project/vllm | label design criticized in #13303 and #45325; no measurement or fix found; #63261 (open) changes label contents, not cardinality. Re-checked 2026-12-18 on 0.35.0: still grows (633 series in 10.5 min) |
| [inference-perf-sglang-lora-model-field.md](inference-perf-sglang-lora-model-field.md) | kubernetes-sigs/inference-perf | `main` @ 083ff6d still sends the bare adapter name |
