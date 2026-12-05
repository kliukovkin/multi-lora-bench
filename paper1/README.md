# Paper 1 ("Which vLLM?") — scripts and logs

Scripts that produced every number in the paper, in the order they were run.

- `scripts/b1/` — S-LoRA `vllm-packed` launcher on A100 across vLLM 0.2.4 / 0.2.5; first Punica `vllm_backbone` runs.
- `scripts/b1load/` — S-LoRA baseline under the artifact's own generator and client; streaming variant of the client.
- `scripts/b2/` — configuration-sensitivity matrix (Qwen3-8B, vLLM 0.34.0, A100 80 GB): staging, chain, matrix generator, summary.
- `scripts/extra/` — cells added after review on 2026-12-05: Punica at the sweep's batch size and maximum length (as published and skip-ahead), S-LoRA repeats (streaming / non-streaming, MPS off), extra matrix cells.
- `logs/` — raw logs, event files and per-request results copied from the machines (added separately).

Third-party artifacts are used at these commits: S-LoRA c1ddf488781ea7f551cd0bb07bfd097124c93411, Punica 591b59899f0a20760821785d06b331c8a2e5cb86, dLoRA-artifact 75f1c439446fe194b1df8a24982ef9067841fab5.
