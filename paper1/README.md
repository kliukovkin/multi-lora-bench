# Paper 1 ("Which vLLM?") — scripts and logs

Scripts that produced every number in the paper, in the order they were run.

- `scripts/b1/` — S-LoRA `vllm-packed` launcher on A100 across vLLM 0.2.4 / 0.2.5; first Punica `vllm_backbone` runs.
- `scripts/b1load/` — S-LoRA baseline under the artifact's own generator and client; streaming variant of the client.
- `scripts/b2/` — configuration-sensitivity matrix (Qwen3-8B, vLLM 0.34.0, A100 80 GB): staging, chain, matrix generator, summary.
- `scripts/extra/` — cells added after review on 2026-12-05: Punica at the sweep's batch size and maximum length (as published and skip-ahead), S-LoRA repeats (streaming / non-streaming, MPS off), extra matrix cells.
- `logs/` — raw logs, event files and per-request results copied from the machines (added separately).

Third-party artifacts are used at these commits: S-LoRA c1ddf488781ea7f551cd0bb07bfd097124c93411, Punica 591b59899f0a20760821785d06b331c8a2e5cb86, dLoRA-artifact 75f1c439446fe194b1df8a24982ef9067841fab5.

## Logs

- `logs/l40s-version-sweep/` — S-LoRA launcher on an L40S across vLLM 0.2.1.post1, 0.2.4, 0.2.5, 0.2.7 (launch logs).
- `logs/a100-pcie/b1/` — A100 80 GB (PCIe): launcher block counts on 0.2.4 and 0.2.5; Punica `vllm_backbone` runs (`punica_*` first runs, `punica2_*` at the sweep's batch size and maximum length, as published and skip-ahead; `punica2_runs.jsonl` has one record per run in the order of the `PUNICA2` lines in `punica2.log`).
- `logs/a100-pcie/b1load/` — S-LoRA baseline repeats of 2026-12-05 (`x_*` cells: streaming and non-streaming client, MPS on and off); `cells.jsonl` is one record per cell, `cells_*_requests.json` the per-request latencies.
- `logs/a100-sxm-b1load/` — S-LoRA baseline under load on an A100 80 GB (SXM), vLLM 0.2.4 and 0.2.5, first set of runs.
- `logs/b2-sensitivity/` — configuration-sensitivity matrix. `main_run/` is the 56-cell run (`summary.txt`, event files, `results_full.tgz` with per-request data); the top level holds the 17 extra cells of 2026-12-05 (`b2-extra.yaml`, `summary.txt`, `b2-extra.events.jsonl`, `results_full.tgz`).
