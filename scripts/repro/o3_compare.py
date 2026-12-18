#!/usr/bin/env python3
"""O3 test (STAGE0.md): does vLLM's lm_head LoRA wrapping (LogitsProcessorWithLoRA, #68107/#62049) explain the
batch-dependent base-model prompt logprobs of the correctness check (E2: up to 0.080 nats on vLLM 0.34.0)?

Runs of `bench.correctness.check --engine vllm` (stage-0 settings), three configurations:
  default      : no extra flags (vLLM wraps lm_head even though no adapter has lm_head weights)
  no-lmhead    : --lora-target-modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj
  batchinv     : default + VLLM_BATCH_INVARIANT=1 (the floor)
Statistic, the same one STAGE0 E2 quotes: rows `prefill_mixed_batch_base`, value = mean over tokens of
|logprob in the mixed batch - logprob isolated| for one base request; reported max and mean over the rows.
Also the largest single-token |delta| (from engine_logprobs.json), for information only.

Rule, fixed on 2026-12-18 before any of these runs (task 0390):
  "lm_head wrapping explains O3"          if max(no-lmhead) <= 0.01 and max(default) >= 0.05
  "batch non-invariance, not #68107"      if max(no-lmhead) >= 0.05 and max(default) >= 0.05
  "inconclusive"                          otherwise
The verdict uses the first run of each configuration; repeats are reported next to it, not used by the rule.

    python scripts/repro/o3_compare.py default=results/<dir> no-lmhead=results/<dir> batchinv=results/<dir> [...]
"""
import json
import sys
from pathlib import Path


def stats(d: Path) -> dict:
    rows = [r for r in json.loads((d / "comparisons.json").read_text()) if r["test"] == "prefill_mixed_batch_base"]
    vals = [r["value"] for r in rows]
    eng = json.loads((d / "engine_logprobs.json").read_text())
    iso = {j["p"]: j["logprobs"] for j in eng["iso1"] if j["adapter"] is None}
    tok = 0.0
    for j in eng["mixed"]:
        if j["adapter"] is None:
            tok = max([tok] + [abs(a - b) for a, b in zip(j["logprobs"], iso[j["p"]]) if a is not None and b is not None])
    cfg = json.loads((d / "check_config.json").read_text())
    return {"run": d.name, "n_rows": len(vals), "max": max(vals), "mean": sum(vals) / len(vals),
            "max_token_abs": tok, "extra_args": cfg.get("extra_args", []), "extra_env": cfg.get("extra_env", {}),
            "engine_error": "error" in eng}


def verdict(default_max: float, nolm_max: float) -> str:
    if nolm_max <= 0.01 and default_max >= 0.05:
        return "lm_head wrapping explains O3"
    if nolm_max >= 0.05 and default_max >= 0.05:
        return "batch non-invariance, not #68107"
    return "inconclusive"


if __name__ == "__main__":
    runs: dict[str, list] = {}
    for arg in sys.argv[1:]:
        k, v = arg.split("=", 1)
        runs.setdefault(k, []).append(stats(Path(v)))
    out = {"runs": runs}
    if runs.get("default") and runs.get("no-lmhead"):
        out["verdict"] = verdict(runs["default"][0]["max"], runs["no-lmhead"][0]["max"])
        out["verdict_inputs"] = {"default_max": runs["default"][0]["max"], "no_lmhead_max": runs["no-lmhead"][0]["max"]}
    print(json.dumps(out, indent=1))
