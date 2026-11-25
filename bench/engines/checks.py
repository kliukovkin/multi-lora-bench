"""Run-time assertion that adapters are actually applied (Task 3, item 1).

Two independent signals per checked adapter:
  1. the `model` field of a completion response is what the engine should return for that adapter;
  2. a teacher-forced logprob probe on a fixed prose passage differs from the base model, and from the
     other checked adapters, by more than `min_effect` nats (mean |delta| per token).
A silent fallback to the base model (SGLang bare-name routing, SMOKE.md Problem 9) fails signal 2.
"""

from __future__ import annotations

import asyncio
import json
import urllib.request

import numpy as np

from ..correctness.engine_probe import run_jobs
from ..correctness.passages import PASSAGES


class AdapterNotApplied(RuntimeError):
    pass


def _completion_model(engine, adapter):
    body = {"model": engine.model_field(adapter), "prompt": [1, 2, 3, 4], "max_tokens": 1, "temperature": 0}
    r = urllib.request.Request(f"{engine.base_url}/v1/completions", json.dumps(body).encode(),
                               {"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=60) as f:
        return json.loads(f.read()).get("model")


def verify_adapters_applied(engine, catalog: list[str], tokenizer, min_effect: float = 0.02) -> dict:
    picks = sorted({catalog[0], catalog[len(catalog) // 2], catalog[-1]}, key=catalog.index)
    ids = tokenizer(PASSAGES[0], add_special_tokens=False)["input_ids"]
    res = asyncio.run(run_jobs(engine, [{"kind": "score", "ids": ids, "adapter": a} for a in [None] + picks],
                               concurrent=False))
    lp = {r["adapter"]: np.array([x for x in r["logprobs"][1:]], float) for r in res}
    report = {"checked": picks, "model_field": {}, "effect_vs_base": {}, "min_pairwise": None, "failures": []}
    for a in [None] + picks:
        got = _completion_model(engine, a)
        want = engine.response_model(a)
        report["model_field"][str(a)] = {"got": got, "want": want}
        if got != want:
            report["failures"].append(f"model field for {a!r}: got {got!r}, want {want!r}")
    for a in picks:
        e = float(np.abs(lp[a] - lp[None]).mean())
        report["effect_vs_base"][a] = e
        if e <= min_effect:
            report["failures"].append(f"adapter {a} changes logprobs by only {e:.4f} nats vs base (<= {min_effect})")
    pair = [float(np.abs(lp[a] - lp[b]).mean()) for i, a in enumerate(picks) for b in picks[i + 1:]]
    if pair:
        report["min_pairwise"] = min(pair)
        if min(pair) <= min_effect:
            report["failures"].append(f"two checked adapters are indistinguishable ({min(pair):.4f} nats)")
    report["ok"] = not report["failures"]
    if not report["ok"]:
        raise AdapterNotApplied("; ".join(report["failures"]))
    return report
