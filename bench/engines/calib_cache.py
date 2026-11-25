"""Calibration cache (Task 4, item 2): remember the knob adjustment that hit the memory budget, keyed by
engine + version, GPU, model and workload, so paid GPU hours are not spent on calibration relaunches.
Append-only JSONL at calib/cache.jsonl (newest matching entry wins; nothing is rewritten)."""

from __future__ import annotations

import json
import subprocess
import time
from functools import lru_cache
from pathlib import Path

from .base import REPO

CACHE = REPO / "calib" / "cache.jsonl"


@lru_cache(maxsize=None)
def engine_version(python: str, dist: str) -> str:
    out = subprocess.run([python, "-c", f"import importlib.metadata as m; print(m.version('{dist}'))"],
                         capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


@lru_cache(maxsize=None)
def gpu_name() -> str:
    out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True)
    return out.stdout.strip().splitlines()[0] if out.stdout.strip() else "unknown"


def key(engine, workload: dict | None) -> str:
    c = engine.cfg
    dist = {"vllm": "vllm", "sglang": "sglang"}[engine.name]
    parts = [engine.name, engine_version(str(engine.python), dist), gpu_name(), c.model, c.dtype, c.memory_arm,
             f"kv{c.kv_tokens}", f"budget{c.gpu_budget_gib}", f"slots{c.max_loras}", f"rank{c.max_lora_rank}",
             f"bs{c.max_batch_size}", f"len{c.max_model_len}", f"chunk{c.max_batched_tokens}",
             f"det{int(c.deterministic)}", json.dumps(workload or {}, sort_keys=True),
             json.dumps(c.extra_env, sort_keys=True), json.dumps(c.extra_args)]
    return "|".join(str(p) for p in parts)


def lookup(k: str) -> dict | None:
    if not CACHE.exists():
        return None
    hit = None
    for line in CACHE.read_text().splitlines():
        e = json.loads(line)
        if e["key"] == k:
            hit = e
    return hit


def store(k: str, entry: dict) -> None:
    CACHE.parent.mkdir(exist_ok=True)
    with open(CACHE, "a") as f:
        f.write(json.dumps({"key": k, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **entry}) + "\n")
