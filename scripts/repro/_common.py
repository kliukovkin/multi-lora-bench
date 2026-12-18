"""Shared helpers for the minimal engine-behaviour reproductions in scripts/repro/.
Each repro writes an immutable results/<ts>_<engine>_repro-<name>/ directory."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import contextmanager
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from bench import guard as G  # noqa: E402
from bench.correctness.engine_probe import run_jobs  # noqa: E402
from bench.engines.base import EngineConfig, make_engine  # noqa: E402
from bench.repo_env import require_repo_env  # noqa: E402
from bench.results import new_run_dir, snapshot_env, write_json  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
ADAPTER_DIR = REPO / "adapters" / "qwen3-1.7b-r16-all-8"
TEXT = ("The three most important ideas in distributed systems are replication, consensus and partitioning. "
        "Replication keeps copies of data on several machines so that the failure of one machine does not lose "
        "information. Consensus lets those machines agree on the order of updates even when messages are delayed.")


def token_ids(text: str = TEXT) -> list[int]:
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL)(text, add_special_tokens=False)["input_ids"]


@contextmanager
def engine(name: str, tag: str, n_adapters: int = 4, **cfg_kw):
    require_repo_env()
    run_dir = new_run_dir(name, f"repro-{tag}")
    print(f"run dir: {run_dir}", flush=True)
    snapshot_env(run_dir, cfg_kw.get("engine_venv") or {"vllm": ".venv-vllm", "sglang": ".venv-sglang"}[name])
    cfg = EngineConfig(model=MODEL, max_loras=max(1, n_adapters), max_cpu_loras=max(1, n_adapters), **cfg_kw)
    e = make_engine(name, cfg, run_dir)
    th = G.GuardThresholds()
    cal = G.calibrate(th)
    write_json(run_dir / "guard_calibration.json", cal)
    if cal["tripped"]:
        raise G.GuardTripped("pre-launch: " + "; ".join(cal["reasons"]))
    try:
        e.launch_calibrated()
        names = json.loads((ADAPTER_DIR / "manifest.json").read_text())["adapters"][:n_adapters]
        e.register_adapters({n: ADAPTER_DIR / n for n in names})
        yield e, run_dir, names
    finally:
        e.shutdown()
        write_json(run_dir / "engine.json", e.info)
        post = G.postrun_check(cal["baseline_mib"], cal["swing_mib"], th)
        write_json(run_dir / "guard_postrun.json", post)
        if post["tripped"]:
            raise G.GuardTripped("post-run: " + "; ".join(post["reasons"]))


def run(e, jobs, concurrent=False):
    return asyncio.run(run_jobs(e, jobs, concurrent=concurrent))


def distinct(vectors) -> int:
    return len({json.dumps(v) for v in vectors})


def max_diff(a, b) -> float:
    return max((abs(x - y) for x, y in zip(a, b) if x is not None and y is not None), default=0.0)
