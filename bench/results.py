"""Immutable result directories (docs/DESIGN.md, "Results are immutable")."""

from __future__ import annotations

import json
import re
import subprocess
import time
from pathlib import Path

from .repo_env import REPO

RESULTS = REPO / "results"


def new_run_dir(engine: str, tag: str) -> Path:
    tag = re.sub(r"[^A-Za-z0-9_.+-]", "-", tag)
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    d = RESULTS / f"{ts}_{engine}_{tag}"
    d.mkdir(parents=True, exist_ok=False)   # a collision is an error, never an overwrite
    return d


def write_json(path: Path, obj) -> None:
    with open(path, "x") as f:
        json.dump(obj, f, indent=2, default=str)
        f.write("\n")


def write_text(path: Path, text: str) -> None:
    with open(path, "x") as f:
        f.write(text)


def snapshot_env(run_dir: Path, engine_venv: str | None) -> None:
    write_text(run_dir / "nvidia-smi.txt", subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    git = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--", "bench", "scripts"],
                           capture_output=True, text=True).stdout
    write_json(run_dir / "git.json", {"commit": git, "dirty_files": dirty.splitlines()})
    if engine_venv:
        freeze = subprocess.run(["uv", "pip", "freeze", "--python", str(REPO / engine_venv / "bin" / "python")],
                                capture_output=True, text=True).stdout
        write_text(run_dir / "pip-freeze-engine.txt", freeze)
