"""Guard: every entry point requires `source env.sh` so caches stay inside the repo."""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REQUIRED = ("HF_HOME", "UV_CACHE_DIR", "SGLANG_CACHE_DIR", "SGLANG_JIT_CACHE_DIR", "TRITON_CACHE_DIR")


def require_repo_env() -> None:
    bad = [k for k in REQUIRED if not os.environ.get(k, "").startswith(str(REPO))]
    if bad:
        raise SystemExit(f"run `source env.sh` first: {', '.join(bad)} not set to a path inside {REPO}")
