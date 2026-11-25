"""Named, independent RNG streams derived from one master seed (docs/DESIGN.md, "Seeds")."""

from __future__ import annotations

import hashlib

import numpy as np


def stream(master_seed: int, name: str) -> np.random.Generator:
    """A PCG64 generator for stream `name`. Streams are independent of each other and
    stable across code changes elsewhere: the key depends only on (master_seed, name)."""
    key = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed, key])))
