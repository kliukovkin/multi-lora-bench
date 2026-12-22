"""Adapter samplers over a catalog of adapter names (docs/DESIGN.md, "Adapter sampler").

Popularity is defined over ranks 0..N-1; a seeded permutation maps ranks to catalog
entries. Sampling is done once over a precomputed timeline, so the full plan is fixed
before the run.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .seeds import stream

MAX_CATALOG = 1 << 20      # was 2,048 until pilot P0 (catalogs of 8,192 and more; docs/P0.md)


def rank_probs(n: int, kind: str, alpha: float = 0.0) -> np.ndarray:
    if n < 1:
        raise ValueError("empty catalog")
    if kind == "uniform":
        return np.full(n, 1.0 / n)
    if kind == "zipf":
        if alpha < 0:
            raise ValueError("zipf alpha must be >= 0")
        w = np.arange(1, n + 1, dtype=np.float64) ** (-alpha)
        return w / w.sum()
    raise ValueError(f"unknown popularity kind {kind!r}")


@dataclass(frozen=True)
class SamplerSpec:
    kind: str = "zipf"            # uniform | zipf
    alpha: float = 1.0            # zipf only
    drift: bool = False
    hot_set: int = 0              # H: ranks 0..H-1 are "hot"
    replace_frac: float = 0.0     # X: fraction of hot ranks replaced per period
    period_s: float = 0.0         # T

    @classmethod
    def parse(cls, s: str) -> "SamplerSpec":
        """'uniform' | 'zipf:1.2' | 'drift:zipf:1.2:hot=16:frac=0.25:period=30'
        (drift base may be 'uniform' instead of 'zipf:<alpha>')."""
        parts = s.split(":")
        drift = parts[0] == "drift"
        if drift:
            parts = parts[1:]
        kind = parts[0]
        extra, rest = {}, parts[1:]
        if kind == "zipf":
            extra, rest = {"alpha": float(parts[1])}, parts[2:]
        kw = dict(p.split("=") for p in rest)
        return cls(kind=kind, **extra, drift=drift, hot_set=int(kw.get("hot", 0)),
                   replace_frac=float(kw.get("frac", 0.0)), period_s=float(kw.get("period", 0.0)))

    def label(self) -> str:
        base = "uniform" if self.kind == "uniform" else f"zipf{self.alpha:g}"
        if not self.drift:
            return base
        return f"drift-{base}-h{self.hot_set}-x{self.replace_frac:g}-t{self.period_s:g}"


class AdapterSampler:
    def __init__(self, catalog: list[str], spec: SamplerSpec, seed: int):
        n = len(catalog)
        if n > MAX_CATALOG:
            raise ValueError(f"catalog of {n} exceeds {MAX_CATALOG}")
        if len(set(catalog)) != n:
            raise ValueError("catalog has duplicate names")
        if spec.drift:
            if not (0 < spec.hot_set < n):
                raise ValueError("drift needs 0 < hot_set < catalog size")
            if not (0 < spec.replace_frac <= 1) or spec.period_s <= 0:
                raise ValueError("drift needs 0 < replace_frac <= 1 and period_s > 0")
        self.catalog = list(catalog)
        self.spec = spec
        self.seed = seed
        self.probs = rank_probs(n, spec.kind, spec.alpha)

    def initial_mapping(self) -> np.ndarray:
        """rank -> catalog index at t=0."""
        return stream(self.seed, "rank-permutation").permutation(len(self.catalog))

    def mappings(self, n_epochs: int) -> list[np.ndarray]:
        """rank -> catalog index for epochs 0..n_epochs-1. Without drift, one mapping."""
        m = self.initial_mapping()
        out = [m.copy()]
        if not self.spec.drift:
            return out
        rng = stream(self.seed, "drift")
        n, h = len(self.catalog), self.spec.hot_set
        k = max(1, round(self.spec.replace_frac * h))
        k = min(k, n - h)
        for _ in range(1, n_epochs):
            hot = rng.choice(h, size=k, replace=False)
            cold = h + rng.choice(n - h, size=k, replace=False)
            m[hot], m[cold] = m[cold].copy(), m[hot].copy()
            out.append(m.copy())
        return out

    def assign(self, times: np.ndarray) -> list[str]:
        """Adapter name for each scheduled time (times must be non-decreasing)."""
        times = np.asarray(times, dtype=np.float64)
        if len(times) and np.any(np.diff(times) < 0):
            raise ValueError("times must be sorted")
        ranks = stream(self.seed, "adapter-ranks").choice(len(self.catalog), size=len(times), p=self.probs)
        if self.spec.drift:
            epochs = np.floor(times / self.spec.period_s).astype(np.int64)
            maps = self.mappings(int(epochs.max()) + 1 if len(times) else 1)
            idx = np.array([maps[e][r] for e, r in zip(epochs, ranks)], dtype=np.int64)
        else:
            idx = self.initial_mapping()[ranks]
        return [self.catalog[i] for i in idx]

    def hot_set_at(self, t: float) -> list[str]:
        """Names at ranks 0..H-1 at time t (drift) — for analysis and tests."""
        if not self.spec.drift:
            raise ValueError("hot_set_at needs a drift sampler")
        e = int(t // self.spec.period_s)
        m = self.mappings(e + 1)[e]
        return [self.catalog[i] for i in m[: self.spec.hot_set]]
