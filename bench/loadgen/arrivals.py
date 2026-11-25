"""Precomputed open-loop arrival timelines (docs/DESIGN.md, "Arrival timeline")."""

from __future__ import annotations

import numpy as np

from .seeds import stream


def gamma_timeline(rate: float, duration_s: float, cv: float = 1.0, seed: int = 0) -> np.ndarray:
    """Arrival offsets in seconds in [0, duration_s) for a renewal process with
    Gamma(k=1/cv^2, theta=1/(rate*k)) inter-arrival times: mean 1/rate, coefficient of
    variation `cv`. cv=1 is a Poisson process. No rescaling to an exact count."""
    if rate <= 0 or duration_s <= 0 or cv <= 0:
        raise ValueError("rate, duration_s and cv must be positive")
    rng = stream(seed, "arrivals")
    k = 1.0 / cv**2
    theta = 1.0 / (rate * k)
    out: list[np.ndarray] = []
    t = 0.0
    chunk = max(16, int(rate * duration_s * 1.5) + 16)
    while t < duration_s:
        gaps = rng.gamma(k, theta, size=chunk)
        times = t + np.cumsum(gaps)
        out.append(times)
        t = float(times[-1])
    times = np.concatenate(out)
    return times[times < duration_s]


def make_timeline(kind: str, rate: float, duration_s: float, seed: int = 0, cv: float | None = None) -> np.ndarray:
    if kind == "poisson":
        return gamma_timeline(rate, duration_s, 1.0, seed)
    if kind == "gamma":
        if cv is None:
            raise ValueError("gamma arrivals need cv")
        return gamma_timeline(rate, duration_s, cv, seed)
    raise ValueError(f"unknown arrival kind {kind!r}")
