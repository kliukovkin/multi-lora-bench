"""Statistics for the dense goodput design (docs/DESIGN.md, "Goodput", Task 3)."""

from __future__ import annotations

import numpy as np


def isotonic_decreasing(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least-squares fit of y on x constrained to be non-increasing in x (pool adjacent
    violators). Points with equal x are pooled first. Returns (unique sorted x, fitted y)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    order = np.argsort(x, kind="stable")
    xs, ys, ws = x[order], y[order], w[order]
    ux, inv = np.unique(xs, return_inverse=True)
    wsum = np.bincount(inv, ws)
    ymean = np.bincount(inv, ws * ys) / wsum
    # PAV for non-increasing: run increasing PAV on -y
    blocks = [[-ymean[i], wsum[i], 1] for i in range(len(ux))]
    stack: list[list[float]] = []
    for b in blocks:
        stack.append(b)
        while len(stack) > 1 and stack[-2][0] > stack[-1][0]:
            v2, w2, n2 = stack.pop()
            v1, w1, n1 = stack.pop()
            stack.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    fit = np.concatenate([[-v] * int(n) for v, _, n in stack])
    return ux, fit


def crossing(xs: np.ndarray, fit: np.ndarray, target: float) -> tuple[float | None, str]:
    """Highest x where the non-increasing fitted curve is >= target, by linear interpolation between
    grid points. Returns (x, status): 'ok', 'above_grid' (>= target at the largest x; value = max x) or
    'below_grid' (< target everywhere; value None)."""
    if fit[0] < target:
        return None, "below_grid"
    if fit[-1] >= target:
        return float(xs[-1]), "above_grid"
    i = int(np.max(np.nonzero(fit >= target)[0]))
    x0, x1, y0, y1 = xs[i], xs[i + 1], fit[i], fit[i + 1]
    if y0 == y1:
        return float(x0), "ok"
    return float(x0 + (y0 - target) * (x1 - x0) / (y0 - y1)), "ok"


def block_bootstrap_crossing(probes: list[dict], target: float, block_s: float = 10.0, n_boot: int = 1000,
                             seed: int = 0, return_samples: bool = False) -> dict:
    """probes: [{"rate": r, "t": [scheduled times], "ok": [bool met SLO]}]. Within each probe, requests
    are grouped into contiguous blocks of block_s seconds and blocks are resampled with replacement
    (keeps short-range correlation, e.g. queue bursts). Refit + crossing per replicate."""
    rng = np.random.default_rng(seed)
    prepared = []
    for p in probes:
        t = np.asarray(p["t"], float)
        ok = np.asarray(p["ok"], bool)
        if len(t) == 0:
            continue
        b = ((t - t.min()) // block_s).astype(int)
        blocks = [ok[b == k] for k in np.unique(b)]
        prepared.append((p["rate"], blocks))
    if not prepared:
        return {"n_boot": 0, "block_s": block_s, "statuses": {}, "ci95": None, "median": None,
                **({"samples": []} if return_samples else {})}
    vals, statuses = [], {"ok": 0, "above_grid": 0, "below_grid": 0}
    for _ in range(n_boot):
        rates, att, wts = [], [], []
        for rate, blocks in prepared:
            pick = rng.integers(0, len(blocks), size=len(blocks))
            sample = np.concatenate([blocks[i] for i in pick])
            rates.append(rate)
            att.append(sample.mean())
            wts.append(len(sample))
        xs, fit = isotonic_decreasing(np.array(rates), np.array(att), np.array(wts))
        x, st = crossing(xs, fit, target)
        statuses[st] += 1
        if x is not None:
            vals.append(x)
    vals = np.array(vals)
    return {"n_boot": n_boot, "block_s": block_s, "statuses": statuses,
            "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) else None,
            "median": float(np.median(vals)) if len(vals) else None,
            **({"samples": vals.tolist()} if return_samples else {})}
