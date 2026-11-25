"""Unit tests for isotonic fit, crossing and block bootstrap (bench/stats.py)."""

import numpy as np

from bench.stats import block_bootstrap_crossing, crossing, isotonic_decreasing


# Already non-increasing data is returned unchanged; one violation (0.90 then 0.95) is pooled to 0.925.
def test_isotonic():
    xs, f = isotonic_decreasing([1, 2, 3], [1.0, 0.9, 0.5])
    assert np.allclose(f, [1.0, 0.9, 0.5])
    xs, f = isotonic_decreasing([1, 2, 3], [1.0, 0.90, 0.95])
    assert np.allclose(f, [1.0, 0.925, 0.925])


# Repeats at the same rate are pooled by weight: rate 2 has 0.9 (w=1) and 1.0 (w=3) -> 0.975.
def test_isotonic_repeats_weighted():
    xs, f = isotonic_decreasing([1, 2, 2], [1.0, 0.9, 1.0], [1, 1, 3])
    assert np.allclose(xs, [1, 2]) and np.allclose(f, [1.0, 0.975])


# Crossing at 0.95 between (10, 0.99) and (11, 0.91) interpolates to 10.5; above/below grid are reported.
def test_crossing():
    assert abs(crossing(np.array([10.0, 11.0]), np.array([0.99, 0.91]), 0.95)[0] - 10.5) < 1e-9
    assert crossing(np.array([1.0, 2.0]), np.array([0.99, 0.97]), 0.95) == (2.0, "above_grid")
    assert crossing(np.array([1.0, 2.0]), np.array([0.9, 0.8]), 0.95) == (None, "below_grid")


# Synthetic probes with true attainment 0.99 / 0.97 / 0.93 / 0.89 at rates 10..13: the bootstrap CI
# contains the true crossing (11.5) and is narrower with more requests.
def test_block_bootstrap():
    rng = np.random.default_rng(1)

    def probes(n):
        out = []
        for rate, p in [(10, 0.99), (11, 0.97), (12, 0.93), (13, 0.89)]:
            t = np.sort(rng.uniform(0, 240, n))
            out.append({"rate": rate, "t": t, "ok": rng.random(n) < p})
        return out
    small = block_bootstrap_crossing(probes(500), 0.95, n_boot=300, seed=2)
    big = block_bootstrap_crossing(probes(5000), 0.95, n_boot=300, seed=2)
    assert small["ci95"][0] <= 11.5 <= small["ci95"][1]
    assert (big["ci95"][1] - big["ci95"][0]) < (small["ci95"][1] - small["ci95"][0])
