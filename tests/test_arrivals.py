"""Unit tests for the precomputed arrival timeline (bench/loadgen/arrivals.py)."""

import numpy as np
import pytest

from bench.loadgen.arrivals import gamma_timeline, make_timeline


# Same seed -> bit-identical timeline; different seed -> different timeline.
def test_deterministic_by_seed():
    a = make_timeline("gamma", 20, 60, seed=7, cv=2)
    b = make_timeline("gamma", 20, 60, seed=7, cv=2)
    c = make_timeline("gamma", 20, 60, seed=8, cv=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


# Every arrival lies in [0, duration) and the timeline is sorted.
@pytest.mark.parametrize("cv", [1, 2, 4])
def test_window_and_order(cv):
    t = gamma_timeline(30, 45, cv, seed=1)
    assert len(t) > 0
    assert t.min() >= 0 and t.max() < 45
    assert np.all(np.diff(t) >= 0)


# The long-run rate matches lambda within 5 sigma, where Var N(T) ~= lambda*T*cv^2 for a renewal process.
@pytest.mark.parametrize("cv", [1, 2, 4])
def test_mean_rate(cv):
    rate, dur = 50.0, 2000.0
    n = len(gamma_timeline(rate, dur, cv, seed=3))
    sigma = np.sqrt(rate * dur * cv**2)
    assert abs(n - rate * dur) < 5 * sigma


# The coefficient of variation of inter-arrival gaps matches the requested cv (Poisson: cv=1).
@pytest.mark.parametrize("cv", [1, 2, 4])
def test_gap_cv(cv):
    t = gamma_timeline(100, 3000, cv, seed=4)
    gaps = np.diff(t)
    assert abs(gaps.std() / gaps.mean() - cv) / cv < 0.05
    assert abs(gaps.mean() - 1 / 100) / (1 / 100) < 0.05


# Poisson counts in 1 s windows have a dispersion index (var/mean) close to 1; cv=4 is clearly overdispersed.
def test_poisson_dispersion_vs_bursty():
    def dispersion(cv):
        t = gamma_timeline(40, 5000, cv, seed=5)
        counts = np.bincount(t.astype(int), minlength=5000)
        return counts.var() / counts.mean()
    assert 0.9 < dispersion(1) < 1.1
    assert dispersion(4) > 4


# Changing the rate changes the timeline, but the seed stream is the same, so the same seed stays reproducible.
def test_rate_changes_timeline_reproducibly():
    assert not np.array_equal(gamma_timeline(10, 30, 1, 0), gamma_timeline(20, 30, 1, 0))
    assert np.array_equal(gamma_timeline(20, 30, 1, 0), gamma_timeline(20, 30, 1, 0))


# Invalid parameters are rejected instead of silently producing an empty timeline.
@pytest.mark.parametrize("args", [(0, 10, 1), (5, 0, 1), (5, 10, 0), (-1, 10, 1)])
def test_invalid(args):
    with pytest.raises(ValueError):
        gamma_timeline(*args)


# make_timeline: gamma requires cv; unknown kinds are an error.
def test_make_timeline_errors():
    with pytest.raises(ValueError):
        make_timeline("gamma", 5, 10)
    with pytest.raises(ValueError):
        make_timeline("uniform", 5, 10)
