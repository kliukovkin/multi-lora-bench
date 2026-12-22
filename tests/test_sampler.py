"""Unit tests for the adapter sampler (bench/loadgen/sampler.py)."""

import numpy as np
import pytest

from bench.loadgen.sampler import AdapterSampler, SamplerSpec, rank_probs


def catalog(n):
    return [f"a{i:04d}" for i in range(n)]


def freq_by_rank(s: AdapterSampler, names):
    m = s.initial_mapping()
    pos = {s.catalog[m[r]]: r for r in range(len(s.catalog))}
    return np.bincount([pos[x] for x in names], minlength=len(s.catalog)) / len(names)


# Zipf rank probabilities are exactly (i+1)^-alpha normalized; alpha=0 equals uniform.
def test_rank_probs():
    p = rank_probs(4, "zipf", 1.0)
    expect = np.array([1, 1 / 2, 1 / 3, 1 / 4])
    assert np.allclose(p, expect / expect.sum())
    assert np.allclose(rank_probs(10, "zipf", 0.0), rank_probs(10, "uniform"))
    assert np.isclose(rank_probs(2048, "zipf", 1.2).sum(), 1.0)


# Uniform over 64 adapters: every adapter's frequency within 5 sigma of 1/64 over 200k draws.
def test_uniform_frequencies():
    n, m = 64, 200_000
    s = AdapterSampler(catalog(n), SamplerSpec(kind="uniform"), seed=1)
    names = s.assign(np.linspace(0, 100, m))
    f = np.bincount([int(x[1:]) for x in names], minlength=n) / m
    sigma = np.sqrt((1 / n) * (1 - 1 / n) / m)
    assert np.all(np.abs(f - 1 / n) < 5 * sigma)


# Zipf(1.2) over 2048 adapters: per-rank empirical frequencies match the target for the top ranks.
@pytest.mark.parametrize("alpha", [0.8, 1.2])
def test_zipf_frequencies_2048(alpha):
    n, m = 2048, 300_000
    s = AdapterSampler(catalog(n), SamplerSpec(kind="zipf", alpha=alpha), seed=2)
    f = freq_by_rank(s, s.assign(np.linspace(0, 100, m)))
    p = s.probs
    for r in range(10):
        sigma = np.sqrt(p[r] * (1 - p[r]) / m)
        assert abs(f[r] - p[r]) < 5 * sigma


# The rank -> adapter mapping is a seeded permutation: rank 0 is not always the first catalog entry.
def test_rank_permutation_seeded():
    a = AdapterSampler(catalog(100), SamplerSpec(kind="zipf", alpha=1.0), seed=1).initial_mapping()
    b = AdapterSampler(catalog(100), SamplerSpec(kind="zipf", alpha=1.0), seed=2).initial_mapping()
    assert sorted(a) == list(range(100))
    assert not np.array_equal(a, b)


# Same seed and times -> identical assignment; different seed -> different assignment.
def test_deterministic_by_seed():
    t = np.linspace(0, 60, 5000)
    spec = SamplerSpec.parse("drift:zipf:1.2:hot=16:frac=0.25:period=10")
    a = AdapterSampler(catalog(256), spec, seed=9).assign(t)
    b = AdapterSampler(catalog(256), spec, seed=9).assign(t)
    c = AdapterSampler(catalog(256), spec, seed=10).assign(t)
    assert a == b and a != c


# Catalog limits: 8,192 (pilot P0) is accepted, more than MAX_CATALOG and duplicate names are rejected.
def test_catalog_limits():
    from bench.loadgen import sampler
    AdapterSampler(catalog(8192), SamplerSpec(kind="uniform"), seed=0)
    assert sampler.MAX_CATALOG >= 8192
    with pytest.raises(ValueError):
        AdapterSampler([f"a{i}" for i in range(sampler.MAX_CATALOG + 1)], SamplerSpec(kind="uniform"), seed=0)
    with pytest.raises(ValueError):
        AdapterSampler(["x", "x"], SamplerSpec(kind="uniform"), seed=0)


# Drift: each period exactly round(X*H) hot names leave the hot set and the same number of cold names enter.
def test_drift_replaces_exact_fraction():
    spec = SamplerSpec(kind="zipf", alpha=1.0, drift=True, hot_set=20, replace_frac=0.25, period_s=10)
    s = AdapterSampler(catalog(500), spec, seed=3)
    maps = s.mappings(30)
    for prev, cur in zip(maps, maps[1:]):
        assert sorted(cur) == list(range(500))                      # still a permutation
        hot_prev, hot_cur = set(prev[:20]), set(cur[:20])
        assert len(hot_cur - hot_prev) == 5                         # round(0.25 * 20)
        assert len(set(prev[20:]) & hot_cur) == 5                   # replacements came from the cold set


# Drift: hot set at time t depends only on seed and t, not on the request rate (epochs advance without requests).
def test_drift_independent_of_rate():
    spec = SamplerSpec(kind="uniform", drift=True, hot_set=8, replace_frac=0.5, period_s=5)
    s = AdapterSampler(catalog(100), spec, seed=4)
    sparse = s.assign(np.array([1.0, 47.0]))   # nothing in epochs 1..8
    dense = s.assign(np.linspace(0, 49.9, 10_000))
    assert s.hot_set_at(47.0) == AdapterSampler(catalog(100), spec, seed=4).hot_set_at(47.0)
    assert len(sparse) == 2 and len(dense) == 10_000


# Drift keeps the popularity curve: in every epoch, the share of requests going to the current hot set ~= sum p[:H].
def test_drift_preserves_hot_share():
    spec = SamplerSpec(kind="zipf", alpha=1.2, drift=True, hot_set=10, replace_frac=0.3, period_s=10)
    n, m = 300, 200_000
    s = AdapterSampler(catalog(n), spec, seed=5)
    t = np.sort(np.random.default_rng(0).uniform(0, 100, m))
    names = np.array(s.assign(t))
    target = s.probs[:10].sum()
    for e in range(10):
        sel = (t >= 10 * e) & (t < 10 * (e + 1))
        share = np.isin(names[sel], s.hot_set_at(10 * e + 1)).mean()
        sigma = np.sqrt(target * (1 - target) / sel.sum())
        assert abs(share - target) < 5 * sigma


# Drift actually moves traffic: an adapter hot only in epoch 0 gets far less traffic after it is replaced.
def test_drift_moves_traffic():
    spec = SamplerSpec(kind="zipf", alpha=1.2, drift=True, hot_set=4, replace_frac=1.0, period_s=10)
    s = AdapterSampler(catalog(1000), spec, seed=6)
    hot0 = set(s.hot_set_at(0))
    hot1 = set(s.hot_set_at(10))
    assert not hot0 & hot1
    t = np.linspace(0, 19.99, 100_000)
    names = np.array(s.assign(t))
    in_hot0 = np.isin(names, list(hot0))
    assert in_hot0[t < 10].mean() > 10 * in_hot0[t >= 10].mean()


# Invalid drift parameters and unsorted times are rejected.
@pytest.mark.parametrize("spec", [
    SamplerSpec(kind="uniform", drift=True, hot_set=0, replace_frac=0.5, period_s=1),
    SamplerSpec(kind="uniform", drift=True, hot_set=10, replace_frac=0.0, period_s=1),
    SamplerSpec(kind="uniform", drift=True, hot_set=10, replace_frac=0.5, period_s=0),
    SamplerSpec(kind="uniform", drift=True, hot_set=100, replace_frac=0.5, period_s=1),
])
def test_invalid_drift(spec):
    with pytest.raises(ValueError):
        AdapterSampler(catalog(100), spec, seed=0)


def test_unsorted_times():
    with pytest.raises(ValueError):
        AdapterSampler(catalog(10), SamplerSpec(kind="uniform"), seed=0).assign(np.array([2.0, 1.0]))


# Spec strings parse to the expected fields and labels.
def test_parse():
    assert SamplerSpec.parse("uniform") == SamplerSpec(kind="uniform")
    assert SamplerSpec.parse("zipf:0.8") == SamplerSpec(kind="zipf", alpha=0.8)
    d = SamplerSpec.parse("drift:zipf:1.2:hot=16:frac=0.25:period=30")
    assert (d.drift, d.alpha, d.hot_set, d.replace_frac, d.period_s) == (True, 1.2, 16, 0.25, 30.0)
    assert d.label() == "drift-zipf1.2-h16-x0.25-t30"
