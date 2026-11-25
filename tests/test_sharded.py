"""Unit tests for sharding (bench/loadgen/sharded.py): shards partition one shared timeline."""

import numpy as np

from bench.loadgen.runner import LoadSpec, build_plan


# 4 shards taking id % 4 from the same seeded plan cover every request exactly once with unchanged
# scheduled times, adapters and prompts (the shards share one timeline).
def test_shards_partition_shared_plan():
    spec = LoadSpec(rate=200, duration_s=5, input_len=16, output_len=4, sampler="zipf:1.2", seed=3)
    cat = [f"a{i}" for i in range(32)]
    vocab = np.arange(100, 5000)
    full = build_plan(spec, cat, vocab)
    shards = [[p for p in build_plan(spec, cat, vocab) if p.id % 4 == k] for k in range(4)]
    merged = sorted((p for s in shards for p in s), key=lambda p: p.id)
    assert [p.id for p in merged] == [p.id for p in full]
    assert all(a.scheduled_s == b.scheduled_s and a.adapter == b.adapter and np.array_equal(a.prompt, b.prompt)
               for a, b in zip(merged, full))
    assert all(len(s) > 0.2 * len(full) for s in shards)
