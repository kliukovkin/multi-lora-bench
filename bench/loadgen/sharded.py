"""Sharded multi-process load generator (Task 4, item 3).

One shared timeline: every shard rebuilds the same full plan from (spec, seed, catalog) and keeps
requests id % n_shards == shard (a thinned copy of the same arrival process; nothing large is pickled).
One shared t0: an absolute perf_counter() value (CLOCK_MONOTONIC, system-wide on Linux). Each shard
runs the ordinary asyncio runner on its slice. The send-lag gate applies per shard (p99 <= 5 ms in every
shard) and globally; records are merged by id.
"""

from __future__ import annotations

import multiprocessing as mp
import time
from dataclasses import asdict

import numpy as np

from .runner import SEND_LAG_P99_LIMIT_S, LoadSpec, Record, build_plan, run_plan, summarize, SLO


def _shard_main(shard: int, n: int, spec_d: dict, catalog: list[str], vocab: np.ndarray, base_url: str,
                model_map: dict, extra: dict | None, t0_abs: float, conn, canary: dict | None = None) -> None:
    import asyncio
    spec = LoadSpec(**spec_d)
    plan = [p for p in build_plan(spec, catalog, vocab, canary) if p.id % n == shard]
    recs, meta = asyncio.run(run_plan(plan, spec, base_url, model_map, extra, t0_abs=t0_abs))
    conn.send(([asdict(r) for r in recs], meta))
    conn.close()


def run_sharded(spec: LoadSpec, catalog: list[str], vocab: np.ndarray, base_url: str, model_field, n_shards: int,
                extra: dict | None = None, lead_s: float = 3.0, canary: dict | None = None) -> tuple[list[Record], dict]:
    names = [None] + list(dict.fromkeys(catalog))
    model_map = {a: model_field(a) for a in names}
    ctx = mp.get_context("spawn")
    t0_abs = time.perf_counter() + lead_s + 0.5 * n_shards    # time for spawn + plan rebuild
    procs, pipes = [], []
    for i in range(n_shards):
        r, w = ctx.Pipe(duplex=False)
        pr = ctx.Process(target=_shard_main, args=(i, n_shards, asdict(spec), catalog, vocab, base_url, model_map,
                                                   extra, t0_abs, w, canary), daemon=True)
        pr.start()
        procs.append(pr)
        pipes.append(r)
    recs, metas = [], []
    deadline = t0_abs + spec.duration_s + spec.drain_timeout_s + 120
    for i, r in enumerate(pipes):
        if not r.poll(max(1.0, deadline - time.perf_counter())):
            for pr in procs:
                pr.kill()
            raise RuntimeError(f"shard {i} sent no result (exit code {procs[i].exitcode})")
        rr, m = r.recv()
        recs += [Record(**x) for x in rr]
        metas.append(m)
    for pr in procs:
        pr.join(timeout=30)
    recs.sort(key=lambda r: r.id)
    meta = {"t_start_wall": min(m["t_start_wall"] for m in metas), "dispatch_end_s": max(m["dispatch_end_s"] for m in metas),
            "run_end_s": max(m["run_end_s"] for m in metas), "drain_pending": sum(m["drain_pending"] for m in metas),
            "n_shards": n_shards}
    return recs, meta


def summarize_sharded(recs: list[Record], spec: LoadSpec, slo: SLO, meta: dict, **kw) -> dict:
    """Global summary plus the per-shard send-lag gate: invalid if ANY shard's p99 send lag > 5 ms."""
    s = summarize(recs, spec, slo, meta, **kw)
    n = meta["n_shards"]
    per = []
    for i in range(n):
        lags = [r.send_lag_s for r in recs if r.id % n == i and r.send_lag_s is not None]
        p99 = float(np.percentile(lags, 99)) if lags else None
        per.append({"shard": i, "n": len(lags), "send_lag_p99_s": p99, "send_lag_max_s": max(lags) if lags else None})
        if p99 is not None and p99 > SEND_LAG_P99_LIMIT_S:
            s["valid"] = False
            s["invalid_reasons"].append(f"shard {i}: p99 send lag {p99 * 1000:.2f} ms > {SEND_LAG_P99_LIMIT_S * 1000:.0f} ms")
    s["shards"] = per
    return s
