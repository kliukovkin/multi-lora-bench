"""Closed-loop throughput at fixed concurrency (Task 5 pilot): C clients, each sending its next request as
soon as the previous one finishes, for `duration_s`. Adapters follow the cell's sampler (the same
AdapterSampler as the open-loop plan, in plan order). Requests that *start* in the first `warm_s` are run
but not counted; the window is [warm_s, duration_s], counting requests that finished inside it plus
the output tokens they streamed.

The scheduled time of a closed-loop request is its send time (there is no arrival process), so TTFT here
is TTFT from send."""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass

import aiohttp
import numpy as np

from .runner import LoadSpec, Record, _body, _one, _pct, build_plan


@dataclass
class ClosedSpec:
    concurrency: int
    duration_s: float
    input_len: int
    output_len: int
    sampler: str = "zipf:1.2"
    seed: int = 0
    warm_s: float = 10.0
    request_timeout_s: float = 600.0


async def run_closed(cs: ClosedSpec, catalog: list[str], vocab, base_url: str, model_field, extra_fields=None):
    # enough planned requests for an upper bound of 50 req/s per client
    n_max = int(cs.concurrency * cs.duration_s * 50) + cs.concurrency
    plan = build_plan(LoadSpec(rate=n_max / cs.duration_s, duration_s=cs.duration_s, input_len=cs.input_len,
                               output_len=cs.output_len, sampler=cs.sampler, seed=cs.seed), catalog, vocab)
    url = f"{base_url}/v1/completions"
    recs: list[Record] = []
    it = iter(plan)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=cs.request_timeout_s),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        t0 = time.perf_counter()
        stop_at = t0 + cs.duration_s

        async def client():
            while time.perf_counter() < stop_at:
                p = next(it, None)
                if p is None:
                    return
                rec = Record(p.id, p.adapter, time.perf_counter() - t0)
                recs.append(rec)
                await _one(session, url, _body(p, model_field(p.adapter), cs.output_len, extra_fields), rec, t0,
                           cs.output_len)

        await asyncio.gather(*[client() for _ in range(cs.concurrency)])
        wall = time.perf_counter() - t0
    return recs, {"wall_s": wall}


def summarize_closed(recs: list[Record], cs: ClosedSpec, meta: dict, expected_model=None) -> dict:
    lo, hi = cs.warm_s, cs.duration_s
    win = [r for r in recs if r.scheduled_s >= lo and r.end_s is not None and r.end_s <= hi]
    errors = [r for r in recs if r.error]
    wrong_model = [r for r in recs if expected_model and r.resp_model is not None
                   and r.resp_model != expected_model(r.adapter)]
    span = hi - lo
    out_tok = sum(r.completion_tokens or 0 for r in win)
    return {"spec": asdict(cs), "n_sent": len(recs), "n_window": len(win), "window_s": span,
            "throughput_rps": len(win) / span, "output_tok_s": out_tok / span,
            "ttft_s": _pct(np.array([r.ttft_s for r in win if r.ttft_s is not None])),
            "tpot_s": _pct(np.array([r.tpot_s for r in win if r.tpot_s is not None])),
            "errors": len(errors), "error_examples": [r.error for r in errors[:3]], "wrong_model": len(wrong_model),
            "valid": not errors and not wrong_model, "wall_s": meta["wall_s"]}
