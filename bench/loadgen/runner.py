"""Open-loop runner: dispatch a precomputed plan, stream responses, validate the run.

Definitions are in docs/DESIGN.md ("Open-loop dispatch and send lag", "Metrics").
"""

from __future__ import annotations

import asyncio
import gc
import json
import time
from dataclasses import asdict, dataclass

import aiohttp
import numpy as np

from .arrivals import make_timeline
from .prompts import make_prompts
from .sampler import AdapterSampler, SamplerSpec

SEND_LAG_P99_LIMIT_S = 0.005
SPIN_S = 0.0015          # sleep until this close to the scheduled time, then spin


@dataclass
class LoadSpec:
    rate: float
    duration_s: float
    input_len: int
    output_len: int
    sampler: str = "zipf:1.2"
    arrival: str = "poisson"        # poisson | gamma
    cv: float | None = None
    seed: int = 0
    base_fraction: float = 0.0      # share of requests sent to the base model (no adapter)
    request_timeout_s: float = 600.0
    drain_timeout_s: float = 300.0


@dataclass
class Planned:
    id: int
    scheduled_s: float
    adapter: str | None
    prompt: list[int]


@dataclass
class Record:
    id: int
    adapter: str | None
    scheduled_s: float
    send_s: float | None = None
    send_lag_s: float | None = None
    ttft_s: float | None = None
    end_s: float | None = None
    e2e_s: float | None = None
    tpot_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    n_chunks: int = 0
    http_status: int | None = None
    error: str | None = None


@dataclass
class SLO:
    ttft_s: float = 1.0
    tpot_s: float = 0.050


def build_plan(spec: LoadSpec, catalog: list[str], vocab: np.ndarray) -> list[Planned]:
    times = make_timeline(spec.arrival, spec.rate, spec.duration_s, seed=spec.seed, cv=spec.cv)
    names: list[str | None] = list(AdapterSampler(catalog, SamplerSpec.parse(spec.sampler), seed=spec.seed).assign(times))
    if spec.base_fraction > 0:
        from .seeds import stream
        is_base = stream(spec.seed, "base-mask").random(len(times)) < spec.base_fraction
        names = [None if b else n for b, n in zip(is_base, names)]
    prompts = make_prompts(len(times), spec.input_len, vocab, seed=spec.seed)
    return [Planned(i, float(t), n, prompts[i].tolist()) for i, (t, n) in enumerate(zip(times, names))]


async def _one(session: aiohttp.ClientSession, url: str, body: dict, rec: Record, t0: float, L: int) -> None:
    rec.send_s = time.perf_counter() - t0          # immediately before the request is issued
    rec.send_lag_s = rec.send_s - rec.scheduled_s
    try:
        async with session.post(url, json=body) as resp:
            rec.http_status = resp.status
            if resp.status != 200:
                rec.error = f"HTTP {resp.status}: {(await resp.text())[:300]}"
                return
            usage = None
            async for raw in resp.content:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                chunk = json.loads(payload)
                if chunk.get("choices"):
                    if rec.ttft_s is None:
                        rec.ttft_s = time.perf_counter() - t0 - rec.send_s
                    rec.n_chunks += 1
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("error"):
                    rec.error = f"stream error: {str(chunk['error'])[:300]}"
            end = time.perf_counter() - t0
            rec.end_s = end
            rec.e2e_s = end - rec.send_s
            if usage:
                rec.prompt_tokens = usage.get("prompt_tokens")
                rec.completion_tokens = usage.get("completion_tokens")
            else:
                rec.error = rec.error or "no usage in stream"
            if rec.ttft_s is None:
                rec.error = rec.error or "no content chunk"
            elif L > 1:
                rec.tpot_s = (rec.e2e_s - rec.ttft_s) / (L - 1)
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        rec.error = f"{type(e).__name__}: {e}"[:300]


async def run_plan(plan: list[Planned], spec: LoadSpec, base_url: str, model_field, extra_fields: dict | None = None,
                   progress=None) -> tuple[list[Record], dict]:
    url = f"{base_url}/v1/completions"
    L = spec.output_len
    bodies = []
    for p in plan:
        bodies.append({"model": model_field(p.adapter), "prompt": p.prompt, "max_tokens": L, "min_tokens": L,
                       "ignore_eos": True, "temperature": 0.0, "stream": True,
                       "stream_options": {"include_usage": True}, **(extra_fields or {})})
    recs = [Record(p.id, p.adapter, p.scheduled_s) for p in plan]
    timeout = aiohttp.ClientTimeout(total=spec.request_timeout_s)
    conn = aiohttp.TCPConnector(limit=0, ttl_dns_cache=None)
    gc.collect()
    gc_was = gc.isenabled()
    gc.disable()           # no collector pauses inside the dispatch window
    tasks = []
    try:
        async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
            t0 = time.perf_counter() + 1.0
            t_start_wall = time.time() + 1.0
            for p, body, rec in zip(plan, bodies, recs):
                target = t0 + p.scheduled_s
                delay = target - time.perf_counter()
                if delay > SPIN_S:
                    await asyncio.sleep(delay - SPIN_S)
                while time.perf_counter() < target:
                    pass
                tasks.append(asyncio.create_task(_one(session, url, body, rec, t0, L)))
            dispatch_end = time.perf_counter() - t0
            done, pending = await asyncio.wait(tasks, timeout=spec.drain_timeout_s) if tasks else (set(), set())
            for t in pending:
                t.cancel()
            for r in recs:
                if r.end_s is None and r.error is None:
                    r.error = "not finished within drain timeout"
            run_end = time.perf_counter() - t0
    finally:
        if gc_was:
            gc.enable()
    meta = {"t_start_wall": t_start_wall, "dispatch_end_s": dispatch_end, "run_end_s": run_end,
            "drain_pending": len(pending)}
    return recs, meta


def _pct(x, qs=(50, 90, 95, 99)):
    x = np.asarray([v for v in x if v is not None], dtype=float)
    if len(x) == 0:
        return None
    return {**{f"p{q}": float(np.percentile(x, q)) for q in qs}, "mean": float(x.mean()), "max": float(x.max()),
            "n": int(len(x))}


def summarize(recs: list[Record], spec: LoadSpec, slo: SLO, meta: dict) -> dict:
    L, I = spec.output_len, spec.input_len
    n = len(recs)
    errors = [r for r in recs if r.error]
    bad_out = [r for r in recs if not r.error and r.completion_tokens != L]
    bad_in = [r for r in recs if not r.error and r.prompt_tokens != I]
    lags = [r.send_lag_s for r in recs if r.send_lag_s is not None]
    lag_p99 = float(np.percentile(lags, 99)) if lags else None
    ok_slo = [r for r in recs if not r.error and r.completion_tokens == L and r.ttft_s is not None
              and r.ttft_s <= slo.ttft_s and r.tpot_s is not None and r.tpot_s <= slo.tpot_s]
    reasons = []
    if n == 0:
        reasons.append("no requests planned")
    if lag_p99 is not None and lag_p99 > SEND_LAG_P99_LIMIT_S:
        reasons.append(f"p99 send lag {lag_p99 * 1000:.2f} ms > {SEND_LAG_P99_LIMIT_S * 1000:.0f} ms")
    if bad_out:
        reasons.append(f"{len(bad_out)} requests with completion_tokens != {L} "
                       f"(e.g. id {bad_out[0].id}: {bad_out[0].completion_tokens})")
    if bad_in:
        reasons.append(f"{len(bad_in)} requests with prompt_tokens != {I} (e.g. id {bad_in[0].id}: {bad_in[0].prompt_tokens})")
    if errors:
        reasons.append(f"{len(errors)} requests errored (e.g. id {errors[0].id}: {errors[0].error})")
    good = [r for r in recs if not r.error]
    span = meta["run_end_s"]
    return {
        "valid": not reasons, "invalid_reasons": reasons,
        "n_planned": n, "n_errors": len(errors), "n_completion_mismatch": len(bad_out), "n_prompt_mismatch": len(bad_in),
        "offered_rate": spec.rate, "achieved_send_rate": (n / meta["dispatch_end_s"]) if meta["dispatch_end_s"] > 0 else None,
        "slo": asdict(slo), "slo_attainment": len(ok_slo) / n if n else None,
        "send_lag_s": _pct(lags), "ttft_s": _pct([r.ttft_s for r in good]), "tpot_s": _pct([r.tpot_s for r in good]),
        "e2e_s": _pct([r.e2e_s for r in good]),
        "output_tok_per_s": sum(r.completion_tokens or 0 for r in good) / span if span > 0 else None,
        "distinct_adapters": len({r.adapter for r in recs}),
        "meta": meta,
    }


def write_jsonl(path, recs: list[Record]) -> None:
    with open(path, "x") as f:
        for r in recs:
            f.write(json.dumps(asdict(r)) + "\n")

