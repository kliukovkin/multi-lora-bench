"""Open-loop runner: dispatch a precomputed plan, stream responses, validate the run.

Definitions are in docs/DESIGN.md ("Open-loop dispatch and send lag", "Metrics").
Since Task 3 (2026-11-25): latency is measured from the **scheduled** send time; inter-token gaps
come from the stream; every chunk carries continuous usage so the first content chunk is verified to
hold exactly one token; per-request SLO failure term; stationarity over 10 s windows; attainment by
adapter popularity bucket.
"""

from __future__ import annotations

import asyncio
import gc
import json
import sys
import time
from dataclasses import asdict, dataclass

import aiohttp
import numpy as np

from ..canary import REQUEST_FIELDS, choose_probes, parse_top_logprobs, probe_ids, verdict as canary_verdict
from .arrivals import make_timeline
from .prompts import make_prompts
from .sampler import AdapterSampler, SamplerSpec

SEND_LAG_P99_LIMIT_S = 0.005
# C36: the gate counts late sends (lag > 5 ms) instead of reading the p99 directly. Allowed: 1 % of sends,
# but at least SEND_LAG_LATE_MIN, so a short low-rate probe (n of a few hundred) is not invalidated by two or
# three ~10 ms scheduler hiccups. Identical to "p99 <= 5 ms" once n >= 100 * SEND_LAG_LATE_MIN.
SEND_LAG_LATE_MIN = 5
DRAIN_TIMEOUT = "not finished within drain timeout"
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
    exclude_first_s: float = 0.0    # requests scheduled before this are run but not scored
    catalog_limit: int | None = None  # use only the first N catalog adapters (binding-constraint probes)
    probe_fraction: float = 0.0     # share of requests that are canary probes (docs/P0.md: at least 0.01)
    probe_cross_fraction: float = 0.25  # share of the probes that carry another adapter's probe


@dataclass
class Planned:
    id: int
    scheduled_s: float
    adapter: str | None
    prompt: "list[int] | np.ndarray"
    probe: str | None = None        # None | own | cross (bench/canary.py)
    probe_of: str | None = None     # the adapter whose probe prompt this request carries


@dataclass
class Record:
    id: int
    adapter: str | None
    scheduled_s: float
    send_s: float | None = None
    send_lag_s: float | None = None
    first_token_s: float | None = None   # absolute (s from t0)
    ttft_s: float | None = None          # first token - SCHEDULED time (primary)
    ttft_from_send_s: float | None = None
    end_s: float | None = None
    e2e_s: float | None = None           # end - SCHEDULED time
    tpot_s: float | None = None          # (end - first token) / (L - 1)
    gap_p99_s: float | None = None       # inter-chunk gaps after the first token
    gap_max_s: float | None = None
    first_chunk_tokens: int | None = None  # completion_tokens reported on the first content chunk
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    n_chunks: int = 0
    resp_model: str | None = None
    http_status: int | None = None
    error: str | None = None
    slo_fail: str | None = None          # None | ttft | tpot | both | error | length
    probe: str | None = None             # None | own | cross
    probe_of: str | None = None
    top_logprobs: dict | None = None     # probes: token id -> logprob of the first generated token


@dataclass
class SLO:
    ttft_s: float = 1.0
    tpot_s: float = 0.050


def build_plan(spec: LoadSpec, catalog: list[str], vocab: np.ndarray, canary: dict | None = None) -> list[Planned]:
    """canary: the catalog's reference table (bench/canary.py); needed when spec.probe_fraction > 0."""
    cat = catalog[: spec.catalog_limit] if spec.catalog_limit else catalog
    times = make_timeline(spec.arrival, spec.rate, spec.duration_s, seed=spec.seed, cv=spec.cv)
    names: list[str | None] = list(AdapterSampler(cat, SamplerSpec.parse(spec.sampler), seed=spec.seed).assign(times))
    if spec.base_fraction > 0:
        from .seeds import stream
        is_base = stream(spec.seed, "base-mask").random(len(times)) < spec.base_fraction
        names = [None if b else n for b, n in zip(is_base, names)]
    prompts = make_prompts(len(times), spec.input_len, vocab, seed=spec.seed)
    plan = [Planned(i, float(t), n, prompts[i]) for i, (t, n) in enumerate(zip(times, names))]
    if spec.probe_fraction > 0:
        if canary is None:
            raise ValueError("probe_fraction > 0 needs the catalog's canary table")
        if canary["probe_len"] != spec.input_len:
            raise ValueError(f"canary probes are {canary['probe_len']} tokens, the workload's prompts {spec.input_len}")
        pb = popularity_buckets(spec, catalog)
        picks = choose_probes(names, [pb.get(n, "all") for n in names], spec.probe_fraction, spec.seed,
                              spec.probe_cross_fraction)
        for i, (kind, of) in picks.items():
            plan[i].probe, plan[i].probe_of = kind, of
            ref = canary["entries"][of]
            plan[i].prompt = probe_ids(canary["seed"], ref["index"], vocab, spec.input_len, ref.get("variant", 0))
    return plan


class _LazyBody:
    """Request body built inside the request task (keeps large plans' memory small)."""
    __slots__ = ("p", "model", "L", "extra")

    def __init__(self, p, model, L, extra):
        self.p, self.model, self.L, self.extra = p, model, L, extra

    def build(self) -> dict:
        return _body(self.p, self.model, self.L, self.extra)


async def _one(session: aiohttp.ClientSession, url: str, body, rec: Record, t0: float, L: int,
               parse_probe=parse_top_logprobs) -> None:
    if isinstance(body, _LazyBody):
        body = body.build()
    rec.send_s = time.perf_counter() - t0          # immediately before the request is issued
    rec.send_lag_s = rec.send_s - rec.scheduled_s
    try:
        async with session.post(url, json=body) as resp:
            rec.http_status = resp.status
            if resp.status != 200:
                rec.error = f"HTTP {resp.status}: {(await resp.text())[:300]}"
                return
            usage = None
            arrivals = []
            async for raw in resp.content:
                line = raw.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                now = time.perf_counter() - t0
                chunk = json.loads(payload)
                if rec.resp_model is None and chunk.get("model"):
                    rec.resp_model = chunk["model"]
                if chunk.get("choices"):
                    if rec.first_token_s is None:
                        rec.first_token_s = now
                        u = chunk.get("usage") or {}
                        rec.first_chunk_tokens = u.get("completion_tokens")
                        if rec.probe:
                            rec.top_logprobs = parse_probe(chunk)
                    arrivals.append(now)
                    rec.n_chunks += 1
                if chunk.get("usage"):
                    usage = chunk["usage"]
                if chunk.get("error"):
                    rec.error = f"stream error: {str(chunk['error'])[:300]}"
            end = time.perf_counter() - t0
            rec.end_s = end
            rec.e2e_s = end - rec.scheduled_s
            if usage:
                rec.prompt_tokens = usage.get("prompt_tokens")
                rec.completion_tokens = usage.get("completion_tokens")
            else:
                rec.error = rec.error or "no usage in stream"
            if rec.first_token_s is None:
                rec.error = rec.error or "no content chunk"
            else:
                rec.ttft_s = rec.first_token_s - rec.scheduled_s
                rec.ttft_from_send_s = rec.first_token_s - rec.send_s
                if L > 1:
                    rec.tpot_s = (end - rec.first_token_s) / (L - 1)
                if len(arrivals) > 1:
                    gaps = np.diff(arrivals)
                    rec.gap_p99_s = float(np.percentile(gaps, 99))
                    rec.gap_max_s = float(gaps.max())
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        rec.error = f"{type(e).__name__}: {e}"[:300]


def _body(p: Planned, model: str, L: int, extra_fields: dict | None) -> dict:
    prompt = p.prompt.tolist() if hasattr(p.prompt, "tolist") else p.prompt
    body = {"model": model, "prompt": prompt, "max_tokens": L, "min_tokens": L, "ignore_eos": True, "temperature": 0.0,
            "stream": True, "stream_options": {"include_usage": True, "continuous_usage_stats": True}, **(extra_fields or {})}
    if p.probe:
        body.update((extra_fields or {}).get("_probe_fields") or REQUEST_FIELDS)
    body.pop("_probe_fields", None)
    return body


async def sleep_until(target: float) -> None:
    """Return at perf_counter() == target, within microseconds. One long sleep is not enough: Linux lets a
    poll/epoll timeout fire late by 0.1 % of its length (the kernel's timeout slack; select_estimate_accuracy),
    so a 47 s wait woke 46 ms late and a 6 s one 6 ms late, on an idle host every time. At 0.4 req/s the gaps
    are seconds long and about 6 % of the sends missed the 5 ms limit (the server, 2026-12-25: every stage-1 cell
    failed on it). So the wait is cut into pieces of nine tenths of what is left; the last piece is under 20 ms
    (slack under 20 us), then the spin."""
    while True:
        left = target - time.perf_counter()
        if left <= SPIN_S:
            break
        await asyncio.sleep(left - SPIN_S if left < 0.02 else left * 0.9)
    while time.perf_counter() < target:
        pass


async def run_plan(plan: list[Planned], spec: LoadSpec, base_url: str, model_field, extra_fields: dict | None = None,
                   progress=None, t0_abs: float | None = None, parse_probe=None) -> tuple[list[Record], dict]:
    """model_field: callable adapter -> model string, or a dict (picklable, for shards).
    parse_probe: chunk -> {token id: logprob} for canary probes (default bench.canary.parse_top_logprobs; an
    engine that returns token texts passes bench.canary.text_parser).
    t0_abs: absolute perf_counter() time of t=0, shared across shard processes (CLOCK_MONOTONIC is
    system-wide on Linux); default: 1 s from now."""
    url = f"{base_url}/v1/completions"
    L = spec.output_len
    mf = model_field.get if isinstance(model_field, dict) else model_field
    bodies = [_LazyBody(p, mf(p.adapter), L, extra_fields) for p in plan]
    recs = [Record(p.id, p.adapter, p.scheduled_s, probe=p.probe, probe_of=p.probe_of) for p in plan]
    timeout = aiohttp.ClientTimeout(total=spec.request_timeout_s)
    # keepalive_timeout: an idle connection is dropped by the client after 1 s. The engines' HTTP servers close
    # idle connections themselves after a few seconds (uvicorn's default is 5 s); at 0.4 req/s a pooled
    # connection is often older than that, and a request sent on it just as the server closes it fails with
    # "Server disconnected" (the server, 2026-12-25/26: one request in each of two SGLang cells). A new local
    # connection costs well under a millisecond.
    conn = aiohttp.TCPConnector(limit=0, ttl_dns_cache=None, keepalive_timeout=1.0)
    # GC stays ENABLED (DECISIONS.md C25): disabling it for 300 s probes grew the client's heap until
    # allocations stalled on page-cache reclaim (send-lag spikes rising through and across probes).
    # gc.freeze() moves everything alive now into the permanent generation, so collections during the
    # probe only scan the probe's own young objects (sub-millisecond).
    gc.collect()
    gc.freeze()
    gc_was = gc.isenabled()
    gc.enable()
    # Other threads of this process (the GPU and CPU monitors) take the interpreter lock in slices of the switch
    # interval, 5 ms by default: the send-lag limit itself. 0.5 ms keeps a dispatcher's wait for the lock an order
    # below the limit. (Not what made the sends late on the server on 2026-12-25: see sleep_until.)
    switch_was = sys.getswitchinterval()
    sys.setswitchinterval(0.0005)
    tasks = []
    try:
        async with aiohttp.ClientSession(timeout=timeout, connector=conn) as session:
            now = time.perf_counter()
            t0 = t0_abs if t0_abs is not None else now + 1.0
            t_start_wall = time.time() + (t0 - now)
            for p, body, rec in zip(plan, bodies, recs):
                target = t0 + p.scheduled_s
                await sleep_until(target)
                tasks.append(asyncio.create_task(_one(session, url, body, rec, t0, L, parse_probe or parse_top_logprobs)))
            dispatch_end = time.perf_counter() - t0
            done, pending = await asyncio.wait(tasks, timeout=spec.drain_timeout_s) if tasks else (set(), set())
            for t in pending:
                t.cancel()
            for r in recs:
                if r.end_s is None and r.error is None:
                    r.error = DRAIN_TIMEOUT
            run_end = time.perf_counter() - t0
    finally:
        sys.setswitchinterval(switch_was)
        gc.unfreeze()
        gc.collect()
        if not gc_was:
            gc.disable()
    meta = {"t_start_wall": t_start_wall, "dispatch_end_s": dispatch_end, "run_end_s": run_end,
            "drain_pending": len(pending)}
    return recs, meta


def _pct(x, qs=(50, 90, 95, 99)):
    x = np.asarray([v for v in x if v is not None], dtype=float)
    if len(x) == 0:
        return None
    return {**{f"p{q}": float(np.percentile(x, q)) for q in qs}, "mean": float(x.mean()), "max": float(x.max()),
            "n": int(len(x))}


def classify(r: Record, slo: SLO, L: int) -> str | None:
    """Which SLO term a request failed (None = met). Measured from the scheduled time."""
    if r.error:
        return "error"
    if r.completion_tokens != L:
        return "length"
    t = r.ttft_s is None or r.ttft_s > slo.ttft_s
    p = r.tpot_s is None or r.tpot_s > slo.tpot_s
    return "both" if t and p else "ttft" if t else "tpot" if p else None


def stationarity(recs: list[Record], window_s: float = 10.0, engine_waiting: list[tuple[float, float]] | None = None,
                 t_from: float = 0.0) -> dict:
    """Upward trend in TTFT (or the engine's waiting queue) over 10 s windows means the probe is not in
    steady state (offered load above what the engine sustains). Criterion (DECISIONS.md C17): compare the
    last third of windows with the first third; non-stationary if TTFT p50 rises by > 50 % AND by > 0.2 s,
    or the mean waiting queue rises by > 2x AND by > 2 requests."""
    rs = [r for r in recs if r.ttft_s is not None and r.scheduled_s >= t_from]
    if not rs:
        return {"stationary": None, "reason": "no requests"}
    t_end = max(r.scheduled_s for r in rs)
    nwin = max(1, int((t_end - t_from) // window_s) + 1)
    win_ttft = []
    for w in range(nwin):
        lo = t_from + w * window_s
        v = [r.ttft_s for r in rs if lo <= r.scheduled_s < lo + window_s]
        win_ttft.append(float(np.median(v)) if v else None)
    vals = [v for v in win_ttft if v is not None]
    reasons = []
    k = max(1, len(vals) // 3)
    if len(vals) >= 3:
        a, b = float(np.median(vals[:k])), float(np.median(vals[-k:]))
        if b > 1.5 * a and b - a > 0.2:
            reasons.append(f"TTFT p50 rose from {a:.3f}s (first third) to {b:.3f}s (last third)")
        # A probe can saturate within its first windows; then the first third already looks bad. Also
        # compare with the first window alone (the queue starts empty). DECISIONS.md C21.
        w0 = vals[0]
        if not reasons and b > 1.5 * w0 and b - w0 > 0.2:
            reasons.append(f"TTFT p50 rose from {w0:.3f}s (first window) to {b:.3f}s (last third)")
    q = None
    if engine_waiting:
        ws = [(t, v) for t, v in engine_waiting if t >= t_from]
        if len(ws) >= 6:
            k2 = len(ws) // 3
            qa, qb = float(np.mean([v for _, v in ws[:k2]])), float(np.mean([v for _, v in ws[-k2:]]))
            q = {"first_third": qa, "last_third": qb}
            if qb > 2 * qa and qb - qa > 2:
                reasons.append(f"engine waiting queue rose from {qa:.1f} to {qb:.1f}")
    return {"stationary": not reasons, "reasons": reasons, "window_s": window_s, "ttft_p50_by_window": win_ttft,
            "waiting_thirds": q}


def popularity_buckets(spec: LoadSpec, catalog: list[str]) -> dict[str, str]:
    """adapter -> head | middle | tail by rank: head = top ranks holding the first 50 % of traffic mass,
    tail = ranks beyond 90 % of the mass, middle in between."""
    cat = catalog[: spec.catalog_limit] if spec.catalog_limit else catalog
    s = AdapterSampler(cat, SamplerSpec.parse(spec.sampler), seed=spec.seed)
    if s.spec.drift:
        return {}
    m = s.initial_mapping()
    cum = np.cumsum(s.probs)
    out = {}
    for rank, idx in enumerate(m):
        before = cum[rank] - s.probs[rank]
        out[cat[idx]] = "head" if before < 0.5 else "middle" if before < 0.9 else "tail"
    return out


def summarize(recs: list[Record], spec: LoadSpec, slo: SLO, meta: dict, catalog: list[str] | None = None,
              engine_waiting: list[tuple[float, float]] | None = None, expected_model=None,
              lag_gate: str = "invalidate", canary: dict | None = None) -> dict:
    L, I = spec.output_len, spec.input_len
    for r in recs:
        r.slo_fail = classify(r, slo, L)
    scored = [r for r in recs if r.scheduled_s >= spec.exclude_first_s]
    n = len(scored)
    errors = [r for r in recs if r.error]
    # A request still unfinished at the drain timeout is an SLO failure of an overloaded configuration, not
    # a broken measurement (DECISIONS.md C31): it is classified "error" (fails the SLO) but does not
    # invalidate the probe. Every other error still does.
    hard_errors = [r for r in errors if r.error != DRAIN_TIMEOUT]
    bad_out = [r for r in recs if not r.error and r.completion_tokens != L]
    bad_in = [r for r in recs if not r.error and r.prompt_tokens != I]
    bad_first = [r for r in recs if not r.error and r.first_chunk_tokens not in (1, None)]
    no_first_usage = [r for r in recs if not r.error and r.first_chunk_tokens is None]
    bad_model = []
    if expected_model is not None:
        bad_model = [r for r in recs if not r.error and r.resp_model != expected_model(r.adapter)]
    lags = [r.send_lag_s for r in recs if r.send_lag_s is not None]
    lag_p99 = float(np.percentile(lags, 99)) if lags else None
    reasons = []
    if n == 0:
        reasons.append("no requests planned")
    n_late = sum(1 for x in lags if x > SEND_LAG_P99_LIMIT_S)
    late_allowed = max(int(np.ceil(0.01 * len(lags))), SEND_LAG_LATE_MIN)
    lag_flag = None
    if n_late > late_allowed:
        lag_flag = (f"{n_late} of {len(lags)} sends late by > {SEND_LAG_P99_LIMIT_S * 1000:.0f} ms "
                    f"(allowed {late_allowed}; p99 send lag {lag_p99 * 1000:.2f} ms)")
        if lag_gate == "invalidate":
            reasons.append(lag_flag)
    if bad_out:
        reasons.append(f"{len(bad_out)} requests with completion_tokens != {L} "
                       f"(e.g. id {bad_out[0].id}: {bad_out[0].completion_tokens})")
    if bad_in:
        reasons.append(f"{len(bad_in)} requests with prompt_tokens != {I} (e.g. id {bad_in[0].id}: {bad_in[0].prompt_tokens})")
    if hard_errors:
        reasons.append(f"{len(hard_errors)} requests errored (e.g. id {hard_errors[0].id}: {hard_errors[0].error})")
    # Engines occasionally coalesce tokens into one chunk (vLLM: 2 of 1149 requests at 13 req/s). Such a
    # request's TTFT is measured at its 2nd+ token, i.e. overstated (conservative). Up to 1 % of requests
    # is tolerated and reported; above that the probe is invalid (DECISIONS.md C23).
    if bad_first and len(bad_first) > 0.01 * max(1, len(recs)):
        reasons.append(f"{len(bad_first)} requests ({len(bad_first) / len(recs):.1%}) whose first content chunk held "
                       f"{bad_first[0].first_chunk_tokens} tokens (> 1 % tolerated; TTFT would not be the first token)")
    if bad_model:
        reasons.append(f"{len(bad_model)} responses with an unexpected model name (e.g. id {bad_model[0].id}: "
                       f"{bad_model[0].resp_model!r} for adapter {bad_model[0].adapter!r})")
    cv = None
    if canary is not None:
        pb = popularity_buckets(spec, catalog) if catalog else {}
        cv = canary_verdict([{"adapter": r.adapter, "probe": r.probe, "probe_of": r.probe_of, "error": r.error,
                              "top": {int(k): v for k, v in r.top_logprobs.items()} if r.top_logprobs else None}
                             for r in recs if r.probe], canary, classes=pb or None,
                            n_requests=sum(1 for r in recs if r.adapter is not None))
        reasons += ["canary: " + x for x in cv["reasons"]]
    good = [r for r in scored if not r.error]
    ok = [r for r in scored if r.slo_fail is None]
    # C44: upper bound on attainment if every late-sent request had passed. A probe invalid only because of
    # late sends whose bound is still below the SLO target fails regardless of the lag (bench/goodput.py).
    late_fail = sum(1 for r in scored if r.slo_fail is not None and (r.send_lag_s or 0) > SEND_LAG_P99_LIMIT_S)
    att_ub_late = (len(ok) + late_fail) / n if n else None
    only_lag = bool(reasons) and lag_flag is not None and reasons == [lag_flag]
    fails = {k: sum(1 for r in scored if r.slo_fail == k) for k in ("ttft", "tpot", "both", "error", "length")}
    st = stationarity(recs, engine_waiting=engine_waiting, t_from=spec.exclude_first_s)
    buckets = {}
    if catalog:
        pb = popularity_buckets(spec, catalog)
        for b in ("head", "middle", "tail"):
            rb = [r for r in scored if pb.get(r.adapter) == b]
            buckets[b] = {"n": len(rb), "attainment": (sum(1 for r in rb if r.slo_fail is None) / len(rb)) if rb else None,
                          "n_adapters": sum(1 for v in pb.values() if v == b)}
    span = meta["run_end_s"]
    return {
        "valid": not reasons, "invalid_reasons": reasons,
        "attainment_ub_if_late_passed": att_ub_late, "invalid_only_send_lag": only_lag,
        "stationary": st["stationary"], "stationarity": st,
        "n_planned": len(recs), "n_scored": n, "exclude_first_s": spec.exclude_first_s,
        "n_errors": len(errors), "n_drain_timeouts": len(errors) - len(hard_errors), "n_completion_mismatch": len(bad_out), "n_prompt_mismatch": len(bad_in),
        "n_first_chunk_not_one_token": len(bad_first), "n_first_chunk_without_usage": len(no_first_usage),
        "n_chunks_equal_L": sum(1 for r in recs if not r.error and r.n_chunks == L),
        "n_model_mismatch": len(bad_model),
        "offered_rate": spec.rate, "achieved_send_rate": (len(recs) / meta["dispatch_end_s"]) if meta["dispatch_end_s"] > 0 else None,
        "slo": asdict(slo), "latency_reference": "scheduled send time",
        "slo_attainment": len(ok) / n if n else None, "slo_fail_terms": fails,
        "attainment_by_popularity": buckets,
        "send_lag_s": _pct(lags), "n_late_sends": n_late, "late_sends_allowed": late_allowed,
        "send_lag_flag": lag_flag if lag_gate != "invalidate" else None, "send_lag_gate": lag_gate, "ttft_s": _pct([r.ttft_s for r in good]),
        "ttft_from_send_s": _pct([r.ttft_from_send_s for r in good]), "tpot_s": _pct([r.tpot_s for r in good]),
        "e2e_s": _pct([r.e2e_s for r in good]), "gap_p99_s": _pct([r.gap_p99_s for r in good]),
        "gap_max_s": _pct([r.gap_max_s for r in good]),
        "output_tok_per_s": sum(r.completion_tokens or 0 for r in recs if not r.error) / span if span > 0 else None,
        "distinct_adapters": len({r.adapter for r in recs}),
        "canary": cv,
        "meta": meta,
    }


def write_jsonl(path, recs: list[Record]) -> None:
    with open(path, "x") as f:
        for r in recs:
            f.write(json.dumps(asdict(r)) + "\n")

