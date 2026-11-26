"""Swap/packing proxy (bench/engines/swap_proxy.py) against CPU-only null backends."""

import asyncio
import json
import socket

import aiohttp
import pytest

from bench.engines.swap_proxy import BASE, Proxy
from bench.loadgen import nullserver


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.fixture(scope="module")
def backends():
    ports = [free_port(), free_port()]
    procs = [p for port in ports for p in nullserver.start(port, 1, ttft=0.05, itl=0.005)]
    import time
    import urllib.request
    for port in ports:
        for _ in range(100):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1)
                break
            except Exception:
                time.sleep(0.1)
    yield [f"http://127.0.0.1:{p}" for p in ports]
    for p in procs:
        p.kill()


async def _req(session, url, model, L=4, stream=True):
    body = {"model": model, "prompt": [1, 2, 3], "max_tokens": L, "stream": stream}
    async with session.post(f"{url}/v1/completions", json=body) as r:
        assert r.status == 200, await r.text()
        if not stream:
            return [json.loads(await r.text())["model"]]
        models = []
        async for line in r.content:
            line = line.strip()
            if line.startswith(b"data:") and line[5:].strip() != b"[DONE]":
                models.append(json.loads(line[5:])["model"])
        return models


def run(backends_urls, k, adapters, scenario, swap_s=0.1):
    port = free_port()
    cfg = {"port": port, "base_name": "Base/M", "served_name": "Base/M", "adapters": adapters,
           "backends": backends_urls[:k], "weights": {}, "swap_mode": f"sleep:{swap_s}"}

    async def main():
        px = Proxy(cfg)
        runner = await px.start()
        url = f"http://127.0.0.1:{port}"
        try:
            async with aiohttp.ClientSession() as s:
                out = await scenario(s, url, px)
        finally:
            await px.session.close()
            await runner.cleanup()
        return out, px
    return asyncio.run(main())


def test_model_field_rewritten_and_base_routed(backends):
    async def sc(s, url, px):
        a = await _req(s, url, "a1")
        b = await _req(s, url, "Base/M")
        c = await _req(s, url, "a1")
        return a, b, c
    (a, b, c), px = run(backends, 1, ["a0", "a1"], sc)
    assert set(a) == {"a1"} and set(b) == {"Base/M"} and set(c) == {"a1"}
    # BASE -> a1, a1 -> BASE, BASE -> a1
    assert [(x["from"], x["to"]) for x in px.backends[0].swaps] == [(BASE, "a1"), ("a1", BASE), (BASE, "a1")]


def test_fcfs_pull_forward_and_no_starvation(backends):
    async def sc(s, url, px):
        # queued together on one backend: A B A -> both A first (pull-forward), then one swap to B
        return await asyncio.gather(_req(s, url, "a0", L=20), _req(s, url, "a1"), _req(s, url, "a0"))
    _, px = run(backends, 1, ["a0", "a1"], sc)
    assert [(x["from"], x["to"]) for x in px.backends[0].swaps] == [(BASE, "a0"), ("a0", "a1")]


def test_packed_no_swaps_after_first_load(backends):
    async def sc(s, url, px):
        for _ in range(3):
            await asyncio.gather(_req(s, url, "a0"), _req(s, url, "a1"))
    _, px = run(backends, 2, ["a0", "a1"], sc)
    # a0 -> backend 0, a1 -> backend 1: one initial load each, then never again
    assert [len(b.swaps) for b in px.backends] == [1, 1]
    assert px.owner["a0"].idx == 0 and px.owner["a1"].idx == 1 and px.owner[BASE].idx == 0


def test_unknown_model_404_and_metrics(backends):
    async def sc(s, url, px):
        async with s.post(f"{url}/v1/completions", json={"model": "nope", "prompt": [1]}) as r:
            st = r.status
        await _req(s, url, "a0")
        async with s.get(f"{url}/metrics") as r:
            m = await r.text()
        return st, m
    (st, m), _ = run(backends, 2, ["a0", "a1"], sc)
    assert st == 404
    assert 'vllm:num_requests_waiting{backend="proxy"} 0' in m
    assert 'vllm:num_requests_waiting{backend="0",model_name="null"} 0' in m
    assert "proxy:swaps_total 1" in m
    assert m.count("vllm:kv_cache_usage_perc ") == 1


# 2026-11-26: a client that gives up while its request is queued must not cause a swap afterwards. a0 is
# in flight (long), a1 queued behind it; the a1 client times out; once a0 finishes no swap to a1 happens.
def test_abandoned_queued_request_causes_no_swap(backends):
    async def sc(s, url, px):
        long_a0 = asyncio.ensure_future(_req(s, url, "a0", L=60))
        await asyncio.sleep(0.2)                    # a0 loaded and generating
        try:
            await asyncio.wait_for(_req(s, url, "a1"), timeout=0.1)
        except asyncio.TimeoutError:
            pass
        await long_a0
        await asyncio.sleep(0.5)
        return [b.swapping for b in px.backends]
    swapping, px = run(backends, 1, ["a0", "a1"], sc, swap_s=0.05)
    assert [(x["from"], x["to"]) for x in px.backends[0].swaps] == [(BASE, "a0")]
    assert swapping == [False] and len(px.backends[0].queue) == 0
