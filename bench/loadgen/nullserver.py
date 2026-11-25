"""Null server: a CPU-only stand-in for an engine (Task 4, item 3). Streams exactly max_tokens OpenAI
completion chunks with continuous usage, after `ttft` seconds, `itl` seconds apart.

    .venv-bench/bin/python -m bench.loadgen.nullserver --port 8100 --procs 8 --ttft 0.05 --itl 0.01
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import socket

from aiohttp import web


def make_app(ttft: float, itl: float) -> web.Application:
    async def completions(req: web.Request):
        body = await req.json()
        L = int(body.get("max_tokens", 16))
        n_in = len(body["prompt"]) if isinstance(body.get("prompt"), list) else 1
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(req)
        await asyncio.sleep(ttft)
        model = body.get("model", "null")
        for i in range(1, L + 1):
            chunk = {"id": "x", "object": "text_completion", "model": model,
                     "choices": [{"index": 0, "text": " t", "finish_reason": None if i < L else "length"}],
                     "usage": {"prompt_tokens": n_in, "completion_tokens": i, "total_tokens": n_in + i}}
            await resp.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
            if i < L:
                await asyncio.sleep(itl)
        final = {"id": "x", "object": "text_completion", "model": model, "choices": [],
                 "usage": {"prompt_tokens": n_in, "completion_tokens": L, "total_tokens": n_in + L}}
        await resp.write(b"data: " + json.dumps(final).encode() + b"\n\ndata: [DONE]\n\n")
        await resp.write_eof()
        return resp

    async def ok(_):
        return web.json_response({"data": [{"id": "null"}]})

    async def metrics(_):
        return web.Response(text='vllm:num_requests_waiting{model_name="null"} 0\n'
                                 'vllm:kv_cache_usage_perc{model_name="null"} 0.0\n'
                                 'vllm:cache_config_info{block_size="16",num_gpu_blocks="100"} 1.0\n')

    app = web.Application(client_max_size=64 * 2**20)
    app.router.add_get("/metrics", metrics)
    app.router.add_post("/v1/completions", completions)
    app.router.add_get("/health", ok)
    app.router.add_get("/v1/models", ok)
    return app


def _serve(port: int, ttft: float, itl: float):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.bind(("127.0.0.1", port))
    web.run_app(make_app(ttft, itl), sock=sock, print=None, access_log=None)


def start(port: int, procs: int, ttft: float, itl: float) -> list:
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_serve, args=(port, ttft, itl), daemon=True) for _ in range(procs)]
    for p in ps:
        p.start()
    return ps


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--ttft", type=float, default=0.05)
    ap.add_argument("--itl", type=float, default=0.01)
    a = ap.parse_args()
    for p in start(a.port, a.procs, a.ttft, a.itl):
        p.join()
