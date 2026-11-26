"""Launcher + routing proxy for the merged-weights baselines (docs/BASELINES.md, B2 "merged" and B4 "swap").

    python -m bench.engines.swap_proxy <config.json>

The launcher starts k backend engine processes one after the other (each must be healthy before the next
starts, so each sees the previous one's memory as used), then serves an OpenAI-compatible endpoint on
`port` that routes every request to the backend that owns its adapter:

* Every adapter (and "__base__", the unmodified base model) is owned by exactly one backend: adapter i of
  the catalog -> backend i % k (static partition, as dLoRA's replicated baseline; DECISIONS.md C29).
* Each backend holds ONE merged model at a time ("active"). A request whose adapter is not active waits in
  a per-backend FIFO. Scheduling is FCFS with pull-forward: while the head of the queue is for the active
  adapter, every queued request for the active adapter is dispatched (also ones behind other adapters);
  when the head is for another adapter, nothing more is dispatched, in-flight requests drain, then the
  backend swaps to the head's adapter (vLLM reload_weights from that adapter's merged checkpoint).
  Requests that arrive while another adapter is at the head never jump it: no starvation.
* With k >= catalog size + 1 no backend ever swaps (pure S-LoRA "vLLM-packed"). k = 1 is model swap.
* The response `model` field is rewritten from the backend's served name to the adapter that actually
  served the request (the proxy knows which merged model was active), so the harness's per-request
  model-field check stays meaningful.

GET /metrics concatenates the backends' Prometheus text with a backend="i" label, replaces per-backend
KV usage by its max, and adds the proxy queue as vllm:num_requests_waiting{backend="proxy"} plus
proxy:* counters. GET /proxy/stats returns swap counts and durations as JSON.
"""

from __future__ import annotations

import asyncio
import collections
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import aiohttp
from aiohttp import web

BASE = "__base__"


class Pending:
    __slots__ = ("adapter", "go", "t_enq")

    def __init__(self, adapter):
        self.adapter = adapter
        self.go = asyncio.get_running_loop().create_future()
        self.t_enq = time.perf_counter()


class Backend:
    def __init__(self, idx: int, url: str, owned: list[str], weights: dict[str, str], swap_mode: str):
        self.idx, self.url, self.owned, self.weights, self.swap_mode = idx, url, set(owned), weights, swap_mode
        self.queue: collections.deque[Pending] = collections.deque()
        self.active = BASE          # backends are launched from the base checkpoint
        self.inflight = 0
        self.wake = asyncio.Event()
        self.swaps: list[dict] = []
        self.swapping = False
        self.errors: list[str] = []

    async def dispatcher(self, session: aiohttp.ClientSession):
        while True:
            await self.wake.wait()
            self.wake.clear()
            while self.queue:
                # drop requests whose client went away while queued: never swap for a request nobody awaits
                # (2026-11-26: swaps for abandoned requests ran into the post-probe idle window)
                if any(p.go.done() for p in self.queue):
                    self.queue = collections.deque(p for p in self.queue if not p.go.done())
                    continue
                head = self.queue[0]
                if head.adapter == self.active:
                    keep = collections.deque()
                    for p in self.queue:
                        if p.adapter == self.active:
                            if not p.go.done():        # done = the client went away while queued
                                self.inflight += 1
                                p.go.set_result(None)
                        else:
                            keep.append(p)
                    self.queue = keep
                    continue
                if self.inflight > 0:
                    break                  # wait for the in-flight requests of the active adapter to drain
                await self.swap(session, head.adapter)

    async def swap(self, session, adapter):
        t0 = time.perf_counter()
        self.swapping = True
        try:
            if self.swap_mode == "reload_weights":
                body = {"method": "reload_weights", "kwargs": {"weights_path": self.weights[adapter]}, "timeout": 600}
                async with session.post(f"{self.url}/collective_rpc", json=body,
                                        timeout=aiohttp.ClientTimeout(total=900)) as r:
                    txt = await r.text()
                    if r.status != 200:
                        raise RuntimeError(f"reload_weights HTTP {r.status}: {txt[:300]}")
            elif self.swap_mode.startswith("sleep:"):     # test backends: fixed delay
                await asyncio.sleep(float(self.swap_mode.split(":", 1)[1]))
            else:
                raise RuntimeError(f"unknown swap mode {self.swap_mode}")
        except Exception as e:
            self.errors.append(f"swap {self.active}->{adapter}: {e}")
            # fail every queued request of that adapter instead of hanging them
            keep = collections.deque()
            for p in self.queue:
                if p.adapter == adapter:
                    if not p.go.done():
                        p.go.set_exception(RuntimeError(f"swap to {adapter} failed: {e}"))
                else:
                    keep.append(p)
            self.queue = keep
            return
        finally:
            self.swapping = False
        dt = time.perf_counter() - t0
        self.swaps.append({"t": time.time(), "from": self.active, "to": adapter, "s": round(dt, 4),
                           "queued": len(self.queue)})
        self.active = adapter


class Proxy:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.base_name = cfg["base_name"]
        self.served = cfg.get("served_name", self.base_name)
        k = len(cfg["backends"])
        self.backends = []
        for i, url in enumerate(cfg["backends"]):
            owned = [n for j, n in enumerate(cfg["adapters"]) if j % k == i] + ([BASE] if i == 0 else [])
            self.backends.append(Backend(i, url, owned, cfg["weights"], cfg.get("swap_mode", "reload_weights")))
        self.owner: dict[str, Backend] = {n: b for b in self.backends for n in b.owned}
        self.served_re = re.compile(rb'"model":\s*"' + re.escape(self.served.encode()) + rb'"')

    def adapter_of(self, model: str) -> str | None:
        if model == self.base_name:
            return BASE
        return model if model in self.owner else None

    def out_model(self, adapter: str) -> str:
        return self.base_name if adapter == BASE else adapter

    async def handle_gen(self, request: web.Request):
        body = await request.json()
        adapter = self.adapter_of(body.get("model", ""))
        if adapter is None:
            return web.json_response({"error": {"message": f"model {body.get('model')!r} not served"}}, status=404)
        b = self.owner[adapter]
        p = Pending(adapter)
        b.queue.append(p)
        b.wake.set()
        try:
            await p.go
        except Exception as e:
            return web.json_response({"error": {"message": str(e)}}, status=503)
        try:
            body["model"] = self.served
            new = json.dumps({"model": self.out_model(adapter)}, separators=(",", ":"))[1:-1].encode()
            async with self.session.post(f"{b.url}{request.path}", json=body,
                                         timeout=aiohttp.ClientTimeout(total=None)) as r:
                if not body.get("stream"):
                    raw = self.served_re.sub(new.replace(b"\\", b"\\\\"), await r.read())
                    return web.Response(body=raw, status=r.status, content_type=r.content_type)
                resp = web.StreamResponse(status=r.status, headers={"Content-Type": r.headers.get("Content-Type",
                                                                                               "text/event-stream")})
                await resp.prepare(request)
                async for line in r.content:
                    await resp.write(self.served_re.sub(new.replace(b"\\", b"\\\\"), line))
                await resp.write_eof()
                return resp
        finally:
            b.inflight -= 1
            b.wake.set()

    async def handle_health(self, request):
        for b in self.backends:
            try:
                async with self.session.get(f"{b.url}/health", timeout=aiohttp.ClientTimeout(total=3)) as r:
                    if r.status != 200:
                        return web.Response(status=503)
            except Exception:
                return web.Response(status=503)
        return web.Response(text="ok")

    async def handle_models(self, request):
        ids = [self.base_name] + [n for n in self.cfg["adapters"]]
        return web.json_response({"object": "list", "data": [{"id": i, "object": "model"} for i in ids]})

    async def handle_metrics(self, request):
        async def one(b):
            try:
                async with self.session.get(f"{b.url}/metrics", timeout=aiohttp.ClientTimeout(total=5)) as r:
                    return await r.text()
            except Exception:
                return ""
        texts = await asyncio.gather(*[one(b) for b in self.backends])
        out, kv = [], []
        for b, t in zip(self.backends, texts):
            for ln in t.splitlines():
                if not ln or ln[0] == "#":
                    continue
                name, rest = re.match(r"^([^{\s]+)(.*)$", ln).groups()
                if name in ("vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"):
                    try:
                        kv.append(float(rest.rsplit(" ", 1)[1]))
                    except (ValueError, IndexError):
                        pass
                    continue
                if rest.startswith("{"):
                    out.append(f'{name}{{backend="{b.idx}",{rest[1:]}')
                else:
                    out.append(f'{name}{{backend="{b.idx}"}}{rest}')
        if kv:
            out.append(f"vllm:kv_cache_usage_perc {max(kv)}")
        q = sum(len(b.queue) for b in self.backends)
        out.append(f'vllm:num_requests_waiting{{backend="proxy"}} {q}')
        out.append(f"proxy:swaps_total {sum(len(b.swaps) for b in self.backends)}")
        out.append(f"proxy:swap_seconds_total {sum(s['s'] for b in self.backends for s in b.swaps)}")
        return web.Response(text="\n".join(out) + "\n")

    async def handle_stats(self, request):
        return web.json_response({"backends": [{"idx": b.idx, "url": b.url, "owned": len(b.owned), "active": b.active,
                                                "queue": len(b.queue), "inflight": b.inflight, "swapping": b.swapping, "swaps": b.swaps,
                                                "errors": b.errors} for b in self.backends]})

    async def start(self):
        self.session = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0))
        for b in self.backends:
            asyncio.ensure_future(b.dispatcher(self.session))
        app = web.Application(client_max_size=64 * 2**20)
        app.router.add_post("/v1/completions", self.handle_gen)
        app.router.add_post("/v1/chat/completions", self.handle_gen)
        app.router.add_get("/health", self.handle_health)
        app.router.add_get("/v1/models", self.handle_models)
        app.router.add_get("/metrics", self.handle_metrics)
        app.router.add_get("/proxy/stats", self.handle_stats)
        runner = web.AppRunner(app, access_log=None, handler_cancellation=True)  # client gone -> handler cancelled -> queued request dropped
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", self.cfg["port"])
        await site.start()
        return runner


def _healthy(url: str) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def launch_backends(cfg: dict) -> list[subprocess.Popen]:
    procs = []
    for i, (cmd, url) in enumerate(zip(cfg["backend_cmds"], cfg["backends"])):
        env = dict(os.environ)
        env.update(cfg.get("backend_env", {}))
        log = open(Path(cfg["log_dir"]) / f"server.b{i}.log", "x")
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=cfg.get("cwd"))
        procs.append(p)
        while True:
            if p.poll() is not None:
                raise SystemExit(f"backend {i} exited with {p.returncode} during startup")
            if _healthy(url):
                break
            if time.time() - t0 > cfg.get("startup_timeout", 1200):
                raise SystemExit(f"backend {i} not healthy after {cfg.get('startup_timeout', 1200)} s")
            time.sleep(1)
        print(f"backend {i} ready at {url} after {time.time() - t0:.1f} s", flush=True)
    return procs


def main(argv=None):
    cfg = json.loads(Path((argv or sys.argv[1:])[0]).read_text())
    procs = []

    def stop(*_):
        for p in procs:
            if p.poll() is None:
                p.send_signal(signal.SIGINT)
        for p in procs:
            try:
                p.wait(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
        os._exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        procs.extend(launch_backends(cfg))
    except SystemExit as e:
        print(f"launcher: {e}", flush=True)
        stop()
    proxy = Proxy(cfg)
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(proxy.start())
    print(f"proxy on :{cfg['port']}, {len(proxy.backends)} backends, {len(cfg['adapters'])} adapters", flush=True)

    async def watch():
        while True:
            for i, p in enumerate(procs):
                if p.poll() is not None:
                    print(f"backend {i} exited with {p.returncode}; stopping", flush=True)
                    stop()
            await asyncio.sleep(1)
    loop.run_until_complete(watch())


if __name__ == "__main__":
    main()
