"""Toy engine: a CPU stand-in that really applies adapters, for tests of the canary check without a GPU.

A small numpy "model" reads the adapter files of a bench/catalog.py catalog from disk and adds
alpha / r * B A to every targeted module, so its next-token log-probabilities depend on the adapter's
weights the way a real engine's do. The HTTP app speaks the part of the OpenAI completions API the load
generator uses, keeps a host cache of loaded adapters (LRU, `max_cpu_loras`), records load and evict
events, and can be told to misbehave:

    bug="base"   every request is answered by the base model (a bare adapter name on SGLang 0.5.23)
    bug="swap"   adapter i is answered with the weights of the next adapter
    bug="stale"  an adapter is read from disk once and never again (a rewrite is not picked up)
    bug="short"  every 5th request stops one token early

It is not a performance model. Numbers measured against it say nothing about an engine.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from aiohttp import web

from ..canary import log_softmax, top_k
from ..catalog import ALL_LINEAR, WEIGHTS, from_bf16, read_safetensors, shapes_from_config, to_bf16

TOY_CONFIG = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4,
              "num_key_value_heads": 2, "head_dim": 16}
TOY_VOCAB = 2048
TOY_LOGIT_SCALE = 4.0          # logits = unemb @ (hidden / its rms): a token can lead by tens of nats, as on the real model
TOY_CANARY_GAIN = 16.0         # the toy's hidden state has rms about 1 (Qwen3-1.7B: about 100), so a smaller column
TOY_MIN_LEAD = 30.0            # the toy's pairs: 2,048 tokens of 64 values do not give thousands of pairs above 40 nats


class ToyModel:
    def __init__(self, config: dict = TOY_CONFIG, vocab_size: int = TOY_VOCAB, seed: int = 7):
        rng = np.random.default_rng(seed)
        self.d, self.v = config["hidden_size"], vocab_size
        self.shapes = shapes_from_config(config, ALL_LINEAR)
        self.emb = rng.standard_normal((vocab_size, self.d))
        self.unemb = TOY_LOGIT_SCALE * rng.standard_normal((vocab_size, self.d))
        self.q = {m: rng.standard_normal((fi, self.d)) / np.sqrt(self.d) for m, (fi, _) in self.shapes.items()}
        self.w = {m: rng.standard_normal((fo, fi)) / np.sqrt(fi) for m, (fi, fo) in self.shapes.items()}
        # o_proj and down_proj write straight into the hidden state, as in a transformer (the canary relies on it)
        self.p = {m: np.eye(self.d) if m.endswith(("o_proj", "down_proj")) else rng.standard_normal((self.d, fo)) / np.sqrt(fo)
                  for m, (_, fo) in self.shapes.items()}

    def logprobs(self, ids, adapter: dict | None = None, precision: str = "fp32") -> np.ndarray:
        """adapter: {"tensors": {PEFT name: array}, "scale": alpha / r} or None for the base model.
        precision "bf16" rounds the hidden state to bfloat16 after every module, as a bf16 engine would."""
        ids = np.asarray(ids, dtype=np.int64) % self.v
        wts = 1.0 + np.arange(len(ids)) / len(ids)
        h = (self.emb[ids] * wts[:, None]).sum(0)
        h /= np.sqrt((h * h).mean())
        for m in self.shapes:
            x = self.q[m] @ h
            y = 0.2 * np.tanh(self.w[m] @ x)
            if adapter is not None:
                a = adapter["tensors"].get(f"base_model.model.{m}.lora_A.weight")
                if a is not None:
                    y = y + adapter["scale"] * (adapter["tensors"][f"base_model.model.{m}.lora_B.weight"] @ (a @ x))
            h = h + self.p[m] @ y
            if precision == "bf16":
                h = from_bf16(to_bf16(h.astype(np.float32))).astype(np.float64)
        return log_softmax(self.unemb @ (h / np.sqrt((h * h).mean())))


def toy_canary(model: "ToyModel | None" = None) -> dict:
    """The keyword arguments bench.catalog.generate needs for a catalog of the toy model."""
    return {"unembed": (model or ToyModel()).unemb, "canary_gain": TOY_CANARY_GAIN, "canary_min_lead": TOY_MIN_LEAD}


def read_adapter(path: Path) -> dict:
    cfg = json.loads((Path(path) / "adapter_config.json").read_text())
    return {"tensors": read_safetensors(Path(path) / WEIGHTS), "scale": cfg["lora_alpha"] / cfg["r"]}


def reference_scorer(model: ToyModel, catalog_dir: Path):
    """score(name, prompt ids, precision) for bench.canary.build_table: reads the adapter from disk."""
    def score(name, ids, precision):
        return model.logprobs(ids, read_adapter(Path(catalog_dir) / name) if name is not None else None, precision)
    return score


class ToyEngine:
    def __init__(self, model: ToyModel | None = None, max_cpu_loras: int = 8, bug: str | None = None,
                 resolver_dir: Path | None = None, ttft: float = 0.0, itl: float = 0.0):
        self.model = model or ToyModel()
        self.max_cpu_loras, self.bug, self.resolver_dir = max_cpu_loras, bug, resolver_dir
        self.ttft, self.itl = ttft, itl
        self.paths: dict[str, Path] = {}
        self.cache: OrderedDict[str, dict] = OrderedDict()
        self.forever: dict[str, dict] = {}
        self.events: list[dict] = []
        self.n = 0

    def register(self, name: str, path) -> None:
        self.paths[name] = Path(path)

    def _weights(self, name: str) -> dict | None:
        if self.bug == "base":
            return None
        if self.bug == "swap":
            names = sorted(self.paths)
            name = names[(names.index(name) + 1) % len(names)]
        if self.bug == "stale" and name in self.forever:
            return self.forever[name]
        if name in self.cache:
            self.cache.move_to_end(name)
            return self.cache[name]
        self.cache[name] = self.forever[name] = read_adapter(self.paths[name])
        self.events.append({"t": time.time(), "event": "load", "adapter": name})
        while len(self.cache) > self.max_cpu_loras:
            old, _ = self.cache.popitem(last=False)
            self.events.append({"t": time.time(), "event": "evict", "adapter": old})
        return self.cache[name]

    def log_lines(self) -> list[str]:
        """The events as server-log lines (the format bench/p0.py's default patterns read)."""
        return [f"{time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(e['t']))},{int(e['t'] % 1 * 1000):03d} INFO toy: "
                f"{'Loaded new LoRA adapter' if e['event'] == 'load' else 'Evicted LoRA adapter'}: name '{e['adapter']}'"
                for e in self.events]

    def app(self) -> web.Application:
        async def completions(req: web.Request):
            body = await req.json()
            self.n += 1
            name = body.get("model")
            if name not in self.paths and name != "base":
                if self.resolver_dir is not None and (self.resolver_dir / name / WEIGHTS).exists():
                    self.register(name, self.resolver_dir / name)
                else:
                    return web.json_response({"error": f"model {name!r} does not exist"}, status=404)
            L = int(body.get("max_tokens", 16))
            n_out = L - 1 if self.bug == "short" and self.n % 5 == 0 else L
            n_in = len(body["prompt"])
            lp = self.model.logprobs(body["prompt"], None if name == "base" else self._weights(name), "bf16")
            resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            await asyncio.sleep(self.ttft)
            for i in range(1, n_out + 1):
                choice = {"index": 0, "text": " t", "finish_reason": None if i < n_out else "length"}
                if i == 1 and body.get("logprobs"):
                    choice["logprobs"] = {"top_logprobs": [{f"token_id:{t}": v for t, v in
                                                            top_k(lp, int(body["logprobs"])).items()}]}
                chunk = {"id": "x", "object": "text_completion", "model": name, "choices": [choice],
                         "usage": {"prompt_tokens": n_in, "completion_tokens": i, "total_tokens": n_in + i}}
                await resp.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                if i < n_out and self.itl:
                    await asyncio.sleep(self.itl)
            final = {"id": "x", "object": "text_completion", "model": name, "choices": [],
                     "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}}
            await resp.write(b"data: " + json.dumps(final).encode() + b"\n\ndata: [DONE]\n\n")
            await resp.write_eof()
            return resp

        async def load(req: web.Request):
            b = await req.json()
            self.register(b["lora_name"], b["lora_path"])
            return web.json_response({"ok": True})

        async def ok(_):
            return web.json_response({"data": [{"id": n} for n in ["base", *self.paths]]})

        app = web.Application(client_max_size=64 * 2**20)
        app.router.add_post("/v1/completions", completions)
        app.router.add_post("/v1/load_lora_adapter", load)
        app.router.add_get("/health", ok)
        app.router.add_get("/v1/models", ok)
        return app


class ToyDriver:
    """The toy engine behind bench.p0run's Driver interface: serves on a free local port from a background
    thread, a fresh ToyEngine per start (so every start is a cold engine)."""

    def __new__(cls, *a, **kw):
        from ..p0run import Driver

        class _ToyDriver(Driver):
            name, send_lag_gate, lead_s = "toy", "record", 0.15

            def __init__(self, model: ToyModel | None = None, expose_events: bool = True, **engine_kw):
                self.model, self.expose_events, self.engine_kw = model or ToyModel(), expose_events, engine_kw
                self.engine, self.starts = None, 0

            def start(self, cell, adapters):
                import threading
                self.engine = ToyEngine(self.model, max_cpu_loras=cell["engine_config"]["max_cpu_loras"], **self.engine_kw)
                for n, p in adapters.items():
                    self.engine.register(n, p)
                self.starts += 1
                self._loop = asyncio.new_event_loop()
                ready = threading.Event()

                def serve():
                    asyncio.set_event_loop(self._loop)
                    self._runner = web.AppRunner(self.engine.app())
                    self._loop.run_until_complete(self._runner.setup())
                    site = web.TCPSite(self._runner, "127.0.0.1", 0)
                    self._loop.run_until_complete(site.start())
                    self.base_url = f"http://127.0.0.1:{self._runner.addresses[0][1]}"
                    ready.set()
                    self._loop.run_forever()
                self._thread = threading.Thread(target=serve, daemon=True)
                self._thread.start()
                if not ready.wait(10):
                    raise RuntimeError("toy engine did not start")

            def stop(self):
                if self.engine is None or not getattr(self, "_thread", None):
                    return
                asyncio.run_coroutine_threadsafe(self._runner.cleanup(), self._loop).result(10)
                self._loop.call_soon_threadsafe(self._loop.stop)
                self._thread.join(10)

            def model_field(self, adapter):
                return adapter or "base"

            def log_lines(self):
                return self.engine.log_lines() if self.expose_events and self.engine else []

            def describe(self):
                return {"engine": "toy", "version": "0", "cmd": ["toy"], "registration": "load_api (lazy: read on first request)",
                        "prefix_cache": "none", "max_cpu_loras": self.engine.max_cpu_loras}
        return _ToyDriver(*a, **kw)
