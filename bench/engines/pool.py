"""Merged-weights baselines on vLLM (docs/BASELINES.md):

* "merged" (B2, S-LoRA's "vLLM-packed"): k copies of the model, each a separate vLLM process with
  gpu_memory_utilization = budget / k, each serving merged weights (W + BA) of one adapter at a time.
  k = cfg.copies, or as many as fit the budget (each copy must hold the weights, the runtime overhead and
  a minimum KV cache), capped at the catalog size. With catalog size <= k nothing is ever swapped; with
  more adapters than copies each copy swaps among the adapters it owns (dLoRA's replicated baseline).
* "swap" (B4): k = 1; one model, swapped in place (vLLM reload_weights) whenever the next request in FCFS
  order needs another adapter.

Both run behind bench/engines/swap_proxy.py (launcher + router) on cfg.port, so the load generator,
scraper, guard and checks see one OpenAI endpoint. Equal total memory with the other baselines (C30):
every configuration gets the same total gpu_memory_utilization budget (memory arm equal_knob).
"""

from __future__ import annotations

import time

import json
from pathlib import Path

from .base import REPO, EngineError, http
from .kvbytes import kv_bytes_per_token
from .vllm import VLLMEngine

BENCH_PY = REPO / ".venv-bench" / "bin" / "python"
RUNTIME_OVERHEAD_GIB = 1.3      # CUDA context + graphs + activations per vLLM process (stage 0: ~1.1-1.4 GiB)


def weights_gib(model_dir: Path) -> float:
    return sum(f.stat().st_size for f in Path(model_dir).glob("*.safetensors")) / 2**30


def copies_that_fit(budget_gib: float, w_gib: float, min_kv_tokens: int, kv_bytes: int, n_adapters: int) -> int:
    need = w_gib + RUNTIME_OVERHEAD_GIB + min_kv_tokens * kv_bytes / 2**30
    return max(1, min(int(budget_gib // need), max(1, n_adapters)))


class PoolEngine(VLLMEngine):
    def __init__(self, cfg, run_dir):
        super().__init__(cfg, run_dir)
        if cfg.memory_arm != "equal_knob":
            raise EngineError(f"{cfg.baseline}: only the equal_knob memory arm is defined (C30)")
        if not cfg.merged_dir or not cfg.catalog:
            raise EngineError(f"{cfg.baseline}: needs merged_dir and catalog (scripts/make_merged.py)")
        self.mdir = Path(cfg.merged_dir)
        if not self.mdir.is_absolute():
            self.mdir = REPO / self.mdir
        missing = [a for a in cfg.catalog if not (self.mdir / a / "merged.safetensors").exists()]
        if missing or not (self.mdir / "__base__" / "merged.safetensors").exists():
            raise EngineError(f"merged checkpoints missing for {len(missing)} adapters (first: {missing[:3]}); "
                              f"run scripts/make_merged.py")
        self.backend_urls: list[str] = []
        self.attempt = 0

    def n_copies(self) -> int:
        c = self.cfg
        if c.baseline == "swap":
            return 1
        if c.copies:
            return c.copies
        w = weights_gib(self.mdir / "__base__")          # stat() follows the shared.safetensors symlink
        min_kv = 4 * c.max_model_len
        return copies_that_fit(c.gpu_budget_gib, w, min_kv, kv_bytes_per_token(c.model, c.dtype), len(c.catalog))

    def build_cmd(self, mem: dict) -> list[str]:
        c = self.cfg
        k = self.n_copies()
        util = self.util_for(c.gpu_budget_gib / k, mem)
        self.backend_urls = [f"http://127.0.0.1:{c.port + 10 + i}" for i in range(k)]
        cmds = [[str(self.python), "-m", "vllm.entrypoints.openai.api_server",
                 *self.common_args(util, c.port + 10 + i, lora=False), "--served-model-name", c.model,
                 *c.extra_args] for i in range(k)]
        # start every copy from the unmodified base split the same way as the merged checkpoints
        for cmd in cmds:
            cmd[cmd.index("--model") + 1] = str(self.mdir / "__base__")
        weights = {a: str(self.mdir / a) for a in c.catalog}
        weights["__base__"] = str(self.mdir / "__base__")
        pcfg = {"port": c.port, "base_name": c.model, "served_name": c.model, "adapters": list(c.catalog),
                "backends": self.backend_urls, "backend_cmds": cmds, "weights": weights, "swap_mode": "reload_weights",
                "backend_env": {"VLLM_SERVER_DEV_MODE": "1", **c.extra_env}, "log_dir": str(self.run_dir),
                "cwd": str(REPO)}
        path = self.run_dir / f"pool_config.{self.attempt}.json"
        self.attempt += 1
        path.write_text(json.dumps(pcfg, indent=1))
        self.info["mapped_knobs"] = {"copies": k, "gpu_memory_utilization_per_copy": round(util, 4),
                                     "gpu_memory_utilization_total": round(util * k, 4)}
        self.info["baseline"] = c.baseline
        self.info["pool_config"] = str(path)
        return [str(BENCH_PY), "-m", "bench.engines.swap_proxy", str(path)]

    def build_env(self) -> dict:
        env = super().build_env()
        env["VLLM_SERVER_DEV_MODE"] = "1"
        return env

    def model_field(self, adapter: str | None) -> str:
        return adapter if adapter else self.cfg.model

    def _load_adapter(self, name: str, path: str):
        ok = (self.mdir / name / "merged.safetensors").exists()
        return (200, "merged checkpoint present") if ok else (404, f"no merged checkpoint for {name}")

    def kv_cache_info(self) -> dict:
        per = [self.kv_from(u) for u in self.backend_urls]
        tokens = sum(p["kv_tokens"] for p in per)
        return {"source": "sum over copies of /metrics vllm:cache_config_info", "copies": len(per), "kv_tokens": tokens,
                "kv_gib": round(sum(p["kv_gib"] for p in per), 3), "per_copy": per}

    def probe_stats(self) -> dict | None:
        status, raw = http("GET", f"{self.base_url}/proxy/stats", timeout=10)
        if status != 200:
            return {"error": f"HTTP {status}"}
        st = json.loads(raw)
        swaps = [s for b in st["backends"] for s in b["swaps"]]
        return {"swaps": len(swaps), "swap_s_total": round(sum(s["s"] for s in swaps), 3),
                "swap_s": [s["s"] for s in swaps], "errors": [e for b in st["backends"] for e in b["errors"]],
                "active": [b["active"] for b in st["backends"]]}

    def wait_quiet(self, timeout_s: float = 120.0) -> float:
        """Block until every copy has an empty queue, nothing in flight and no swap running, so the guard's
        post-probe idle window sees an idle engine (not a reload still finishing). Returns seconds waited."""
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            status, raw = http("GET", f"{self.base_url}/proxy/stats", timeout=10)
            if status == 200:
                st = json.loads(raw)["backends"]
                if all(b["queue"] == 0 and b["inflight"] <= 0 and not b.get("swapping") for b in st):
                    return round(time.time() - t0, 2)
            time.sleep(0.5)
        return round(time.time() - t0, 2)

    def measure_swap_transient(self, period_s: float = 0.05) -> dict:
        """C38: force swaps on every copy (adapters a, b, a, b owned by that copy, 1 token each) while sampling
        GPU memory; the transient = peak during the swaps - level before them. reload_weights stages weights
        on the GPU and releases them afterwards, so this peak is ours and recurs on every swap."""
        import threading
        from .. import guard as G
        k = self.n_copies()
        cat = list(self.cfg.catalog)
        per = [[n for j, n in enumerate(cat) if j % k == i][:2] for i in range(k)]
        samples, stop = [], threading.Event()

        def sample():
            while not stop.is_set():
                samples.append(G.gpu_sample()["used_mib"])
                time.sleep(period_s)
        before = [G.gpu_sample()["used_mib"] for _ in range(5)]
        th = threading.Thread(target=sample, daemon=True)
        th.start()
        t0, n_req = time.time(), 0
        try:
            for owned in per:
                if not owned:      # a copy that owns one adapter still loads it once (base -> a): measure that
                    continue
                for name in owned + owned:
                    code, body = http("POST", f"{self.base_url}/v1/completions",
                                      {"model": name, "prompt": "hello", "max_tokens": 1, "temperature": 0}, timeout=300)
                    if code != 200:
                        raise EngineError(f"swap-transient request to {name}: HTTP {code}: {body[:200]}")
                    n_req += 1
        finally:
            time.sleep(0.5)
            stop.set()
            th.join(timeout=5)
        base = max(before)
        peak = max(samples) if samples else base
        # Swaps were forced one copy at a time; in a probe all k copies can reload at once (seen 2026-11-26:
        # 1340 MiB = 2 x 666 with k = 2), so the allowance is k x the single-copy transient.
        per_copy = max(0, peak - base)
        out = {"before_mib": base, "peak_mib": peak, "per_copy_transient_mib": per_copy, "copies": k,
               "transient_mib": per_copy * k, "requests": n_req,
               "seconds": round(time.time() - t0, 2), "n_samples": len(samples)}
        self.info["swap_transient"] = out
        return out
