"""vLLM engine adapter: 0.34 (default venv) and pinned older releases (EngineConfig.engine_venv).

Baselines (docs/BASELINES.md): "native" = the multi-adapter LoRA path (--enable-lora); "base" = the bare
base model, no LoRA flags, every request served by the base model whatever adapter the workload names.
"merged" and "swap" are bench/engines/pool.py."""

from __future__ import annotations

import re

from .base import Engine, EngineError, http
from .kvbytes import kv_bytes_per_token


def _ver(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


class VLLMEngine(Engine):
    name = "vllm"
    venv = ".venv-vllm"

    @property
    def version(self) -> tuple:
        from .calib_cache import engine_version
        return _ver(engine_version(str(self.python), "vllm"))

    def util_for(self, budget_gib: float, mem: dict) -> float:
        util = budget_gib * 1024 / mem["total"]
        if not 0.05 < util < 0.95:
            raise EngineError(f"budget {budget_gib} GiB gives utilization {util:.3f}")
        return util

    def common_args(self, util: float, port: int, lora: bool) -> list[str]:
        """Server flags shared by every vLLM baseline, mapped to the flags of the installed release."""
        c = self.cfg
        v = self.version
        graph = (["--max-cudagraph-capture-size", str(c.max_batch_size)] if v >= (0, 11, 0)
                 else ["--cuda-graph-sizes", str(c.max_batch_size)])
        args = ["--model", c.model, "--port", str(port), "--dtype", c.dtype, "--seed", str(c.seed),
                "--max-num-seqs", str(c.max_batch_size), "--max-model-len", str(c.max_model_len),
                "--max-num-batched-tokens", str(c.max_batched_tokens), *graph,
                "--gpu-memory-utilization", f"{util:.4f}", "--no-enable-prefix-caching"]
        if lora:
            args += ["--enable-lora", "--max-loras", str(c.max_loras), "--max-cpu-loras", str(c.max_cpu_loras),
                     "--max-lora-rank", str(c.max_lora_rank)]
        return args

    def kv_args(self) -> list[str]:
        c = self.cfg
        if c.memory_arm != "equal_kv":
            return []
        if not c.kv_tokens:
            raise EngineError("equal_kv needs kv_tokens")
        if self.version >= (0, 11, 0):
            kv_bytes = c.kv_tokens * kv_bytes_per_token(c.model, c.dtype)
            self.info["mapped_knobs"]["kv_cache_memory_bytes"] = kv_bytes
            return ["--kv-cache-memory-bytes", str(kv_bytes)]
        # older releases: no byte knob; pin the block count (block_size 16 is the default there)
        if c.kv_tokens % 16:
            raise EngineError("equal_kv on vLLM < 0.11 needs kv_tokens divisible by 16")
        self.info["mapped_knobs"]["num_gpu_blocks_override"] = c.kv_tokens // 16
        return ["--num-gpu-blocks-override", str(c.kv_tokens // 16)]

    def build_cmd(self, mem: dict) -> list[str]:
        c = self.cfg
        if c.deterministic:
            raise EngineError("deterministic reference mode is only implemented for SGLang")
        # vLLM: gpu_memory_utilization is a per-instance cap on *all* memory the instance uses.
        util = self.util_for(c.gpu_budget_gib if c.memory_arm == "equal_knob" else self.effective_budget_gib(), mem)
        self.info["mapped_knobs"] = {"gpu_memory_utilization": round(util, 4)}
        self.info["baseline"] = c.baseline
        return [str(self.python), "-m", "vllm.entrypoints.openai.api_server",
                *self.common_args(util, c.port, lora=c.baseline == "native"), *self.kv_args(), *c.extra_args]

    def build_env(self) -> dict:
        env = super().build_env()
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
        # Pinned old releases only (C37): vLLM 0.29.0's V2 runner JIT-builds FlashInfer's sampler and needs nvcc.
        # Same in-repo CUDA_HOME as SGLang (symlinks to the venv's nvidia/cu13 wheel). The main 0.34.0 venv is
        # left exactly as before, so the pilot's native/merged/base/swap cells are unaffected.
        if self.cfg.engine_venv and "CUDA_HOME" not in env:
            from .sglang import make_cuda_home
            try:
                home = make_cuda_home(self.python)
            except EngineError:
                home = None      # no nvcc wheel in this venv (e.g. 0.9.0.1, cu128): leave unset
            if home is not None:
                env["CUDA_HOME"] = str(home)
                env["PATH"] = f"{home / 'bin'}:{env['PATH']}"
        return env

    def model_field(self, adapter: str | None) -> str:
        if self.cfg.baseline == "base":
            return self.cfg.model
        return adapter if adapter else self.cfg.model

    def _load_adapter(self, name: str, path: str):
        return http("POST", f"{self.base_url}/v1/load_lora_adapter", {"lora_name": name, "lora_path": path}, timeout=300)

    def response_model(self, adapter: str | None) -> str:
        return self.model_field(adapter)

    def kv_cache_info(self) -> dict:
        return self.kv_from(self.base_url)

    def kv_from(self, url: str) -> dict:
        status, raw = http("GET", f"{url}/metrics", timeout=10)
        if status != 200:
            raise EngineError(f"/metrics HTTP {status}")
        m = re.search(r"^vllm:cache_config_info\{([^}]*)\}", raw, re.M)
        if not m:
            raise EngineError("vllm:cache_config_info not found in /metrics")
        labels = dict(re.findall(r'(\w+)="([^"]*)"', m.group(1)))
        blocks, bs = int(labels["num_gpu_blocks"]), int(labels["block_size"])
        tokens = blocks * bs
        return {"source": "/metrics vllm:cache_config_info", "num_gpu_blocks": blocks, "block_size": bs,
                "kv_tokens": tokens,
                "kv_gib": round(tokens * kv_bytes_per_token(self.cfg.model, self.cfg.dtype) / 2**30, 3)}
