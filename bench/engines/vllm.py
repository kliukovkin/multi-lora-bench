"""vLLM 0.34 engine adapter."""

from __future__ import annotations

import re

from .base import Engine, EngineError, http
from .kvbytes import kv_bytes_per_token


class VLLMEngine(Engine):
    name = "vllm"
    venv = ".venv-vllm"

    def build_cmd(self, mem: dict) -> list[str]:
        c = self.cfg
        # vLLM: gpu_memory_utilization is a per-instance cap on *all* memory the instance uses.
        if c.memory_arm == "equal_knob":
            util = c.gpu_budget_gib * 1024 / mem["total"]
        else:
            util = self.effective_budget_gib() * 1024 / mem["total"]
        if not 0.05 < util < 0.95:
            raise EngineError(f"budget {c.gpu_budget_gib} GiB gives utilization {util:.3f}")
        if c.deterministic:
            raise EngineError("deterministic reference mode is only implemented for SGLang")
        self.info["mapped_knobs"] = {"gpu_memory_utilization": round(util, 4)}
        kv_args = []
        if c.memory_arm == "equal_kv":
            if not c.kv_tokens:
                raise EngineError("equal_kv needs kv_tokens")
            kv_bytes = c.kv_tokens * kv_bytes_per_token(c.model, c.dtype)
            kv_args = ["--kv-cache-memory-bytes", str(kv_bytes)]
            self.info["mapped_knobs"]["kv_cache_memory_bytes"] = kv_bytes
        return [str(self.python), "-m", "vllm.entrypoints.openai.api_server",
                "--model", c.model, "--port", str(c.port), "--dtype", c.dtype, "--seed", str(c.seed),
                "--max-num-seqs", str(c.max_batch_size), "--max-model-len", str(c.max_model_len),
                "--max-num-batched-tokens", str(c.max_batched_tokens),
                "--max-cudagraph-capture-size", str(c.max_batch_size),
                "--gpu-memory-utilization", f"{util:.4f}",
                "--no-enable-prefix-caching",
                "--enable-lora", "--max-loras", str(c.max_loras), "--max-cpu-loras", str(c.max_cpu_loras),
                "--max-lora-rank", str(c.max_lora_rank),
                *kv_args, *c.extra_args]

    def build_env(self) -> dict:
        env = super().build_env()
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
        return env

    def model_field(self, adapter: str | None) -> str:
        return adapter if adapter else self.cfg.model

    def _load_adapter(self, name: str, path: str):
        return http("POST", f"{self.base_url}/v1/load_lora_adapter", {"lora_name": name, "lora_path": path}, timeout=300)

    def response_model(self, adapter: str | None) -> str:
        return adapter if adapter else self.cfg.model

    def kv_cache_info(self) -> dict:
        status, raw = http("GET", f"{self.base_url}/metrics", timeout=10)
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
