"""SGLang 0.5.23 engine adapter."""

from __future__ import annotations

import json
from pathlib import Path

from .base import REPO, Engine, EngineError, http, venv_purelib
from .kvbytes import kv_bytes_per_token


def make_cuda_home(python: Path) -> Path:
    """In-repo CUDA_HOME with the standard toolkit layout, symlinked from the venv's pip
    nvidia/cu13 wheels. SGLang's JIT builders (FlashInfer, sgl-kernel, DeepGEMM) hardcode
    -L$CUDA_HOME/lib64[/stubs] -lcudart -lcuda; the wheels use lib/, ship only
    libcudart.so.13, and on WSL libcuda.so lives in /usr/lib/wsl/lib. (SMOKE.md, Problems 3-5)"""
    cu = venv_purelib(python) / "nvidia" / "cu13"
    if not (cu / "bin" / "nvcc").exists():
        raise EngineError(f"no nvcc under {cu}; install cuda-toolkit[nvcc] matching torch's CUDA")
    home = REPO / ".cache" / f"cuda-home-{python.parent.parent.name}"
    (home / "lib64" / "stubs").mkdir(parents=True, exist_ok=True)
    links = {home / d: cu / d for d in ("bin", "include", "nvvm") if (cu / d).exists()}
    for lib in (cu / "lib").iterdir():
        links[home / "lib64" / lib.name] = lib
    links[home / "lib64" / "libcudart.so"] = cu / "lib" / "libcudart.so.13"
    for cand in (Path("/usr/lib/wsl/lib/libcuda.so"), Path("/usr/lib/x86_64-linux-gnu/libcuda.so")):
        if cand.exists():
            links[home / "lib64" / "stubs" / "libcuda.so"] = cand
            break
    for dst, src in links.items():
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
    return home


class SGLangEngine(Engine):
    name = "sglang"
    venv = ".venv-sglang"

    def build_cmd(self, mem: dict) -> list[str]:
        c = self.cfg
        # SGLang keeps free_at_launch * (1 - f) as headroom and sizes the KV pool after graph
        # capture, so its total footprint is ~ free_at_launch * f.
        if c.memory_arm == "equal_knob":
            frac = c.gpu_budget_gib * 1024 / mem["total"]      # same fraction value as vLLM's knob
        else:
            frac = self.effective_budget_gib() * 1024 / mem["free"]
        if not 0.05 < frac < 0.95:
            raise EngineError(f"budget {c.gpu_budget_gib} GiB vs free {mem['free']} MiB gives fraction {frac:.3f}")
        self.info["mapped_knobs"] = {"mem_fraction_static": round(frac, 4)}
        cmd = [str(self.python), "-m", "sglang.launch_server",
               "--model-path", c.model, "--port", str(c.port), "--dtype", c.dtype, "--random-seed", str(c.seed),
               "--max-running-requests", str(c.max_batch_size), "--context-length", str(c.max_model_len),
               "--chunked-prefill-size", str(c.max_batched_tokens), "--max-prefill-tokens", str(c.max_batched_tokens),
               "--cuda-graph-max-bs-decode", str(c.max_batch_size),
               "--mem-fraction-static", f"{frac:.4f}",
               "--disable-radix-cache",
               "--enable-lora", "--max-loras-per-batch", str(c.max_loras), "--max-loaded-loras", str(c.max_cpu_loras),
               "--max-lora-rank", str(c.max_lora_rank), "--lora-target-modules", *c.lora_target_modules,
               "--enable-metrics"]
        if c.memory_arm == "equal_kv":
            if not c.kv_tokens:
                raise EngineError("equal_kv needs kv_tokens")
            cmd += ["--max-total-tokens", str(c.kv_tokens)]
            self.info["mapped_knobs"]["max_total_tokens"] = c.kv_tokens
        if c.deterministic:
            cmd.append("--enable-deterministic-inference")
        return cmd + list(c.extra_args)

    def build_env(self) -> dict:
        env = super().build_env()
        if "CUDA_HOME" not in env:
            home = make_cuda_home(self.python)
            env["CUDA_HOME"] = str(home)
            env["PATH"] = f"{home / 'bin'}:{env['PATH']}"
        return env

    def model_field(self, adapter: str | None) -> str:
        # A bare adapter name is silently served by the base model (SMOKE.md, Problem 9).
        return f"{self.cfg.model}:{adapter}" if adapter else self.cfg.model

    def _load_adapter(self, name: str, path: str):
        return http("POST", f"{self.base_url}/load_lora_adapter", {"lora_name": name, "lora_path": path}, timeout=300)

    def response_model(self, adapter: str | None) -> str:
        return f"{self.cfg.model}:{adapter}" if adapter else self.cfg.model

    def kv_cache_info(self) -> dict:
        status, raw = http("GET", f"{self.base_url}/get_server_info", timeout=10)
        if status != 200:
            raise EngineError(f"/get_server_info HTTP {status}")
        info = json.loads(raw)

        def find(d, key):
            if isinstance(d, dict):
                if key in d:
                    return d[key]
                for v in d.values():
                    r = find(v, key)
                    if r is not None:
                        return r
            if isinstance(d, list):
                for v in d:
                    r = find(v, key)
                    if r is not None:
                        return r
            return None

        tokens = find(info, "max_total_num_tokens")
        if tokens is None:
            raise EngineError("max_total_num_tokens not in /get_server_info")
        return {"source": "/get_server_info max_total_num_tokens", "kv_tokens": int(tokens),
                "kv_gib": round(int(tokens) * kv_bytes_per_token(self.cfg.model, self.cfg.dtype) / 2**30, 3)}
