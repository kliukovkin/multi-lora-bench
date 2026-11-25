#!/usr/bin/env python3
"""Stage-0 smoke test: launch an engine, register LoRA adapters at runtime,
compare base vs adapter completions, measure GPU memory, shut down cleanly.

Stdlib only, so it runs from either venv. Run with the engine's venv python:
    .venv-vllm/bin/python scripts/smoke_test.py --engine vllm
    .venv-sglang/bin/python scripts/smoke_test.py --engine sglang
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import sysconfig
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PROMPT = "The three most important ideas in distributed systems are"
SEED = 1234


def make_cuda_home() -> Path:
    """Build an in-repo CUDA_HOME with the standard toolkit layout out of the pip
    nvidia/cu13 wheels in the current venv.

    JIT builders hardcode `-L$CUDA_HOME/lib64 [-L$CUDA_HOME/lib64/stubs] -lcudart [-lcuda]`,
    but the wheels use lib/ and ship only the versioned libcudart.so.13, and on WSL
    libcuda.so lives in /usr/lib/wsl/lib. Everything here is a symlink.
    """
    cu = Path(sysconfig.get_paths()["purelib"]) / "nvidia" / "cu13"
    if not (cu / "bin" / "nvcc").exists():
        raise RuntimeError(f"no nvcc under {cu}; install cuda-toolkit[nvcc] matching torch's CUDA")
    home = REPO / ".cache" / f"cuda-home-{Path(sys.prefix).name}"
    (home / "lib64" / "stubs").mkdir(parents=True, exist_ok=True)
    links = {home / d: cu / d for d in ("bin", "include", "nvvm") if (cu / d).exists()}
    for lib in (cu / "lib").iterdir():
        links[home / "lib64" / lib.name] = lib
    links[home / "lib64" / "libcudart.so"] = cu / "lib" / "libcudart.so.13"
    libcuda = next((p for p in (Path("/usr/lib/wsl/lib/libcuda.so"), Path("/usr/lib/x86_64-linux-gnu/libcuda.so"))
                    if p.exists()), None)
    if libcuda:
        links[home / "lib64" / "stubs" / "libcuda.so"] = libcuda
    for dst, src in links.items():
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src)
    return home


def gpu_used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
    return int(out.strip().splitlines()[0])


def http(method: str, url: str, body: dict | None = None, timeout: float = 120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            return r.status, raw
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def build_cmd(engine: str, model: str, port: int, max_loras: int, max_rank: int, targets: list[str]):
    py = sys.executable
    if engine == "vllm":
        return [py, "-m", "vllm.entrypoints.openai.api_server",
                "--model", model, "--port", str(port),
                "--enable-lora", "--max-loras", str(max_loras), "--max-lora-rank", str(max_rank),
                "--max-model-len", "4096", "--gpu-memory-utilization", "0.70",
                "--seed", str(SEED)]
    if engine == "sglang":
        return [py, "-m", "sglang.launch_server",
                "--model-path", model, "--port", str(port),
                "--enable-lora", "--max-loras-per-batch", str(max_loras),
                "--max-lora-rank", str(max_rank), "--lora-target-modules", *targets,
                "--context-length", "4096", "--mem-fraction-static", "0.70",
                "--random-seed", str(SEED)]
    raise ValueError(engine)


def load_adapter(engine: str, base: str, name: str, path: str):
    if engine == "vllm":
        return http("POST", f"{base}/v1/load_lora_adapter", {"lora_name": name, "lora_path": path})
    return http("POST", f"{base}/load_lora_adapter", {"lora_name": name, "lora_path": path})


def complete(base: str, model: str, max_tokens: int):
    status, raw = http("POST", f"{base}/v1/completions", {
        "model": model, "prompt": PROMPT, "max_tokens": max_tokens,
        "temperature": 0.0, "seed": SEED, "logprobs": 1,
    })
    if status != 200:
        raise RuntimeError(f"completion for {model!r} failed: HTTP {status}: {raw[:500]}")
    ch = json.loads(raw)["choices"][0]
    lp = (ch.get("logprobs") or {}).get("token_logprobs") or []
    return ch["text"], [x for x in lp if x is not None]


def max_lp_diff(a: list[float], b: list[float]) -> float:
    """Max |logprob delta| over the shared greedy prefix (tokens are identical there)."""
    n = min(len(a), len(b))
    return max((abs(x - y) for x, y in zip(a[:n], b[:n])), default=0.0)


def wait_ready(base: str, proc: subprocess.Popen, timeout: float):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.returncode}")
        try:
            status, _ = http("GET", f"{base}/v1/models", timeout=5)
            if status == 200:
                return time.time() - t0
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(2)
    raise TimeoutError(f"server not ready after {timeout}s")


def shutdown(proc: subprocess.Popen) -> str:
    if proc.poll() is not None:
        return f"already exited ({proc.returncode})"
    os.killpg(proc.pid, signal.SIGINT)
    for sig, wait in ((None, 60), (signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        if sig is not None:
            os.killpg(proc.pid, sig)
        try:
            proc.wait(timeout=wait)
            return f"exited {proc.returncode} after {'SIGINT' if sig is None else sig.name}"
        except subprocess.TimeoutExpired:
            continue
    return "did not exit even after SIGKILL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True, choices=["vllm", "sglang"])
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapters-dir", type=Path, default=REPO / "adapters")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--lp-threshold", type=float, default=0.02,
                    help="min max-|logprob delta| that counts as 'adapter applied' when text is identical")
    ap.add_argument("--ready-timeout", type=float, default=900)
    ap.add_argument("--extra-arg", action="append", default=[], help="extra server CLI arg (repeatable)")
    ap.add_argument("--tag", default="", help="suffix for logs/smoke-<engine><tag>.json and the server log")
    args = ap.parse_args()

    manifest = json.loads((args.adapters_dir / "manifest.json").read_text())
    names = manifest["adapters"]
    cmd = build_cmd(args.engine, args.model, args.port, len(names), manifest["rank"],
                    manifest["target_modules"]) + args.extra_arg
    env = dict(os.environ)
    # Equivalent of activating the venv: JIT paths shell out to venv tools (ninja).
    env["PATH"] = f"{Path(sys.executable).parent}:{env['PATH']}"
    if args.engine == "vllm":
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    if args.engine == "sglang" and "CUDA_HOME" not in env:
        # SGLang JIT-compiles kernels (FlashInfer, sgl-kernel JIT, DeepGEMM) and needs
        # a CUDA toolkit; there is none system-wide. See make_cuda_home().
        cuda_home = make_cuda_home()
        env["CUDA_HOME"] = str(cuda_home)
        env["PATH"] = f"{cuda_home / 'bin'}:{env['PATH']}"
    result_env = {k: env[k] for k in ("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "SGLANG_ENABLE_JIT_DEEPGEMM", "CUDA_HOME") if k in env}

    base = f"http://127.0.0.1:{args.port}"
    log_path = REPO / "logs" / f"server-{args.engine}{args.tag}.log"
    log_path.parent.mkdir(exist_ok=True)
    result = {"engine": args.engine, "env": result_env, "cmd": " ".join(cmd)}
    print("launch:", result["cmd"], flush=True)

    mem_idle = gpu_used_mib()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                                start_new_session=True, cwd=REPO)
        ok = False
        try:
            result["startup_s"] = round(wait_ready(base, proc, args.ready_timeout), 1)
            mem_ready = gpu_used_mib()
            print(f"ready in {result['startup_s']}s", flush=True)

            loads = {}
            for n in names:
                t0 = time.perf_counter()
                status, raw = load_adapter(args.engine, base, n, str((args.adapters_dir / n).resolve()))
                dt = time.perf_counter() - t0
                if status != 200:
                    raise RuntimeError(f"loading {n} failed: HTTP {status}: {raw[:500]}")
                loads[n] = round(dt * 1000, 1)
            result["adapter_load_ms"] = loads
            mem_loaded = gpu_used_mib()

            # Base x3: the first is a prefix-cache miss ("cold"), the rest hit the cache
            # ("warm"). Engines may take different kernel paths for the two cases.
            base_runs = [complete(base, args.model, args.max_tokens) for _ in range(3)]
            (cold_out, cold_lp), (base_out, base_lp), (base_again, base_again_lp) = base_runs
            # vLLM routes by adapter name; SGLang needs "<base>:<adapter>". A bare adapter
            # name on SGLang has no ':' and is silently served by the base model.
            route = (lambda n: n) if args.engine == "vllm" else (lambda n: f"{args.model}:{n}")
            res = {n: complete(base, route(n), args.max_tokens) for n in names}
            outs = {n: r[0] for n, r in res.items()}
            mem_after = gpu_used_mib()

            result["gpu_mib"] = {"idle_before_launch": mem_idle, "after_ready": mem_ready,
                                 "after_adapter_load": mem_loaded, "after_requests": mem_after,
                                 "engine_delta": mem_after - mem_idle}
            if not base_lp:
                raise RuntimeError("server returned no token logprobs")
            result["base_output"] = base_out
            result["base_output_cold"] = cold_out
            result["base_deterministic"] = base_out == base_again  # warm vs warm
            result["base_cold_equals_warm"] = cold_out == base_out
            result["base_lp_drift_warm_warm"] = round(max_lp_diff(base_lp, base_again_lp), 5)
            result["base_lp_drift_cold_warm"] = round(max_lp_diff(cold_lp, base_lp), 5)
            result["adapter_outputs"] = outs
            # Text alone is too weak: a mild random adapter can leave every greedy argmax
            # unchanged. Logprob deltas show whether the adapter was actually applied.
            # The threshold must clear every base-vs-base drift, cold/warm included.
            noise = max(result["base_lp_drift_warm_warm"], result["base_lp_drift_cold_warm"])
            thresh = max(3 * noise, args.lp_threshold)
            result["logprob_threshold"] = round(thresh, 5)
            result["adapter_text_differs"] = {n: o != base_out and o != cold_out for n, o in outs.items()}
            result["adapter_max_logprob_delta"] = {n: round(max_lp_diff(r[1], base_lp), 4) for n, r in res.items()}
            result["adapter_applied"] = {n: result["adapter_text_differs"][n] or result["adapter_max_logprob_delta"][n] > thresh
                                         for n in names}
            result["distinct_adapter_outputs"] = len(set(outs.values()))
            ok = result["base_deterministic"] and all(result["adapter_applied"].values())
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
        finally:
            result["shutdown"] = shutdown(proc)
            time.sleep(3)
            result["gpu_mib_after_shutdown"] = gpu_used_mib()

    result["pass"] = ok
    out = REPO / "logs" / f"smoke-{args.engine}{args.tag}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
