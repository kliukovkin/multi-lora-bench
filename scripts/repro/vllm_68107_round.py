#!/usr/bin/env python3
"""Rounds of the vLLM #68107 reproduction (LoRA server dying when adapter generations mix with base-model
prompt logprobs). One server per round, in its own process group, always stopped at the end of the round.

    source env.sh
    .venv-bench/bin/python scripts/repro/vllm_68107_round.py --arm A1 --rounds 4
    .venv-bench/bin/python scripts/repro/vllm_68107_round.py --arm A2 --rounds 2 \
        --extra=--lora-target-modules --extra=q_proj ...
    .venv-bench/bin/python scripts/repro/vllm_68107_round.py --arm A3 --rounds 1 --gen-model base
    .venv-bench/bin/python scripts/repro/vllm_68107_round.py --arm B1 --rounds 2 --venv .venv-vllm-0.35

Results: results/<UTC ts>_vllm_repro-68107-<arm>/r<k>/round.json (+ client.json, server_tail.txt).
A round whose round.json exists is skipped, so the script can be stopped and run again.
Safety: before every start, refuse (exit 3, refused.jsonl) if nvidia-smi shows > --max-used-mib in use.
Time caps: server start <= --start-timeout s; load phase (client) <= --cap s, then the server is stopped.
The full server log stays in logs/68107/ (git-ignored); the results keep its last 100 lines and pattern counts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
CLIENT = Path.home() / "atlas" / "work" / "papers" / "upstream" / "repro-68107" / "client.py"
ADAPTER = REPO / "adapters" / "issue68107-r32"
PATTERNS = ["illegal memory access", "AssertionError", "EngineDeadError"]
LORA7 = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class Stop(Exception):
    pass


def _sig(signum, _frame):
    raise Stop(f"signal {signum}")


def gpu_used_mib() -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return max(int(x) for x in out.split())


def http_ok(url: str, timeout: float = 5) -> bool:
    try:
        return urllib.request.urlopen(url, timeout=timeout).status == 200
    except Exception:
        return False


def arm_dir(arm: str) -> Path:
    found = sorted((REPO / "results").glob(f"*_vllm_repro-68107-{arm}"))
    if found:
        return found[-1]
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    d = REPO / "results" / f"{ts}_vllm_repro-68107-{arm}"
    d.mkdir(parents=True)
    return d


def stop_server(p: subprocess.Popen) -> dict:
    info = {"exited_before_stop": p.poll() is not None, "returncode_before_stop": p.poll()}
    try:
        pg = os.getpgid(p.pid)
    except ProcessLookupError:
        pg = None
    if pg is not None:
        try:
            os.killpg(pg, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(pg, signal.SIGKILL)   # whatever is left of the group (engine core, workers)
        except ProcessLookupError:
            pass
    try:
        p.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    # give the driver time to release the memory before the next round's check
    t0 = time.time()
    while time.time() - t0 < 60 and gpu_used_mib() > 1000:
        time.sleep(2)
    info["gpu_used_mib_after_stop"] = gpu_used_mib()
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--rounds", type=int, required=True)
    ap.add_argument("--venv", default=".venv-vllm")
    ap.add_argument("--gen-model", default=None, help="client --gen-model (A3 control: base)")
    ap.add_argument("--extra", action="append", default=[], help="extra server flag (repeat; use --extra=--flag)")
    ap.add_argument("--seconds", type=float, default=240)
    ap.add_argument("--cap", type=float, default=300, help="hard cap on the load phase, s")
    ap.add_argument("--start-timeout", type=float, default=240)
    ap.add_argument("--max-used-mib", type=int, default=3000)
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the server (recorded in arm.json)")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, _sig)
    signal.signal(signal.SIGINT, _sig)

    if not (ADAPTER / "adapter_model.safetensors").exists():
        raise SystemExit("adapter missing: run scripts/repro/make_adapter_68107.py first")
    py = REPO / a.venv / "bin" / "python"
    ver = subprocess.run([str(py), "-c", "import vllm;print(vllm.__version__)"], capture_output=True,
                         text=True, check=True).stdout.strip().splitlines()[-1]
    d = arm_dir(a.arm)
    cmd = [str(REPO / a.venv / "bin" / "vllm"), "serve", "Qwen/Qwen3-1.7B", "--served-model-name", "base",
           "--port", str(a.port), "--max-model-len", "1536", "--max-num-seqs", "256", "--max-logprobs", "128",
           "--enable-prefix-caching", "--gpu-memory-utilization", "0.85", "--enable-lora", "--max-loras", "1",
           "--max-lora-rank", "32", "--lora-modules", f"a32={ADAPTER}", *a.extra]
    client = [str(REPO / ".venv-bench" / "bin" / "python"), str(CLIENT), "--port", str(a.port), "--base", "base",
              "--adapter", "a32", "--seconds", str(a.seconds)]
    if a.gen_model:
        client += ["--gen-model", a.gen_model]
    env = dict(os.environ)
    env["PATH"] = f"{REPO / a.venv / 'bin'}:{env['PATH']}"
    server_env = dict(kv.split("=", 1) for kv in a.env)
    env.update(server_env)   # as an activated venv: FlashInfer's JIT needs its ninja
    if a.venv != ".venv-vllm":
        from bench.engines.sglang import make_cuda_home   # same in-repo CUDA_HOME as the pinned vLLM venvs
        try:
            home = make_cuda_home(py)
            env["CUDA_HOME"] = str(home)
            env["PATH"] = f"{home / 'bin'}:{env['PATH']}"
        except Exception as e:  # noqa: BLE001
            print(f"no CUDA_HOME for {a.venv}: {e}", flush=True)
    arm_meta = {"arm": a.arm, "vllm": ver, "venv": a.venv, "server_cmd": cmd[1:], "client_cmd": client[1:],
                "server_env": server_env, "client_sha256": hashlib.sha256(CLIENT.read_bytes()).hexdigest(),
                "adapter": json.loads((ADAPTER / "make_info.json").read_text()), "model_note":
                "Qwen/Qwen3-1.7B from the local HF cache (the issue used Qwen3-1.7B-Base; not downloaded)",
                "caps": {"start_timeout_s": a.start_timeout, "load_cap_s": a.cap, "max_used_mib": a.max_used_mib}}
    (d / "arm.json").write_text(json.dumps(arm_meta, indent=1))
    logdir = REPO / "logs" / "68107"
    logdir.mkdir(parents=True, exist_ok=True)

    for k in range(1, a.rounds + 1):
        rd = d / f"r{k}"
        if (rd / "round.json").exists():
            print(f"{a.arm} r{k}: done, skipped", flush=True)
            continue
        rd.mkdir(exist_ok=True)
        used = gpu_used_mib()
        if used > a.max_used_mib:
            rec = {"arm": a.arm, "round": k, "refused": True, "gpu_used_mib": used,
                   "at": datetime.now(timezone.utc).isoformat()}
            with open(d / "refused.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(f"REFUSED: GPU has {used} MiB in use (> {a.max_used_mib})", flush=True)
            return 3
        if http_ok(f"http://127.0.0.1:{a.port}/health", 2):
            raise SystemExit(f"port {a.port} already serves something; not starting")
        log = logdir / f"{d.name}-r{k}.log"
        rec: dict = {"arm": a.arm, "round": k, "vllm": ver, "gpu_used_mib_before": used,
                     "started": datetime.now(timezone.utc).isoformat(), "server_log": str(log.relative_to(REPO))}
        t0 = time.time()
        p = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True)
        stop_info = None
        try:
            while time.time() - t0 < a.start_timeout:
                if p.poll() is not None or http_ok(f"http://127.0.0.1:{a.port}/v1/models"):
                    break
                time.sleep(2)
            rec["ready"] = p.poll() is None and http_ok(f"http://127.0.0.1:{a.port}/v1/models")
            rec["ready_s"] = round(time.time() - t0, 1)
            if rec["ready"]:
                t1 = time.time()
                try:
                    cp = subprocess.run(client + ["--out", str(rd / "client.json")], capture_output=True, text=True,
                                        timeout=a.cap)
                    rec["client_rc"] = cp.returncode
                    if cp.returncode:
                        rec["client_stderr_tail"] = cp.stderr[-2000:]
                except subprocess.TimeoutExpired:
                    rec["client_rc"] = "timeout"
                rec["load_s"] = round(time.time() - t1, 1)
                if (rd / "client.json").exists():
                    rec["client"] = json.loads((rd / "client.json").read_text())
                rec["server_alive_after_load"] = p.poll() is None
                rec["health_after_load"] = http_ok(f"http://127.0.0.1:{a.port}/health")
        finally:
            stop_info = stop_server(p)
        rec["stop"] = stop_info
        text = log.read_text(errors="replace")
        lines = text.splitlines()
        (rd / "server_tail.txt").write_text("\n".join(lines[-100:]) + "\n")
        rec["server_log_bytes"] = len(text.encode())
        rec["grep"] = {pat: sum(1 for ln in lines if pat in ln) for pat in PATTERNS}
        rec["grep_first"] = {pat: next((ln[:400] for ln in lines if pat in ln), None) for pat in PATTERNS}
        c = rec.get("client") or {}
        died = bool(rec.get("ready")) and (not rec.get("server_alive_after_load", True)
                                          or not rec.get("health_after_load", True)
                                          or rec["grep"]["EngineDeadError"] > 0)
        rec["engine_died"] = died
        rec["time_to_death_s"] = c.get("first_error_at_s") if died else None
        rec["symptom"] = next((pat for pat in PATTERNS if rec["grep"][pat]), None)
        rec["first_error_line"] = next((ln[:400] for ln in lines if "Error" in ln), None)
        rec["wall_s"] = round(time.time() - t0, 1)
        (rd / "round.json").write_text(json.dumps(rec, indent=1))
        print(json.dumps({k_: rec.get(k_) for k_ in ("arm", "round", "vllm", "ready", "ready_s", "engine_died",
                                                     "time_to_death_s", "symptom", "grep", "wall_s")}), flush=True)
        print("  client:", json.dumps({k_: c.get(k_) for k_ in ("gen_ok", "gen_failed", "score_ok", "score_failed",
                                                                 "first_error", "health_after")}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
