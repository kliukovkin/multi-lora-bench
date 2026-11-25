#!/usr/bin/env python3
"""Stage-1 preflight: fail fast before paid hours are spent (Task 4, item 2).

Checks: NVIDIA driver and CUDA-13 compatibility, GPU memory, disk space for models + adapter catalogs,
RAM, gcc, env.sh caches, HF token and model access (gated models), ports, guard baseline (idle GPU memory
and utilization with nothing of ours running). Exit 1 on any FAIL.
"""

import argparse
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
res = []


def check(name, ok, detail, fatal=True):
    res.append((name, ok, detail, fatal))
    print(f"[{'PASS' if ok else ('FAIL' if fatal else 'WARN')}] {name}: {detail}", flush=True)


def gib_free(path):
    return shutil.disk_usage(path).free / 2**30


def adapter_bytes(model, rank):
    from transformers import AutoConfig
    c = AutoConfig.from_pretrained(model)
    h, i, L = c.hidden_size, c.intermediate_size, c.num_hidden_layers
    hd = getattr(c, "head_dim", None) or h // c.num_attention_heads
    q, kv = c.num_attention_heads * hd, c.num_key_value_heads * hd
    per_layer = (h + q) + (h + kv) * 2 + (q + h) + 2 * (h + i) + (i + h)
    return per_layer * rank * L * 4   # float32 A+B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["Qwen/Qwen3-8B"])
    ap.add_argument("--catalog-size", type=int, default=128)
    ap.add_argument("--allow-missing-gated", action="store_true")
    ap.add_argument("--check-access", help="only check HF access to this model; exit 0/1")
    ap.add_argument("--min-driver", default="580.65")
    a = ap.parse_args()
    if a.check_access:
        try:
            from huggingface_hub import model_info
            model_info(a.check_access, token=os.environ.get("HF_TOKEN"))
            sys.exit(0)
        except Exception:
            sys.exit(1)

    out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True)
    if out.returncode:
        check("nvidia-smi", False, "not available")
    else:
        name, drv, tot, used, util = [x.strip() for x in out.stdout.splitlines()[0].split(",")]
        check("driver", tuple(map(int, drv.split(".")[:2])) >= tuple(map(int, a.min_driver.split(".")[:2])),
              f"{drv} (CUDA 13.2 wheels need >= {a.min_driver})")
        check("gpu memory", int(tot) >= 40000, f"{name} {int(tot) / 1024:.1f} GiB")
        # guard baseline: nothing of ours runs during preflight
        from bench.guard import GuardThresholds, calibrate
        th = GuardThresholds(calibration_s=15)
        c = calibrate(th)
        check("guard baseline", not c["tripped"], f"idle {c['used_min_mib']}-{c['used_max_mib']} MiB, swing {c['swing_mib']}, "
              f"util max {c['util_pct_max']}% {c['reasons'] or ''}")
    need = 0.0
    for m in a.models:
        try:
            need += 17 + a.catalog_size * sum(adapter_bytes(m, r) for r in (8, 16, 32, 64)) / 2**30 \
                + a.catalog_size * (0.12 * adapter_bytes(m, 8) + 0.42 * adapter_bytes(m, 16) + 0.21 * adapter_bytes(m, 32)
                                    + 0.20 * adapter_bytes(m, 64) + 0.05 * adapter_bytes(m, 128)) / 2**30
        except Exception as e:
            check(f"config {m}", False, f"{type(e).__name__}: {e}", fatal=not a.allow_missing_gated)
    free = gib_free(REPO)
    check("disk", free >= need + 60, f"{free:.0f} GiB free; need ~{need:.0f} GiB (models + 5 catalogs each) + 60 GiB venvs/caches")
    mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    check("RAM", mem >= 64, f"{mem:.0f} GiB (host LoRA caches: 128 adapters x up to ~0.7 GiB bf16 at r128)", fatal=mem < 48)
    check("gcc", shutil.which("gcc") is not None, "needed for Triton/FlashInfer JIT")
    bad = [k for k in ("HF_HOME", "UV_CACHE_DIR", "SGLANG_CACHE_DIR", "SGLANG_JIT_CACHE_DIR") if not os.environ.get(k, "").startswith(str(REPO))]
    check("env.sh", not bad, "sourced" if not bad else f"not sourced: {bad}")
    tok = os.environ.get("HF_TOKEN")
    try:
        from huggingface_hub import model_info, whoami
        if tok:
            whoami(token=tok)
        check("HF token", bool(tok), "valid" if tok else "HF_TOKEN not set", fatal=False)
        for m in a.models:
            try:
                model_info(m, token=tok)
                check(f"access {m}", True, "ok")
            except Exception as e:
                check(f"access {m}", False, f"{type(e).__name__} (gated? accept the license on the account)",
                      fatal=not a.allow_missing_gated)
    except Exception as e:
        check("HF token", False, f"{type(e).__name__}: {e}", fatal=False)
    for port in (8000, 8100):
        s = socket.socket()
        ok = s.connect_ex(("127.0.0.1", port)) != 0
        s.close()
        check(f"port {port}", ok, "free" if ok else "in use")
    fails = [r for r in res if not r[1] and r[3]]
    print(f"preflight: {len(fails)} FAIL, {sum(1 for r in res if not r[1] and not r[3])} WARN")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
