#!/usr/bin/env python3
"""Minimal repro: which tuned csgmv LoRA kernel configs does SGLang have for this GPU?

Run with the SGLang venv (no server needed):
    .venv-sglang/bin/python scripts/repro/sglang_lora_tuned_configs.py
Lists the config files shipped in the wheel and asks SGLang's own loader for the shapes a
Qwen3-1.7B all-linear rank-16 adapter needs. Expected on stage 0: only NVIDIA_H200 rank-64 files
ship, so every lookup on an RTX 5080 (and at rank 16 on any GPU) falls back to defaults.
"""

import logging
from pathlib import Path

import sglang.kernels.ops.lora.dense.lora_tuning_config as t
from sglang.srt.utils import get_device_name

logging.basicConfig(level=logging.INFO)
root = Path(t.__file__).parent / "csgmv_configs"
print("device:", get_device_name())
print("shipped:", sorted(str(p.relative_to(root)) for p in root.rglob("*.json")))
# Qwen3-1.7B: hidden 2048, q 2048 + k 1024 + v 1024 (S=3), o 2048 (S=1), gate+up 6144 (S=2), down K=6144 (S=1)
for kernel, K, S in [("shrink", 2048, 3), ("shrink", 2048, 1), ("shrink", 2048, 2), ("shrink", 6144, 1),
                     ("expand", 1024, 3), ("expand", 2048, 1), ("expand", 6144, 2)]:
    for R in (16, 64):
        cfg = t.get_lora_configs(kernel, K, R, S) if hasattr(t, "get_lora_configs") else None
        print(f"{kernel:6s} K={K:5d} R={R:3d} S={S}: {'TUNED' if cfg else 'none -> defaults'}")
