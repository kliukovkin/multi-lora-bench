#!/usr/bin/env python3
"""Step 0 of the vLLM #68107 reproduction: the adapter shape the issue describes.

PEFT LoRA on bf16 Qwen3-1.7B (the cached model; the issue used Qwen3-1.7B-Base, not downloaded here):
rank 32, alpha 32, target_modules="all-linear" (PEFT excludes lm_head), init_lora_weights=False
(random A and B), every lora_B multiplied by 0.05. Saved to adapters/issue68107-r32/ (git-ignored).
Skipped when the adapter already exists.
    source env.sh && .venv-bench/bin/python scripts/repro/make_adapter_68107.py
"""
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "adapters" / "issue68107-r32"
MODEL = "Qwen/Qwen3-1.7B"

if (OUT / "adapter_model.safetensors").exists():
    print(f"exists: {OUT}")
    sys.exit(0)

from peft import LoraConfig, get_peft_model  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

torch.manual_seed(68107)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16)
cfg = LoraConfig(r=32, lora_alpha=32, target_modules="all-linear", init_lora_weights=False, task_type="CAUSAL_LM")
pm = get_peft_model(model, cfg)
n_b = 0
with torch.no_grad():
    for name, p in pm.named_parameters():
        if "lora_B" in name:
            p.mul_(0.05)
            n_b += 1
pm.save_pretrained(OUT)
targets = sorted(json.loads((OUT / "adapter_config.json").read_text())["target_modules"])
info = {"model": MODEL, "r": 32, "lora_alpha": 32, "init_lora_weights": False, "lora_B_scale": 0.05,
        "seed": 68107, "lora_B_tensors_scaled": n_b, "target_modules": targets, "dtype": "bfloat16"}
(OUT / "make_info.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info))
