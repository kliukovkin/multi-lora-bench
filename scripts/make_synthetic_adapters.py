#!/usr/bin/env python3
"""Generate N synthetic PEFT-format LoRA adapters with random weights.

Layer shapes come from the real base-model architecture: the model is built
on the `meta` device from its config (no weights downloaded, no memory used)
and every matching nn.Linear is inspected for in/out features.

Unlike PEFT's default init (lora_B = 0, i.e. a no-op adapter), both A and B
are random, so every adapter actually perturbs the model and different seeds
give different adapters.

Example:
    python scripts/make_synthetic_adapters.py --base-model Qwen/Qwen3-1.7B \
        --num-adapters 8 --rank 16 --targets qv --out-dir adapters
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from peft import LoraConfig
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

TARGET_PRESETS = {
    "qv": ["q_proj", "v_proj"],
    "all-linear": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}


def find_targets(base_model: str, target_names: list[str]) -> dict[str, tuple[int, int]]:
    """Return {module_path: (in_features, out_features)} for matching Linear layers."""
    config = AutoConfig.from_pretrained(base_model)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    found = {}
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] in target_names:
            found[name] = (mod.in_features, mod.out_features)
    missing = set(target_names) - {n.split(".")[-1] for n in found}
    if missing:
        raise SystemExit(f"target modules not found in {base_model}: {sorted(missing)}")
    return found


def make_adapter(targets, rank, alpha, b_std, seed, dtype) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, (fan_in, fan_out) in targets.items():
        # A ~ N(0, 1/fan_in) keeps A·x at the scale of x; B's std sets adapter strength.
        a = torch.randn(rank, fan_in, generator=g) / math.sqrt(fan_in)
        b = torch.randn(fan_out, rank, generator=g) * b_std
        prefix = f"base_model.model.{name}"
        tensors[f"{prefix}.lora_A.weight"] = a.to(dtype).contiguous()
        tensors[f"{prefix}.lora_B.weight"] = b.to(dtype).contiguous()
    return tensors


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-model", required=True)
    p.add_argument("--num-adapters", "-n", type=int, default=8)
    p.add_argument("--rank", "-r", type=int, default=16, choices=[8, 16, 64])
    p.add_argument("--alpha", type=float, default=None, help="lora_alpha (default: 2*rank)")
    p.add_argument("--targets", default="qv", help="preset (qv, all-linear) or comma-separated module names")
    p.add_argument("--b-std", type=float, default=0.02, help="std of lora_B entries (adapter strength)")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--seed", type=int, default=0, help="adapter i uses seed+i")
    p.add_argument("--out-dir", type=Path, default=Path("adapters"))
    p.add_argument("--prefix", default="lora", help="adapter dir name prefix")
    args = p.parse_args()

    target_names = TARGET_PRESETS.get(args.targets) or [t.strip() for t in args.targets.split(",") if t.strip()]
    alpha = args.alpha if args.alpha is not None else 2 * args.rank
    dtype = getattr(torch, args.dtype)

    targets = find_targets(args.base_model, target_names)
    print(f"{args.base_model}: {len(targets)} target layers ({','.join(target_names)}), rank {args.rank}")

    lora_cfg = LoraConfig(
        r=args.rank,
        lora_alpha=alpha,
        target_modules=target_names,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        base_model_name_or_path=args.base_model,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(args.num_adapters):
        d = args.out_dir / f"{args.prefix}{i}"
        d.mkdir(parents=True, exist_ok=True)
        tensors = make_adapter(targets, args.rank, alpha, args.b_std, args.seed + i, dtype)
        save_file(tensors, str(d / "adapter_model.safetensors"), metadata={"format": "pt"})
        lora_cfg.save_pretrained(str(d))
        nbytes = sum(t.numel() * t.element_size() for t in tensors.values())
        print(f"  wrote {d}  ({len(tensors)} tensors, {nbytes / 2**20:.1f} MiB, seed {args.seed + i})")

    (args.out_dir / "manifest.json").write_text(json.dumps({
        "base_model": args.base_model, "rank": args.rank, "alpha": alpha,
        "target_modules": target_names, "b_std": args.b_std, "dtype": args.dtype,
        "seed": args.seed, "adapters": [f"{args.prefix}{i}" for i in range(args.num_adapters)],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
