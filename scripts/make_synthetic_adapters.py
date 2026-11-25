#!/usr/bin/env python3
"""Generate N synthetic PEFT-format LoRA adapters with random weights.

Layer shapes come from the real base-model architecture: the model is built
on the `meta` device from its config (no weights downloaded, no memory used)
and every matching nn.Linear is inspected for in/out features.

Unlike PEFT's default init (lora_B = 0, i.e. a no-op adapter), both A and B
are random, so every adapter actually perturbs the model and different seeds
give different adapters.

Defaults follow the HF adapter census (docs/DESIGN.md): all-linear targets,
float32 on disk. A heterogeneous catalog uses --rank-mix, e.g. the census mix
    --rank-mix census        (= 8:0.12,16:0.42,32:0.21,64:0.20,128:0.05)

Examples:
    python scripts/make_synthetic_adapters.py --base-model Qwen/Qwen3-1.7B \
        -n 128 --rank 16 --targets all-linear --out-dir adapters/qwen3-1.7b-r16-all-128
    python scripts/make_synthetic_adapters.py --base-model Qwen/Qwen3-1.7B \
        -n 64 --rank-mix census --out-dir adapters/qwen3-1.7b-mixed-64
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM

RANKS = (8, 16, 32, 64, 128)
TARGET_PRESETS = {
    "qv": ["q_proj", "v_proj"],
    "all-linear": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}
RANK_MIX_PRESETS = {"census": "8:0.12,16:0.42,32:0.21,64:0.20,128:0.05"}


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


def parse_rank_mix(spec: str) -> tuple[list[int], list[float]]:
    spec = RANK_MIX_PRESETS.get(spec, spec)
    ranks, probs = [], []
    for part in spec.split(","):
        r, p = part.split(":")
        if int(r) not in RANKS:
            raise SystemExit(f"rank {r} not in {RANKS}")
        ranks.append(int(r))
        probs.append(float(p))
    if abs(sum(probs) - 1.0) > 1e-6:
        raise SystemExit(f"rank mix probabilities sum to {sum(probs)}, not 1")
    return ranks, probs


def assign_ranks(n: int, ranks: list[int], probs: list[float], seed: int) -> list[int]:
    """Deterministic rank per adapter whose counts match the mix as closely as possible
    (largest-remainder rounding), then shuffled by seed so rank is not tied to index."""
    exact = [p * n for p in probs]
    counts = [math.floor(x) for x in exact]
    for i in sorted(range(len(ranks)), key=lambda i: exact[i] - counts[i], reverse=True)[: n - sum(counts)]:
        counts[i] += 1
    out = [r for r, c in zip(ranks, counts) for _ in range(c)]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 0x52414E4B])))  # "RANK"
    rng.shuffle(out)
    return out


def make_adapter(targets, rank, b_std, seed, dtype) -> dict[str, torch.Tensor]:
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
    g = p.add_mutually_exclusive_group()
    g.add_argument("--rank", "-r", type=int, default=16, choices=RANKS)
    g.add_argument("--rank-mix", help="'census' or 'r:p,r:p,...' for a heterogeneous catalog")
    p.add_argument("--alpha-ratio", type=float, default=2.0, help="lora_alpha = alpha_ratio * rank")
    p.add_argument("--targets", default="all-linear", help="preset (qv, all-linear) or comma-separated module names")
    p.add_argument("--b-std", type=float, default=0.02,
                   help="std of lora_B entries at rank 16; scaled by sqrt(16/rank) so the update "
                        "magnitude (alpha/r * B@A) is comparable across ranks")
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"],
                   help="on-disk dtype (Hub adapters are usually float32)")
    p.add_argument("--seed", type=int, default=0, help="adapter i uses seed+i")
    p.add_argument("--out-dir", type=Path, default=Path("adapters"))
    p.add_argument("--prefix", default="lora", help="adapter dir name prefix")
    args = p.parse_args()

    target_names = TARGET_PRESETS.get(args.targets) or [t.strip() for t in args.targets.split(",") if t.strip()]
    dtype = getattr(torch, args.dtype)
    if args.rank_mix:
        ranks = assign_ranks(args.num_adapters, *parse_rank_mix(args.rank_mix), seed=args.seed)
    else:
        ranks = [args.rank] * args.num_adapters

    targets = find_targets(args.base_model, target_names)
    width = max(4, len(str(args.num_adapters - 1)))
    names = [f"{args.prefix}{i:0{width}d}" for i in range(args.num_adapters)]
    print(f"{args.base_model}: {len(targets)} target layers ({','.join(target_names)}), "
          f"ranks {dict(zip(*np.unique(ranks, return_counts=True)))}, dtype {args.dtype}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, (name, r) in enumerate(zip(names, ranks)):
        d = args.out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        b_std = args.b_std * math.sqrt(16 / r)
        tensors = make_adapter(targets, r, b_std, args.seed + i, dtype)
        save_file(tensors, str(d / "adapter_model.safetensors"), metadata={"format": "pt"})
        LoraConfig(r=r, lora_alpha=args.alpha_ratio * r, target_modules=target_names, lora_dropout=0.0,
                   bias="none", task_type="CAUSAL_LM", base_model_name_or_path=args.base_model).save_pretrained(str(d))
        nbytes = sum(t.numel() * t.element_size() for t in tensors.values())
        entries.append({"name": name, "rank": r, "seed": args.seed + i, "b_std": b_std, "bytes": nbytes})
        if i < 3 or i == args.num_adapters - 1:
            print(f"  wrote {d}  (rank {r}, {len(tensors)} tensors, {nbytes / 2**20:.1f} MiB)")

    (args.out_dir / "manifest.json").write_text(json.dumps({
        "base_model": args.base_model, "target_modules": target_names, "dtype": args.dtype,
        "alpha_ratio": args.alpha_ratio, "rank_mix": args.rank_mix, "seed": args.seed,
        "max_rank": max(ranks), "rank": ranks[0] if len(set(ranks)) == 1 else None,
        "adapters": [e["name"] for e in entries], "entries": entries,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
