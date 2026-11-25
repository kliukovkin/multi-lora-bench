#!/usr/bin/env python3
"""Measure synthetic-adapter strength on real activations (Task 3, item 4).

For each adapter: relative output perturbation ||dW x|| / ||W x|| at every adapted Linear (mean over
layers and prose tokens), and mean per-token KL(base || adapter) of the next-token distribution on the
prose passages. Usage: .venv-bench/bin/python scripts/analysis/adapter_strength.py <adapter dirs...> --out FILE
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench.correctness.passages import PASSAGES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("adapters", nargs="+", type=Path)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

M = "Qwen/Qwen3-1.7B"
tok = AutoTokenizer.from_pretrained(M)
base = AutoModelForCausalLM.from_pretrained(M, dtype=torch.float32).cuda().eval()
prose = [tok(p, add_special_tokens=False, return_tensors="pt")["input_ids"].cuda() for p in PASSAGES[:3]]
model = PeftModel.from_pretrained(base, str(a.adapters[0]), adapter_name="x0")
for i, d in enumerate(a.adapters[1:], 1):
    model.load_adapter(str(d), adapter_name=f"x{i}")
out = {}
with torch.no_grad():
    with model.disable_adapter():
        base_lp = [torch.log_softmax(model(input_ids=x).logits[0].float(), -1) for x in prose]
    for i, d in enumerate(a.adapters):
        model.set_adapter(f"x{i}")
        ratios = []
        hooks = []
        for name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and f"x{i}" in getattr(mod, "lora_A", {}):
                def hook(m, inp, outp, _i=i):
                    x = inp[0]
                    wx = m.base_layer(x)
                    lora = m.lora_B[f"x{_i}"](m.lora_A[f"x{_i}"](x)) * m.scaling[f"x{_i}"]
                    ratios.append((lora.norm(dim=-1) / wx.norm(dim=-1).clamp_min(1e-6)).mean().item())
                hooks.append(mod.register_forward_hook(hook))
        lps = [torch.log_softmax(model(input_ids=x).logits[0].float(), -1) for x in prose]
        for h in hooks:
            h.remove()
        kl = torch.cat([(b.exp() * (b - l)).sum(-1) for b, l in zip(base_lp, lps)]).mean().item()
        out[str(d)] = {"rel_perturbation_mean": sum(ratios) / len(ratios), "n_layers": len(ratios) // len(prose),
                       "kl_base_adapter_mean": kl,
                       "rank": json.loads((d / "adapter_config.json").read_text())["r"]}
        print(d.name, json.dumps(out[str(d)]), flush=True)
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text(json.dumps(out, indent=2) + "\n")
