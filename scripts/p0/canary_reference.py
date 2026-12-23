#!/usr/bin/env python3
"""Canary reference table of a catalog on the real base model (docs/P0.md, validity rule 1).

First run on a GPU 2026-12-23 (RTX 5080): the catalog was refused at every gain tried, see docs/P0.md
"Seen on the running engines". The table logic, bench.canary.build_table, is covered by tests against a numpy model.

For every adapter: one fp32 forward pass of the base model with alpha / r * B A added to each targeted
module, on the adapter's probe prompt; the top-5 next-token log-probabilities are the reference. For the
first 64 adapters also a bf16 pass (the tolerance) and a pass with the neighbour's weights (the power check).
The adapter is applied with forward hooks from the tensors on disk: no PEFT.

    .venv-bench/bin/python scripts/p0/canary_reference.py adapters/p0-qwen3-1.7b-small-8192 --probe-len 1600
writes <catalog>/canary.json. A catalog whose adapters are too close is refused: rebuild it with a larger
--canary-gain (python -m bench.catalog).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bench import canary as K  # noqa: E402
from bench.catalog import WEIGHTS, load_manifest, read_safetensors  # noqa: E402
from bench.loadgen.prompts import ordinary_token_ids  # noqa: E402


class Scorer:
    def __init__(self, manifest: dict, catalog_dir: Path, device: str):
        self.dir, self.device, self.scale = Path(catalog_dir), device, float(manifest["alpha_ratio"])
        self.models = {p: AutoModelForCausalLM.from_pretrained(manifest["base_model"], torch_dtype=t).to(device).eval()
                       for p, t in (("fp32", torch.float32), ("bf16", torch.bfloat16))}

    @torch.no_grad()
    def __call__(self, name: str | None, ids: np.ndarray, precision: str) -> np.ndarray:
        """name None = the base model without an adapter."""
        model = self.models[precision]
        dtype = next(model.parameters()).dtype
        t = read_safetensors(self.dir / name / WEIGHTS) if name is not None else {}
        hooks = []
        for key, a in t.items():
            if not key.endswith(".lora_A.weight"):
                continue
            path = key[len("base_model.model."):-len(".lora_A.weight")]
            A = torch.from_numpy(a).to(self.device, dtype)
            B = torch.from_numpy(t[key.replace(".lora_A.", ".lora_B.")]).to(self.device, dtype)
            hooks.append(model.get_submodule(path).register_forward_hook(
                lambda m, inp, out, A=A, B=B: out + self.scale * ((inp[0] @ A.T) @ B.T)))
        try:
            logits = model(torch.tensor([np.asarray(ids).tolist()], device=self.device)).logits[0, -1]
        finally:
            for h in hooks:
                h.remove()
        return torch.log_softmax(logits.float(), -1).double().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("catalog", type=Path)
    ap.add_argument("--probe-len", type=int, required=True, help="the workload's prompt length (P0: 1600)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--allow-underpowered", action="store_true",
                    help="write the table even when adapters are closer than twice the tolerance, marked "
                         "\"underpowered\": for wiring smokes only, the cell runner refuses it for a real run")
    a = ap.parse_args()
    m = load_manifest(a.catalog)
    vocab = ordinary_token_ids(AutoTokenizer.from_pretrained(m["base_model"]))
    table = K.build_table(m, vocab, a.probe_len, Scorer(m, a.catalog, a.device),
                          allow_underpowered=a.allow_underpowered)
    (a.catalog / "canary.json").write_text(json.dumps(table) + "\n")
    print(json.dumps({"entries": len(table["entries"]), "tolerance": table["tolerance"],
                      "underpowered": table.get("underpowered")}, indent=1))


if __name__ == "__main__":
    main()
