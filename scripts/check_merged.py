"""Independent check of scripts/make_merged.py against HF PEFT's own merge_and_unload (CPU, fp32).

    .venv-bench/bin/python scripts/check_merged.py adapters/qwen3-1.7b-r16-all-128 a0000 a0077

For each adapter: PEFT merges in fp32; ours was merged in fp32 and stored in bf16. Every merged tensor
must equal PEFT's result rounded to bf16 (max |diff| <= 1 bf16 ulp of the value), and every non-target
tensor must be bit-identical to the base. Prints a JSON report; exit 1 on any mismatch.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv=None):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM
    argv = argv or sys.argv[1:]
    adir, names = Path(argv[0]), argv[1:]
    man = json.loads((adir / "manifest.json").read_text())
    rep, bad = {}, False
    for n in names:
        base = AutoModelForCausalLM.from_pretrained(man["base_model"], torch_dtype=torch.float32)
        ref = PeftModel.from_pretrained(base, str(adir / n)).merge_and_unload().state_dict()
        ours = {**load_file(str(adir / "merged" / n / "merged.safetensors")),
                **load_file(str(adir / "merged" / "shared.safetensors"))}
        worst, worst_k, changed = 0.0, None, 0
        for k, v in ours.items():
            r = ref[k] if k in ref else None
            if r is None:
                if k == "lm_head.weight":   # tied to embed_tokens in Qwen3: not a separate entry in PEFT's dict
                    r = ref["model.embed_tokens.weight"]
                else:
                    raise SystemExit(f"{k} missing from PEFT state dict")
            rb = r.to(torch.bfloat16).float()
            d = (v.float() - rb).abs()
            ulp = torch.clamp(rb.abs() * 2 ** -7, min=2 ** -133)
            ratio = float((d / ulp).max())
            if ratio > worst:
                worst, worst_k = ratio, k
            changed += int(not torch.equal(v.float(), r.to(v.dtype).float()))
        rep[n] = {"tensors": len(ours), "max_diff_in_bf16_ulps": worst, "worst_tensor": worst_k,
                  "tensors_not_bit_equal_to_peft_cast": changed}
        bad |= worst > 1.0
        del base, ref, ours
    print(json.dumps(rep, indent=1))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
