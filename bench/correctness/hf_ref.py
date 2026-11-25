"""HF transformers + PEFT float32 reference: teacher-forced log p(ids[i] | ids[:i])."""

from __future__ import annotations

from pathlib import Path


def hf_scores(model_name: str, adapters: dict[str, Path], items: list[tuple[list[int], str | None]],
              dtype: str = "float32") -> list[list[float | None]]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    torch_dtype = getattr(torch, dtype)
    base = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype).cuda().eval()
    names = list(adapters)
    model = PeftModel.from_pretrained(base, str(adapters[names[0]]), adapter_name=names[0])
    for n in names[1:]:
        model.load_adapter(str(adapters[n]), adapter_name=n)
    model.eval()
    cache: dict[tuple, list] = {}
    out = []
    with torch.no_grad():
        for ids, adapter in items:
            key = (tuple(ids), adapter)
            if key not in cache:
                x = torch.tensor([ids], device="cuda")
                if adapter is None:
                    with model.disable_adapter():
                        logits = model(input_ids=x).logits[0].float()
                else:
                    model.set_adapter(adapter)
                    logits = model(input_ids=x).logits[0].float()
                lp = torch.log_softmax(logits, dim=-1)
                vals = lp[torch.arange(len(ids) - 1, device="cuda"), x[0, 1:]].tolist()
                cache[key] = [None] + vals
            out.append(cache[key])
    del model, base
    torch.cuda.empty_cache()
    return out
