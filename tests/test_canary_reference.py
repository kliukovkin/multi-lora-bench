"""The real-model side of the canary (scripts/p0/canary_reference.py) on a tiny randomly initialised
Qwen-style model, on the CPU. Needs torch, transformers and peft (the benchmark venv has them); skipped
where they are missing. Checks what the numpy-only tests cannot: the catalog's files load in PEFT, the
shapes computed from config.json are the model's, and the hook-based scorer equals PEFT."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from bench import canary as K  # noqa: E402
from bench import catalog as C  # noqa: E402

spec = importlib.util.spec_from_file_location("canary_reference", Path(__file__).resolve().parents[1] / "scripts/p0/canary_reference.py")
ref = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref)


@pytest.mark.parametrize("profile", ["census", "small"])
def test_catalog_loads_in_peft_and_hook_scorer_equals_peft(tmp_path, profile):
    cfg = transformers.Qwen2Config(vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)
    torch.manual_seed(0)
    base = transformers.AutoModelForCausalLM.from_config(cfg)
    for p in base.parameters():                      # a random model with logits far from uniform
        torch.nn.init.normal_(p, std=0.3) if p.dim() > 1 else None
    base.save_pretrained(tmp_path / "base")
    m = C.generate(tmp_path / "cat", str(tmp_path / "base"), json.loads((tmp_path / "base" / "config.json").read_text()),
                   6, profile, seed=3)
    real = {n: (mod.in_features, mod.out_features) for n, mod in base.named_modules()
            if isinstance(mod, torch.nn.Linear) and n.split(".")[-1] in m["target_modules"]}
    shapes = C.manifest_shapes(m)
    assert shapes == real and list(shapes) == list(real)
    scorer = ref.Scorer(m, tmp_path / "cat", "cpu")
    ids = np.arange(5, 25)
    x = torch.tensor([ids.tolist()])
    with torch.no_grad():
        base_lp = torch.log_softmax(scorer.models["fp32"](x).logits[0, -1], -1).numpy()
    for e in m["entries"][:3]:
        fresh = transformers.AutoModelForCausalLM.from_pretrained(tmp_path / "base", torch_dtype=torch.float32)
        pm = peft.PeftModel.from_pretrained(fresh, str(tmp_path / "cat" / e["name"])).eval()
        with torch.no_grad():
            want = torch.log_softmax(pm(x).logits[0, -1], -1).numpy()
        got = scorer(e["name"], ids, "fp32")
        assert np.abs(got - want).max() < 1e-4                   # hooks = PEFT
        assert np.abs(want - base_lp).max() > 0.05               # and the adapter is not a no-op
        assert np.abs(scorer(e["name"], ids, "bf16") - got).max() < 0.5
    with torch.no_grad():                                         # the hooks are gone after a call
        again = torch.log_softmax(scorer.models["fp32"](x).logits[0, -1], -1).numpy()
    assert np.array_equal(again, base_lp)
    try:
        table = K.build_table(m, np.arange(256), 20, scorer)
        assert len(table["entries"]) == 6 and table["tolerance"]["min_wrong_adapter_distance"] >= 2 * table["tolerance"]["nats"]
    except K.Underpowered as e:                                   # allowed on a toy model; it must say so, not pass
        assert "tolerance" in str(e) or "canary" in str(e)
