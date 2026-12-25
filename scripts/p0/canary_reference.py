#!/usr/bin/env python3
"""Canary reference table of a catalog on the real base model (docs/P0.md, validity rule 1).

The first canary design was refused here at every gain (2026-12-23, docs/P0.md "Seen on the running engines");
this is the second: which token is on top, with a margin. The table logic, bench.canary.build_table, is
covered by tests against a numpy model.

For every adapter: one fp32 forward pass of the base model with alpha / r * B A added to each targeted
module, on the adapter's probe prompt (the token on top and its lead are the reference; a weak lead takes
the adapter's next probe prompt), and one bf16 pass of the base model alone on the same prompt. For the
first 64 adapters also a bf16 pass (the tolerance) and a pass with the neighbour's weights (the power check).
The adapter is applied with forward hooks from the tensors on disk: no PEFT.

    .venv-bench/bin/python scripts/p0/canary_reference.py adapters/p0-qwen3-1.7b-small-8192 --probe-len 1600
writes <catalog>/canary.json. A catalog with an adapter whose token does not lead by three times the
tolerance on any of its probe prompts is refused: rebuild it with a larger --canary-gain (python -m bench.catalog).
"""

import argparse
import json
import sys
import time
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
    def batch(self, names: list, prompts: list, precision: str) -> np.ndarray:
        """One row of next-token log-probabilities per prompt; row i is answered with adapter names[i].
        The names are all None (the base model) or adapters with the same tensor shapes (one rank)."""
        model = self.models[precision]
        dtype = next(model.parameters()).dtype
        ts = [read_safetensors(self.dir / n / WEIGHTS) for n in names] if names[0] is not None else []
        hooks = []
        for key in (ts[0] if ts else ()):
            if not key.endswith(".lora_A.weight"):
                continue
            path = key[len("base_model.model."):-len(".lora_A.weight")]
            kb = key.replace(".lora_A.", ".lora_B.")
            At = torch.from_numpy(np.stack([t[key] for t in ts])).to(self.device, dtype).transpose(1, 2)    # b, fan_in, r
            Bt = torch.from_numpy(np.stack([t[kb] for t in ts])).to(self.device, dtype).transpose(1, 2)     # b, r, fan_out
            hooks.append(model.get_submodule(path).register_forward_hook(
                lambda m, inp, out, At=At, Bt=Bt: out + self.scale * torch.bmm(torch.bmm(inp[0], At), Bt)))
        try:                 # the logits of the last position only: all positions would be 1 GiB per prompt in fp32
            ids = torch.tensor(np.stack([np.asarray(p) for p in prompts]), device=self.device)
            logits = model.get_output_embeddings()(model.base_model(ids).last_hidden_state[:, -1])
        finally:
            for h in hooks:
                h.remove()
        return torch.log_softmax(logits.float(), -1).double().cpu().numpy()

    def __call__(self, name: str | None, ids: np.ndarray, precision: str) -> np.ndarray:
        """name None = the base model without an adapter."""
        return self.batch([name], [ids], precision)[0]


class Answers(dict):
    """The answers of a build, (kind, adapter index, probe prompt number) -> top log-probabilities, appended to a
    file as they come, so that a build that was stopped continues where it was. A file written for another
    catalog or probe length is not read."""

    def __init__(self, path: Path, catalog_hash: str, probe_len: int):
        super().__init__()
        self.path, head = Path(path), {"catalog_hash": catalog_hash, "probe_len": probe_len}
        lines = self.path.read_text().splitlines() if self.path.exists() else []
        if lines and json.loads(lines[0]) == head:
            for ln in lines[1:]:
                try:
                    k, top = json.loads(ln)
                except ValueError:                   # a line cut off when the build was stopped
                    continue
                super().__setitem__((k[0], int(k[1]), int(k[2])), {int(t): float(x) for t, x in top.items()})
            self.fh = open(self.path, "a")
        else:
            self.fh = open(self.path, "w")
            self.fh.write(json.dumps(head) + "\n")

    def __setitem__(self, key, top):
        super().__setitem__(key, top)
        self.fh.write(json.dumps([list(key), top]) + "\n")

    def close(self):
        self.fh.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("catalog", type=Path)
    ap.add_argument("--probe-len", type=int, required=True, help="the workload's prompt length (P0: 1600)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=8, help="adapters of one rank scored in one forward pass")
    ap.add_argument("--allow-underpowered", action="store_true",
                    help="write the table even when it would be refused, marked "
                         "\"underpowered\": for wiring smokes only, the cell runner refuses it for a real run")
    a = ap.parse_args()
    m = load_manifest(a.catalog)
    vocab = ordinary_token_ids(AutoTokenizer.from_pretrained(m["base_model"]))
    t0 = time.time()
    scorer = Scorer(m, a.catalog, a.device)
    cache = Answers(a.catalog / "canary.answers.jsonl", m["catalog_hash"], a.probe_len)
    print(f"  {len(cache)} answers from an earlier, interrupted build", flush=True) if len(cache) else None
    try:
        table = K.build_table(m, vocab, a.probe_len, scorer, allow_underpowered=a.allow_underpowered, score_batch=scorer.batch,
                              batch=a.batch, seen=cache,
                              progress=lambda i, n, what: print(f"  {what}: {i}/{n}  {time.time() - t0:.0f} s", flush=True))
    finally:
        cache.close()
    (a.catalog / "canary.json").write_text(json.dumps(table) + "\n")
    cache.path.unlink(missing_ok=True)               # the table is written: the answers are no longer needed
    print(json.dumps({"entries": len(table["entries"]), "seconds": round(time.time() - t0), "tolerance": table["tolerance"],
                      "underpowered": table.get("underpowered")}, indent=1))


if __name__ == "__main__":
    main()
