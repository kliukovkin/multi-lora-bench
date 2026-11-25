#!/usr/bin/env python3
"""Write matrices/stage1-smoke.yaml and matrices/stage1-rehearsal.yaml (Task 4, item 2; DECISIONS C27/C28).

Full design (draft, owner to review): 2 engines x 2 models x 5 catalogs x 4 popularity x 3 arrival x
2 lengths = 480 cells. Rehearsal (~10 %): one-factor-at-a-time around the centre point
(r16 all-linear, Zipf 0.8, Poisson, 512/128) = 11 conditions x 4 engine/model pairs = 44 cells.
"""
import yaml
from pathlib import Path

M = Path(__file__).resolve().parents[2] / "matrices"
MODELS = {"qwen3-8b": "Qwen/Qwen3-8B", "llama31-8b": "meta-llama/Llama-3.1-8B-Instruct"}
CATALOGS = {"r16": "r16-all-128", "census": "census-all-128", "r8": "r8-all-128", "r32": "r32-all-128", "r64": "r64-all-128"}
POP = {"zipf0.8": "zipf:0.8", "uniform": "uniform", "zipf1.2": "zipf:1.2", "drift": "drift:zipf:0.8:hot=16:frac=0.25:period=60"}
ARR = {"poisson": {}, "gamma2": {"arrival": "gamma", "cv": 2.0}, "gamma4": {"arrival": "gamma", "cv": 4.0}}
LEN = {"512-128": (512, 128), "2048-256": (2048, 256)}
ENGINE_CFG = {"memory_arm": "equal_kv", "kv_tokens": 98304, "max_loras": 16, "max_cpu_loras": 128,
              "max_batch_size": 128, "max_model_len": 4096, "max_batched_tokens": 2048, "gpu_budget_gib": 40.0}
DENSE = {"coarse": {"lo": 2, "hi": 4, "duration": 90, "rel_precision": 0.10, "max_probes": 10},
         "grid_points": 5, "step": 0.03, "repeats": 3, "duration": 300, "exclude_first": 60, "order_seed": 11}


def adir(model_key, cat):
    return f"adapters/{MODELS[model_key].replace('/', '_').lower()}-{CATALOGS[cat]}"


centre = {"cat": "r16", "pop": "zipf0.8", "arr": "poisson", "len": "512-128"}
conds = [dict(centre)]
for f, opts in (("cat", ["census", "r8", "r32", "r64"]), ("pop", ["uniform", "zipf1.2", "drift"]),
                ("arr", ["gamma2", "gamma4"]), ("len", ["2048-256"])):
    for o in opts:
        conds.append({**centre, f: o})
cells = []
for mk in MODELS:
    for eng in ("vllm", "sglang"):
        for c in conds:
            i, o = LEN[c["len"]]
            max_rank = 128 if c["cat"] == "census" else int(CATALOGS[c["cat"]][1:].split("-")[0])
            cells.append({"id": f"{eng}-{mk}-{c['cat']}-{c['pop']}-{c['arr']}-{c['len']}", "engine": eng,
                          "adapters": adir(mk, c["cat"]), "sampler": POP[c["pop"]], **ARR[c["arr"]],
                          "input_len": i, "output_len": o,
                          "engine_config": {"max_lora_rank": max_rank}, "dense": DENSE})
rehearsal = {"name": "stage1-rehearsal", "description": __doc__.strip().splitlines()[0],
             "full_design_cells": 2 * 2 * 5 * 4 * 3 * 2, "seed": 0, "shuffle_cells": True,
             "defaults": {"seed": 0, "engine_config": ENGINE_CFG}, "cells": cells}
smoke = {"name": "stage1-smoke", "description": "one short guarded cell per engine on Qwen3-8B (provisioning check)",
         "defaults": {"seed": 0, "input_len": 512, "output_len": 128, "sampler": "zipf:0.8", "n_adapters": 32,
                      "adapters": adir("qwen3-8b", "r16"), "cold_probe": False,
                      "engine_config": {**ENGINE_CFG, "max_lora_rank": 16}},
         "cells": [{"id": f"{e}-smoke", "engine": e, "probes": [{"id": "r1", "rate": 1.0, "duration": 30}]} for e in ("vllm", "sglang")]}
for name, m in (("stage1-rehearsal", rehearsal), ("stage1-smoke", smoke)):
    p = M / f"{name}.yaml"
    if p.exists():
        raise SystemExit(f"{p} exists; never overwritten")
    p.write_text(yaml.safe_dump(m, sort_keys=False))
    print(p, len(m["cells"]), "cells")
