"""Write matrices/b2-main.yaml and b2-main-mps.yaml from the rehearsal's knees (paper 1, stage B2).
Five rounds, one seed per round, cell order rotated per round; grid centred on the rehearsal goodput."""
import json, math, sys
from pathlib import Path
import yaml
repo = Path(__file__).resolve().parents[2]

def knees(matrix):
    out = {}
    ev = repo / "matrices" / f"{matrix}.events.jsonl"
    if not ev.exists():
        return out
    for line in ev.read_text().splitlines():
        e = json.loads(line)
        if e["event"] != "cell_done":
            continue
        try:
            d = json.loads((repo / e["dir"] / "result.json").read_text()).get("dense") or {}
        except Exception:
            continue
        g = d.get("goodput_rps")
        c = d.get("coarse") or {}
        if g is None and c.get("goodput_rps") and c.get("upper_bound_rps"):
            g = math.sqrt(c["goodput_rps"] * c["upper_bound_rps"])
        if g:
            out[e["cell"]] = round(float(g), 2)
    return out

k = knees("b2-rehearsal"); km = knees("b2-rehearsal-mps")
print("KNEES", json.dumps(k), json.dumps(km))
need = ["base", "native-n1", "merged-n1", "native-n128-z0.8-ml16", "native-n128-z0.8-ml64", "native-n2", "merged-n2-k2"]
have = [c for c in need if c in k]
if len(have) < 5 or "base" not in k or "native-n1" not in k:
    print("MAKE_MAIN_ABORT: rehearsal knees missing:", [c for c in need if c not in k]); sys.exit(2)
if "native-n128-z0.8-ml16" in k and "native-n128-z0.8-ml64" in k:
    k["native-n128-z0.8-ml32"] = round(math.sqrt(k["native-n128-z0.8-ml16"] * k["native-n128-z0.8-ml64"]), 2)

defaults = yaml.safe_load((repo / "matrices" / "b2-rehearsal.yaml").read_text())["defaults"]
defaults["wall_cap_min"] = 40
defaults["dense"] = {"coarse": {"lo": 4, "hi": 16, "duration": 45, "rel_precision": 0.15, "max_probes": 8},
                     "grid_points": 5, "step": 0.05, "repeats": 1, "duration": 60, "exclude_first": 15,
                     "order_seed": 0, "n_boot": 1000, "min_requests": 30}
SPEC = {
    "base": {"n_adapters": 1, "sampler": "uniform", "engine_config": {"baseline": "base"}},
    "native-n1": {"n_adapters": 1, "sampler": "uniform"},
    "merged-n1": {"n_adapters": 1, "sampler": "uniform", "high_water": False, "engine_config": {"baseline": "merged"}},
    "native-n128-z0.8-ml16": {"n_adapters": 128, "sampler": "zipf:0.8", "engine_config": {"max_loras": 16}},
    "native-n128-z0.8-ml32": {"n_adapters": 128, "sampler": "zipf:0.8", "engine_config": {"max_loras": 32}},
    "native-n128-z0.8-ml64": {"n_adapters": 128, "sampler": "zipf:0.8", "engine_config": {"max_loras": 64}},
    "native-n2": {"n_adapters": 2, "sampler": "uniform"},
    "merged-n2-k2": {"n_adapters": 2, "sampler": "uniform", "high_water": False,
                     "engine_config": {"baseline": "merged", "copies": 2}},
}

def cell(kind, knee, cid, seed):
    c = {"id": cid, "engine": "vllm", "seed": seed, **json.loads(json.dumps(SPEC[kind]))}
    c["dense"] = {"order_seed": seed}
    if knee:
        c["dense"]["grid_centre"] = knee
    return c

kinds = [x for x in SPEC if x in k]
cells = []
for r in range(1, 6):
    seed = 300 + r
    order = kinds[(r - 1) % len(kinds):] + kinds[:(r - 1) % len(kinds)]
    cells += [cell(x, k.get(x), f"{x}-r{r}", seed) for x in order]
for x in ("base", "native-n1", "native-n128-z0.8-ml16"):          # same seed twice (reproducibility check)
    if x in k:
        cells.append(cell(x, k[x], f"{x}-r1-rep", 301))
main = {"name": "b2-main", "description": "Paper 1, stage B2 main run: 5 rounds x 8 baseline configurations, Qwen3-8B, "
        "A100 80 GB, vLLM 0.34.0, grid centred on the rehearsal knee; last 3 cells repeat round 1's seed.",
        "defaults": defaults, "cells": cells}
(repo / "matrices" / "b2-main.yaml").write_text(yaml.safe_dump(main, sort_keys=False, width=200))

mk = {"native-n2": km.get("native-n2-mps") or k.get("native-n2"), "merged-n2-k2": km.get("merged-n2-k2-mps") or k.get("merged-n2-k2")}
mcells = []
for r in range(1, 6):
    pair = ["native-n2", "merged-n2-k2"] if r % 2 else ["merged-n2-k2", "native-n2"]
    mcells += [cell(x, mk[x], f"{x}-mps-r{r}", 300 + r) for x in pair]
mps = {"name": "b2-main-mps", "description": "Paper 1, stage B2: merged 2 copies vs native at 2 adapters under the MPS daemon, 5 rounds.",
       "defaults": defaults, "cells": mcells}
(repo / "matrices" / "b2-main-mps.yaml").write_text(yaml.safe_dump(mps, sort_keys=False, width=200))
print("MAKE_MAIN_OK", len(cells), "cells +", len(mcells), "MPS cells; kinds", kinds)
