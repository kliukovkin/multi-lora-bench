"""P0 on the real engines: drivers for vLLM and SGLang behind bench.p0run, the reference scorer on the real
model, and the command line that scripts/p0/server.sh calls.

    python -m bench.p0real tables                 # canary reference tables for both catalogs (GPU, torch)
    python -m bench.p0real smoke                  # short cells on both engines: does the chain hold?
    python -m bench.p0real run --stage 1          # the pilot, stage 1 (resumable: finished cells are skipped)
    python -m bench.p0real headline               # goodput retained against T-32, from the event log

STATUS: written from the engines' source (vLLM v0.35.0, SGLang v0.5.23 and v1.0.1) without a GPU. Nothing in
this file has run against a real engine yet; `smoke` is the step that proves or breaks it. What is assumed
is listed in docs/P0.md, "Engine facts".

How the two engines differ here (docs/P0.md):
- vLLM: adapters are found on disk at the first request (filesystem resolver over the catalog directory), so
  a cold cell is cold on disk and --max-cpu-loras is a real host cache. The resolver's internal id is
  abs(hash(name)): the server runs with PYTHONHASHSEED=0 and the driver computes the same ids with the
  engine's interpreter, to read load and evict lines.
- SGLang: an adapter must be loaded through /load_lora_adapter before a request may name it, and a loaded
  adapter stays in host memory. A host cap below the catalog size makes the surplus unservable, so the driver
  raises the cap to the catalog size and says so in the row: the matrix's host setting applies to vLLM only,
  and a "cold" SGLang cell is cold for the GPU slots, not for the disk.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from . import canary as K
from . import p0 as P
from .catalog import WEIGHTS, load_manifest
from .engines.base import REPO, EngineConfig, make_engine
from .p0run import Driver, EventLog, Unservable, headline, run_matrix

TABLE = "canary_table.json"
HOST_RAM_SHARE = 0.75                               # of physical RAM, for adapters SGLang holds in host memory
PROBE_FIELDS_SGLANG = {"logprobs": K.K_REQUEST}     # token texts come back; mapped to ids by canary.text_parser


def resolver_ids(python: Path, names: list[str]) -> dict[str, str]:
    """abs(hash(name)) as the engine's interpreter computes it with PYTHONHASHSEED=0: id -> name."""
    code = "import sys,json;print(json.dumps({str(abs(hash(n))):n for n in json.load(sys.stdin)}))"
    out = subprocess.run([str(python), "-c", code], input=json.dumps(names), text=True, capture_output=True, check=True,
                         env={**os.environ, "PYTHONHASHSEED": "0"})
    return json.loads(out.stdout)


class EngineDriver(Driver):
    """One real engine process per cell, launched through bench.engines (the code of the earlier pilots)."""
    send_lag_gate = "invalidate"

    def __init__(self, cell: dict, matrix: dict, out_root: Path, text_ids: dict | None = None):
        self.name = cell["engine"]
        self.matrix, self.out_root, self.text_ids = matrix, Path(out_root), text_ids
        self.load_patterns = P.ENGINE_LOAD_PATTERNS[self.name]
        self.engine, self._ids, self._row = None, None, {}

    def config(self, cell: dict, adapters: dict[str, Path]) -> EngineConfig:
        d, spec = self.matrix["defaults"], self.matrix["engines"][self.name]
        catalog_dir = next(iter(adapters.values())).parent
        m = load_manifest(catalog_dir)
        ec = {**d["engine_config"], **cell["engine_config"]}
        cfg = EngineConfig(model=d["base_model"], dtype=d["dtype"], max_lora_rank=m["max_rank"],
                           lora_target_modules=list(m["target_modules"]), seed=cell["seeds"][0],
                           engine_venv=spec.get("engine_venv"), **ec)
        if self.name == "vllm":
            cfg.extra_env = {"VLLM_PLUGINS": "lora_filesystem_resolver", "VLLM_LORA_RESOLVER_CACHE_DIR": str(catalog_dir.resolve()),
                             "VLLM_LOGGING_LEVEL": "DEBUG", "PYTHONHASHSEED": "0"}
            cfg.extra_args = ["--max-logprobs", str(K.K_REQUEST)]
        else:
            cfg.max_cpu_loras = max(cfg.max_cpu_loras, len(adapters))
            cfg.extra_args = ["--log-level", "debug"]
        return cfg

    def start(self, cell: dict, adapters: dict[str, Path]) -> None:
        if self.name == "sglang":
            need = sum((p / WEIGHTS).stat().st_size for p in adapters.values())
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            if need > HOST_RAM_SHARE * ram:
                raise Unservable(f"SGLang keeps every loaded adapter in host memory: this catalog is {need / 2**30:.1f} GiB, "
                                 f"the host has {ram / 2**30:.1f} GiB and {HOST_RAM_SHARE:.0%} of it is the limit")
        run_dir = self.out_root / "engines" / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{cell['id']}"
        run_dir.mkdir(parents=True, exist_ok=False)
        cfg = self.config(cell, adapters)
        self.engine = make_engine(self.name, cfg, run_dir)
        self.base_url = self.engine.base_url
        self.engine.launch_calibrated()                  # equal_knob: one launch, footprint recorded
        self._row = {"registration": self.matrix["engines"][self.name]["registration"], "host_cap_asked": cell["engine_config"]["max_cpu_loras"],
                     "host_cap_used": cfg.max_cpu_loras, "prefix_cache": "off"}
        if self.name == "vllm":
            self._ids = resolver_ids(self.engine.python, list(adapters))
            self._row["note"] = "adapters read from disk at first request (filesystem resolver)"
        else:
            t0 = time.time()
            self.engine.register_adapters(adapters)       # reads every adapter into host memory
            self._row["register_s"] = round(time.time() - t0, 1)
            self._row["note"] = ("every adapter is loaded into host memory before the clock starts; the host cap is the "
                                 "catalog size; cold means cold for the GPU slots only")

    def stop(self) -> None:
        if self.engine is not None:
            self._row["shutdown"] = self.engine.shutdown()

    def model_field(self, adapter):
        return self.engine.model_field(adapter)

    def request_fields(self):
        f = dict(self.engine.extra_request_fields() or {})
        if self.name == "sglang":
            f["_probe_fields"] = PROBE_FIELDS_SGLANG
        return f or None

    def id_names(self):
        return self._ids

    def log_lines(self) -> list[str]:
        p = self.engine.run_dir / self.engine.log_name
        return p.read_text(errors="replace").splitlines() if p.exists() else []

    def describe(self) -> dict:
        i = self.engine.info
        from .engines.calib_cache import engine_version
        return {"engine": self.name, "version": engine_version(str(self.engine.python), self.name), "cmd": i.get("cmd"),
                "env": i.get("env_overrides"), "knobs": i.get("mapped_knobs"), "calibration": i.get("calibration"),
                "footprint_gib": i.get("footprint_gib"), "log": str(self.engine.run_dir / self.engine.log_name), **self._row}

    def run(self, plan, spec):
        import asyncio

        from .loadgen.runner import run_plan
        parse = K.text_parser(self.text_ids) if self.name == "sglang" and self.text_ids else None
        recs, meta = asyncio.run(run_plan(plan, spec, self.base_url, self.model_field, self.request_fields(),
                                          t0_abs=time.perf_counter() + self.lead_s, parse_probe=parse))
        extra = []
        if self.engine.proc is not None and self.engine.proc.poll() is not None:
            extra.append(f"engine exited with code {self.engine.proc.returncode} during the run")
        return recs, meta, extra


# ---- the reference on the real model -------------------------------------------------------------------

def hf_scorer(model_id: str, catalog_dir: Path, device: str = "cuda"):
    """score(name, prompt ids, precision) for bench.canary.build_table on the real base model.

    The adapter is applied the way the engines apply it, unmerged: y = W x + (alpha / r) B (A x), through a
    forward hook on every target Linear. Merging into W first would round a small update away in bf16.
    Two copies of the model stay on the GPU: fp32 (the reference) and bf16 (what a correct engine may return)."""
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    models, current = {}, {}
    for precision, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        m = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dt).to(device).eval()
        mods = dict(m.named_modules())

        def hook(path, precision=precision):
            def f(_mod, inp, out):
                ad = current.get(precision, {}).get(path)
                if ad is None:
                    return out
                a, b, scale = ad
                return out + scale * torch.nn.functional.linear(torch.nn.functional.linear(inp[0], a), b)
            return f
        models[precision] = (m, mods, dt, hook)
    hooked: dict[str, set] = {"fp32": set(), "bf16": set()}

    @torch.inference_mode()
    def score(name: str, ids: np.ndarray, precision: str) -> np.ndarray:
        m, mods, dt, hook = models[precision]
        d = Path(catalog_dir) / name
        cfg = json.loads((d / "adapter_config.json").read_text())
        scale = cfg["lora_alpha"] / cfg["r"]
        t = load_file(str(d / WEIGHTS), device=device)
        ad = {}
        for k, v in t.items():
            if k.endswith(".lora_A.weight"):
                path = k[len("base_model.model."):-len(".lora_A.weight")]
                ad[path] = (v.to(dt), t[f"base_model.model.{path}.lora_B.weight"].to(dt), scale)
                if path not in hooked[precision]:
                    mods[path].register_forward_hook(hook(path))
                    hooked[precision].add(path)
        current[precision] = ad
        try:
            logits = m(input_ids=torch.as_tensor(np.asarray(ids), device=device)[None]).logits[0, -1]
            return torch.log_softmax(logits.double(), -1).cpu().numpy()
        finally:
            current[precision] = {}
    return score


# ---- command line ------------------------------------------------------------------------------------------

def _tokenizer(model_id: str):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id)


def _vocab(tok) -> np.ndarray:
    from .loadgen.prompts import ordinary_token_ids
    return ordinary_token_ids(tok)


def _catalogs(matrix: dict, need_tables: bool = True) -> dict:
    out = {}
    for prof in sorted({c["profile"] for c in matrix["cells"]}):
        d = REPO / next(c["adapters"] for c in matrix["cells"] if c["profile"] == prof)
        if not (d / "manifest.json").exists():
            raise SystemExit(f"catalog {d} is missing: run scripts/p0/server.sh setup")
        t = d / TABLE
        if need_tables and not t.exists():
            raise SystemExit(f"{t} is missing: run `python -m bench.p0real tables`")
        out[prof] = (d, json.loads(t.read_text()) if t.exists() else None)
    return out


def smoke_matrix(matrix: dict, seconds: float = 60.0) -> dict:
    """The same chain at a fraction of the time: per engine the T-32 reference (the matched rate needs both),
    one warm and one cold cell of the 128-adapter workload, reference setting, one seed. Numbers from it are
    not results."""
    m = copy.deepcopy(matrix)
    d = m["defaults"]
    d["duration_s"] = seconds
    d["warm"].update(window_s=20.0, max_windows=12)
    d["goodput"].update(duration=30, max_probes=5)
    d["probe_fraction"] = 0.10                           # short runs: enough probes for every probe class
    keep = []
    for c in m["cells"]:
        if c["profile"] != "census" or c["setting"] != m["cells"][0]["setting"]:
            continue
        if (c["workload"] == "t32" and c["state"] == "warm") or (c["workload"] == "n128" and (c["state"] == "warm" or c["id"].endswith("-cold-s0"))):
            c["seeds"] = c["seeds"][:1]
            keep.append(c)
    m["cells"], m["name"] = keep, "p0-smoke"
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["tables", "smoke", "run", "headline", "plan"])
    ap.add_argument("--matrix", type=Path, default=REPO / "matrices" / "p0.json")
    ap.add_argument("--stage", type=int)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "p0")
    ap.add_argument("--smoke-seconds", type=float, default=60.0)
    a = ap.parse_args(argv)
    matrix = json.loads(a.matrix.read_text())
    model_id = matrix["defaults"]["base_model"]
    if a.cmd == "plan":
        m = smoke_matrix(matrix, a.smoke_seconds)
        print(json.dumps({"smoke_cells": [c["id"] for c in m["cells"]],
                          "stage_cells": {s: sum(1 for c in matrix["cells"] if c.get("stage") == s) for s in (1, 2)}}, indent=1))
        return
    if a.cmd == "headline":
        print(json.dumps(headline(matrix, EventLog(a.out / "events.jsonl")), indent=1))
        return
    tok = _tokenizer(model_id)
    vocab = _vocab(tok)
    if a.cmd == "tables":
        probe_len = matrix["defaults"]["input_len"]
        for prof, (d, old) in _catalogs(matrix, need_tables=False).items():
            man = load_manifest(d)
            if old and old.get("catalog_hash") == man["catalog_hash"] and old.get("probe_len") == probe_len:
                print(f"{prof}: table is current", flush=True)
                continue
            t0 = time.time()
            table = K.build_table(man, vocab, probe_len, hf_scorer(model_id, d))
            (d / TABLE).write_text(json.dumps(table) + "\n")
            print(json.dumps({"profile": prof, "adapters": len(table["entries"]), "seconds": round(time.time() - t0),
                              "tolerance": table["tolerance"]}, indent=1), flush=True)
        return
    if a.cmd == "smoke":
        matrix, out = smoke_matrix(matrix, a.smoke_seconds), a.out.parent / "p0-smoke" / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    else:
        out = a.out
    out.mkdir(parents=True, exist_ok=True)
    text_ids = K.token_texts(tok, range(len(tok)))
    events = EventLog(out / "events.jsonl")
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    res = run_matrix(matrix, lambda c: EngineDriver(c, matrix, out, text_ids), _catalogs(matrix), vocab, events, out,
                     stage=None if a.cmd == "smoke" else a.stage, only=a.only, host_ram_bytes=ram)
    rows = [{"cell": k, "valid": r.get("valid"), "deferred": r.get("deferred"), "reasons": r.get("invalid_reasons", [])[:3]}
            for k, r in res.items()]
    print(json.dumps({"out": str(out), "cells": rows, "headline": headline(matrix, events)}, indent=1))
    if a.cmd == "smoke" and not all(r["valid"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
