"""vLLM and SGLang behind bench.p0run's Driver, and the command that runs matrices/p0.json on the GPU.

NOT YET RUN ON A GPU (written 2026-12-22). To confirm on the first smoke cell, as docs/P0.md lists:
the resolver environment of vLLM, the engines' load / evict log lines, top log-probabilities on SGLang's
streaming endpoint, and that the catalog's adapter_config.json is accepted.

    source env.sh
    .venv-bench/bin/python -m bench.p0engine matrices/p0.json --stage 1 --deadline 21:35

Registration (named in every row):
  load_api   every adapter is registered through the engine's load endpoint before the clock starts. On
             vLLM that reads the adapter into the host cache, so the catalog is not cold: cold cells there
             use
  resolver   vLLM's filesystem resolver: an unknown model name is looked up as a directory under the
             catalog and loaded on the request path.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

from . import guard as G
from . import p0 as P
from .engines.base import EngineConfig, make_engine
from .loadgen.runner import run_plan
from .p0run import Driver, EventLog, run_matrix

GUARD = G.GuardThresholds()
RESOLVER_ENV = {"VLLM_PLUGINS": "lora_filesystem_resolver"}      # + VLLM_LORA_RESOLVER_CACHE_DIR=<catalog>


class EngineDriver(Driver):
    def __init__(self, matrix: dict, manifest: dict, catalog_dir: Path, results_root: Path):
        self.matrix, self.manifest, self.catalog_dir, self.results_root = matrix, manifest, Path(catalog_dir), Path(results_root)
        self.engine, self.run_dir, self.registration = None, None, None

    def start(self, cell, adapters):
        d, eng = self.matrix["defaults"], self.matrix["engines"][cell["engine"]]
        ec = EngineConfig(model=self.manifest["base_model"], max_lora_rank=self.manifest["max_rank"],
                          lora_target_modules=self.manifest["target_modules"])
        for k, v in {**d["engine_config"], **cell["engine_config"]}.items():
            setattr(ec, k, v)
        ec.engine_venv = eng.get("engine_venv")
        self.registration = eng["registration"]
        # slot loads and evictions are DEBUG lines on both engines (P.ENGINE_LOAD_PATTERNS, docs/P0.md "Engine facts")
        self.load_patterns = cell["engine"] if cell["engine"] in P.ENGINE_LOAD_PATTERNS else None
        if cell["engine"] == "vllm":
            ec.extra_env = {**ec.extra_env, "VLLM_LOGGING_LEVEL": "DEBUG"}
        elif cell["engine"] == "sglang":
            ec.extra_args = [*ec.extra_args, "--log-level", "debug"]
        if self.registration == "resolver":
            ec.extra_env = {**ec.extra_env, **RESOLVER_ENV, "VLLM_LORA_RESOLVER_CACHE_DIR": str(self.catalog_dir.resolve())}
        self.run_dir = self.results_root / f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{cell['engine']}_p0-{cell['id']}"
        self.run_dir.mkdir(parents=True, exist_ok=False)
        self.engine = make_engine(cell["engine"], ec, self.run_dir)
        cal = G.calibrate(GUARD)
        if cal["tripped"]:
            raise G.CellSkip("pre-launch guard: " + "; ".join(cal["reasons"]))
        self.engine.info["guard_calibration"] = cal
        self.engine.launch()
        self.engine.wait_ready()
        if self.registration == "load_api":
            self.engine.register_adapters(adapters)
        self.base_url = self.engine.base_url
        self.engine.info["guard_ref_used_mib"] = max(x["used_mib"] for x in G.idle_window(GUARD))

    def stop(self):
        if self.engine is None:
            return
        self.engine.shutdown()
        (self.run_dir / "engine.json").write_text(json.dumps(self.engine.info, indent=1, default=str))

    def model_field(self, adapter):
        return self.engine.model_field(adapter)

    def request_fields(self):
        return self.engine.extra_request_fields() or None

    def log_lines(self):
        log = self.run_dir / self.engine.log_name
        return log.read_text(errors="replace").splitlines() if log.exists() else []

    def describe(self):
        i = self.engine.info
        return {"engine": self.engine.name, "version": self.matrix["engines"][self.engine.name]["version"],
                "cmd": i.get("cmd"), "env": i.get("env_overrides"), "registration": self.registration,
                "prefix_cache": "off", "knobs": i.get("mapped_knobs"), "run_dir": str(self.run_dir)}

    def run(self, plan, spec):
        pre = G.idle_window(GUARD)
        mon = G.Monitor(engine_pgid=self.engine.proc.pid if self.engine.proc else None)
        mon.start()
        try:
            recs, meta = asyncio.run(run_plan(plan, spec, self.base_url, self.model_field, self.request_fields()))
        finally:
            mon.stop()
        post = G.idle_window(GUARD)
        v = G.evaluate(pre + mon.gpu + post, ref_used_mib=self.engine.info.get("guard_ref_used_mib"),
                       swing_mib=self.engine.info["guard_calibration"]["swing_mib"], th=GUARD, idle_windows=[pre, post])
        return recs, meta, ["foreign-load guard: " + r for r in v["reasons"]] if v["tripped"] else []


def main(argv=None):
    from transformers import AutoTokenizer

    from .catalog import load_manifest, verify
    from .loadgen.prompts import ordinary_token_ids
    from .repo_env import REPO, require_repo_env
    require_repo_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("matrix", type=Path)
    ap.add_argument("--stage", type=int)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--deadline", help="local HH:MM; no cell starts that the estimate says would end after it")
    a = ap.parse_args(argv)
    matrix = json.loads(a.matrix.read_text())
    catalogs, manifests = {}, {}
    for profile in {c["profile"] for c in matrix["cells"]}:
        cdir = REPO / next(c["adapters"] for c in matrix["cells"] if c["profile"] == profile)
        print(profile, json.dumps(verify(cdir, check_hashes=False)), flush=True)
        manifests[profile] = load_manifest(cdir)
        catalogs[profile] = (cdir, json.loads((cdir / "canary.json").read_text()))
    vocab = ordinary_token_ids(AutoTokenizer.from_pretrained(matrix["defaults"]["base_model"]))
    events = EventLog(a.matrix.parent / f"{matrix['name']}.events.jsonl")
    res = run_matrix(matrix, lambda c: EngineDriver(matrix, manifests[c["profile"]], catalogs[c["profile"]][0], REPO / "results"),
                     catalogs, vocab, events, REPO / "results", stage=a.stage, only=a.only, deadline=a.deadline)
    print(json.dumps({k: {"valid": v["valid"], "reasons": v["invalid_reasons"][:3], "deferred": v.get("deferred")}
                      for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
