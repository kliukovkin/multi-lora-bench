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
import copy
import json
import os
import subprocess
import time
from pathlib import Path

from . import canary as K
from . import guard as G
from . import p0 as P
from .catalog import WEIGHTS
from .engines.base import EngineConfig, make_engine
from .loadgen.runner import run_plan
from .p0run import Driver, EventLog, Unservable, headline, run_matrix

GUARD = G.GuardThresholds()
# + VLLM_LORA_RESOLVER_CACHE_DIR=<catalog>. The resolver's internal adapter id is abs(hash(name)) of the server
# process (v0.35.0, plugins/lora_resolvers/filesystem_resolver.py); with a fixed hash seed the driver computes the
# same ids and can read the load / evict log lines, which carry the id only.
RESOLVER_ENV = {"VLLM_PLUGINS": "lora_filesystem_resolver", "PYTHONHASHSEED": "0"}
HOST_RAM_SHARE = 0.75        # SGLang: share of physical memory a loaded catalog may take
SGLANG_PROBE_FIELDS = {"logprobs": K.K_REQUEST}     # token texts come back; canary.text_parser maps them to ids


def resolver_ids(python, names: list[str]) -> dict[str, str]:
    """id -> name, with abs(hash(name)) as the engine's interpreter computes it under PYTHONHASHSEED=0."""
    code = "import sys,json;print(json.dumps({str(abs(hash(n))):n for n in json.load(sys.stdin)}))"
    out = subprocess.run([str(python), "-c", code], input=json.dumps(names), text=True, capture_output=True, check=True,
                         env={**os.environ, "PYTHONHASHSEED": "0"})
    return json.loads(out.stdout)


class EngineDriver(Driver):
    def __init__(self, matrix: dict, manifest: dict, catalog_dir: Path, results_root: Path, text_ids: dict | None = None):
        self.matrix, self.manifest, self.catalog_dir, self.results_root = matrix, manifest, Path(catalog_dir), Path(results_root)
        self.engine, self.run_dir, self.registration = None, None, None
        self.text_ids, self._ids, self._row = text_ids, None, {}

    def config(self, cell, adapters) -> EngineConfig:
        d, eng = self.matrix["defaults"], self.matrix["engines"][cell["engine"]]
        ec = EngineConfig(model=self.manifest["base_model"], max_lora_rank=self.manifest["max_rank"],
                          lora_target_modules=self.manifest["target_modules"])
        for k, v in {**d["engine_config"], **cell["engine_config"]}.items():
            setattr(ec, k, v)
        ec.engine_venv = eng.get("engine_venv")
        self.registration = eng["registration"]
        self._row = {"host_cap_asked": ec.max_cpu_loras, "host_cap_used": ec.max_cpu_loras}
        if cell["engine"] == "sglang":
            # SGLang (v0.5.23 and v1.0.1) serves only adapters loaded in host memory and unloads the surplus above
            # the cap, which a request then cannot name: the cap must be the catalog. The matrix's host setting
            # therefore applies to vLLM only, and the row says what was used.
            ec.max_cpu_loras = max(ec.max_cpu_loras, len(adapters))
            self._row.update(host_cap_used=ec.max_cpu_loras, note="every adapter is in host memory before the clock "
                             "starts; cold means cold for the GPU slots, not for the disk")
            need = sum(Path(p, WEIGHTS).stat().st_size for p in adapters.values())
            ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            if need > HOST_RAM_SHARE * ram:
                raise Unservable(f"SGLang keeps every loaded adapter in host memory: this catalog is {need / 2**30:.1f} GiB, "
                                 f"the host has {ram / 2**30:.1f} GiB and {HOST_RAM_SHARE:.0%} of it is the limit")
        return ec

    def start(self, cell, adapters):
        ec = self.config(cell, adapters)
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
        elif cell["engine"] == "vllm":
            self._ids = resolver_ids(self.engine.python, list(adapters))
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
        f = dict(self.engine.extra_request_fields() or {})
        if self.engine.name == "sglang":
            f["_probe_fields"] = SGLANG_PROBE_FIELDS
        return f or None

    def id_names(self):
        return self._ids

    def log_lines(self):
        log = self.run_dir / self.engine.log_name
        return log.read_text(errors="replace").splitlines() if log.exists() else []

    def describe(self):
        i = self.engine.info
        return {"engine": self.engine.name, "version": self.matrix["engines"][self.engine.name]["version"],
                "cmd": i.get("cmd"), "env": i.get("env_overrides"), "registration": self.registration,
                "prefix_cache": "off", "knobs": i.get("mapped_knobs"), "run_dir": str(self.run_dir), **self._row}

    def run(self, plan, spec):
        pre = G.idle_window(GUARD)
        mon = G.Monitor(engine_pgid=self.engine.proc.pid if self.engine.proc else None)
        mon.start()
        try:
            parse = K.text_parser(self.text_ids) if self.engine.name == "sglang" and self.text_ids else None
            recs, meta = asyncio.run(run_plan(plan, spec, self.base_url, self.model_field, self.request_fields(),
                                              parse_probe=parse))
        finally:
            mon.stop()
        post = G.idle_window(GUARD)
        v = G.evaluate(pre + mon.gpu + post, ref_used_mib=self.engine.info.get("guard_ref_used_mib"),
                       swing_mib=self.engine.info["guard_calibration"]["swing_mib"], th=GUARD, idle_windows=[pre, post])
        return recs, meta, ["foreign-load guard: " + r for r in v["reasons"]] if v["tripped"] else []


def smoke_matrix(matrix: dict, seconds: float = 60.0) -> dict:
    """The same chain at a fraction of the time: per engine the T-32 reference (the matched rate needs both)
    and one warm and one cold cell of the 128-adapter workload, reference setting, one seed. Its numbers are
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
        if (c["workload"] == "t32" and c["state"] == "warm") or (
                c["workload"] == "n128" and (c["state"] == "warm" or c["id"].endswith("-cold-s0"))):
            c["seeds"] = c["seeds"][:1]
            keep.append(c)
    m["cells"], m["name"] = keep, "p0-smoke"
    return m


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
    ap.add_argument("--smoke", action="store_true", help="six short cells on both engines; exit 1 unless all are valid")
    ap.add_argument("--headline", action="store_true", help="print goodput retained against T-32 from the event log")
    a = ap.parse_args(argv)
    matrix = json.loads(a.matrix.read_text())
    if a.headline:
        print(json.dumps(headline(matrix, EventLog(a.matrix.parent / f"{matrix['name']}.events.jsonl")), indent=1))
        return
    if a.smoke:
        matrix = smoke_matrix(matrix)
    catalogs, manifests = {}, {}
    for profile in {c["profile"] for c in matrix["cells"]}:
        cdir = REPO / next(c["adapters"] for c in matrix["cells"] if c["profile"] == profile)
        print(profile, json.dumps(verify(cdir, check_hashes=False)), flush=True)
        manifests[profile] = load_manifest(cdir)
        catalogs[profile] = (cdir, json.loads((cdir / "canary.json").read_text()))
    tok = AutoTokenizer.from_pretrained(matrix["defaults"]["base_model"])
    vocab = ordinary_token_ids(tok)
    text_ids = K.token_texts(tok, range(len(tok)))       # SGLang's completions endpoint keys logprobs by token text
    stamp = time.strftime("-%Y%m%dT%H%M%SZ", time.gmtime()) if a.smoke else ""
    events = EventLog(a.matrix.parent / f"{matrix['name']}{stamp}.events.jsonl")
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    res = run_matrix(matrix, lambda c: EngineDriver(matrix, manifests[c["profile"]], catalogs[c["profile"]][0], REPO / "results",
                                                    text_ids),
                     catalogs, vocab, events, REPO / "results", stage=None if a.smoke else a.stage, only=a.only,
                     host_ram_bytes=ram, deadline=a.deadline)
    print(json.dumps({k: {"valid": v["valid"], "reasons": v["invalid_reasons"][:3], "deferred": v.get("deferred")}
                      for k, v in res.items()}, indent=1))
    if a.smoke and not (res and all(v["valid"] for v in res.values())):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
