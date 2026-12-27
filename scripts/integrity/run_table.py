#!/usr/bin/env python3
"""The six swaps on the running engines (docs/INTEGRITY.md): refused, or answered, and whose answer. Needs the GPU.

    source env.sh
    .venv-bench/bin/python scripts/integrity/run_table.py run --catalog adapters/p0-smoke-census-128 --out results/integrity/<stamp>
    .venv-bench/bin/python scripts/integrity/run_table.py table results/integrity/<stamp>

Engines are started as bench/p0engine.py starts them for the reference setting of matrices/p0.json (same flags,
13 GiB, prefix cache off), plus only what a way needs: the adapters named at start, or vLLM's filesystem
resolver. Ways: start (the adapter is named on the command line: one process per case, since a refusal there
ends the process), load (the engine's load call while it runs), resolver (vLLM: the first request for the name).
Every step is one line of <out>/records.jsonl. Probes are single requests; nothing is timed.

Before every engine start: no pilot run may be going (a process of bench.p0engine) and --min-free-gib of GPU
memory must be free, else the run stops with exit code 3. The source catalog is only read; the swap folders are
made new for every process under --work and removed after it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from bench import canary as K  # noqa: E402
from bench import catalog as C  # noqa: E402
from bench import integrity as I  # noqa: E402
from bench.engines.base import EngineConfig, EngineError, http, make_engine  # noqa: E402

SIBLING = "Qwen/Qwen3-1.7B-Base"
OTHER = ("Qwen/Qwen3-0.6B", {"hidden_size": 1024, "intermediate_size": 3072, "num_hidden_layers": 28,
                             "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128})
SETTING = {"max_loras": 16, "max_cpu_loras": 128}               # the reference setting s16-h128 of matrices/p0.json
RESOLVER_ENV = {"VLLM_PLUGINS": "lora_filesystem_resolver"}
SGLANG_PROBE_FIELDS = {"logprobs": K.K_REQUEST, "skip_special_tokens": False}
ORDER = ["control", "s1a", "s1b", "s2", "s4", "s5a", "s5b", "s6a", "s6b", "s3"]
OUT_TOKENS = 4


class Stop(SystemExit):
    pass


def gate(min_free_gib: float) -> dict:
    """Refuse to start an engine next to a pilot run or with too little memory free. Returns what was seen."""
    p0 = subprocess.run(["pgrep", "-f", "bench.p0engine"], capture_output=True, text=True).stdout.split()
    if p0:
        raise Stop(f"a pilot run is going (bench.p0engine, pid {p0}): stopped")
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
                                  text=True).strip().splitlines()[0]
    free, util = (int(x) for x in out.split(","))
    if free < min_free_gib * 1024:
        raise Stop(f"{free} MiB of GPU memory free, {min_free_gib:g} GiB required before an engine starts: stopped")
    return {"free_mib": free, "util_pct": util}


def log_error(path: Path, limit: int = 900) -> str:
    """The engine's own words for a refusal: the last error lines of its log."""
    if not path.exists():
        return ""
    hits = [ln.strip() for ln in path.read_text(errors="replace").splitlines()
            if re.search(r"\b\w*(Error|Exception)\b", ln) and "Traceback" not in ln and "DEBUG" not in ln]
    seen, out = set(), []
    for ln in reversed(hits):
        ln = re.sub(r"^\(?[A-Za-z_ ]*pid=\d+\)?\s*", "", ln)
        if ln not in seen:
            seen.add(ln)
            out.append(ln)
        if len(out) == 3:
            break
    return " | ".join(reversed(out))[:limit]


class Run:
    def __init__(self, a):
        from transformers import AutoTokenizer

        from bench.loadgen.prompts import ordinary_token_ids
        self.a = a
        self.matrix = json.loads((REPO / "matrices/p0.json").read_text())
        self.catalog = (REPO / a.catalog).resolve()
        self.manifest = C.load_manifest(self.catalog)
        self.table = json.loads((self.catalog / "canary.json").read_text())
        if self.table.get("underpowered") or self.table["catalog_hash"] != self.manifest["catalog_hash"]:
            raise SystemExit("the catalog's canary table is underpowered or belongs to another catalog")
        base = self.manifest["base_model"]
        tok = AutoTokenizer.from_pretrained(base)
        self.vocab = ordinary_token_ids(tok)
        self.text_parse = K.text_parser(K.token_texts(tok, range(len(tok))))
        from huggingface_hub import snapshot_download
        self.unembed, self.norm = C.model_unembedding(Path(snapshot_download(base, local_files_only=True)))
        small = sorted(self.manifest["entries"], key=lambda e: (e["rank"], e["index"]))[:len(I.CASES) + 1]
        self.sources = {c: e["name"] for c, e in zip([*I.CASES, "s4-donor"], small)}
        self.out = Path(a.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.work = (REPO / a.work).resolve()
        self.margin = self.table["tolerance"]["margin_nats"]
        self.engine = self.plan = self.root = self.ctx = None
        self.bases = {}

    # ---- records -------------------------------------------------------------------------------------------
    def rec(self, case: str, step: str, word: str, **more):
        r = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **self.ctx, "case": case, "step": step,
             "word": word, **more}
        with open(self.out / "records.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
        print(f"  {self.ctx['engine']:6} {self.ctx['way']:8} r{self.ctx['repeat']} {case:8} {step:28} {word:8} "
              f"{str(more.get('text') or more.get('why') or '')[:150]}", flush=True)

    # ---- one engine process --------------------------------------------------------------------------------
    def new_set(self, tag: str) -> Path:
        self.root = self.work / tag
        if self.root.exists():
            shutil.rmtree(self.root)
        self.plan = I.build_set(self.root, self.catalog, self.table, self.sources, self.unembed, self.norm,
                                SIBLING, OTHER[0], OTHER[1])
        return self.root

    def start(self, name: str, tag: str, at_start: list[str] = (), resolver: bool = False, prefix_cache: bool = False) -> str | None:
        """Start an engine. Returns None when it is ready, else the engine's error text (it did not start)."""
        seen = gate(self.a.min_free_gib)
        d, eng = self.matrix["defaults"], self.matrix["engines"][name]
        ec = EngineConfig(model=self.manifest["base_model"], max_lora_rank=self.manifest["max_rank"],
                          lora_target_modules=self.manifest["target_modules"])
        for k, v in {**d["engine_config"], **SETTING}.items():
            setattr(ec, k, v)
        ec.engine_venv = eng.get("engine_venv")
        named = [f"{n}={self.root / n}" for n in at_start]
        if name == "vllm":
            ec.extra_env = {"VLLM_LOGGING_LEVEL": "DEBUG", "HF_HUB_OFFLINE": "0"}      # as the pilot's vLLM cells
            if resolver:
                ec.extra_env.update(RESOLVER_ENV, VLLM_LORA_RESOLVER_CACHE_DIR=str(self.root))
            ec.extra_args = ["--lora-modules", *named] if named else []
        else:
            ec.extra_args = ["--log-level", "debug", *(["--lora-paths", *named] if named else [])]
        run_dir = self.out / tag
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "plan.json").write_text(json.dumps(self.plan, indent=1))
        self.engine = make_engine(name, ec, run_dir)
        if prefix_cache:                                  # the engine's default, which the pilot turns off
            build = self.engine.build_cmd
            self.engine.build_cmd = lambda mem: [x for x in build(mem) if x not in ("--no-enable-prefix-caching", "--disable-radix-cache")]
        self.ctx.update(run_dir=tag, gpu_before=seen, prefix_cache="on" if prefix_cache else "off")
        self.bases = {}
        try:
            self.engine.launch()
            self.engine.wait_ready(timeout=900)
        except EngineError as e:
            text = log_error(run_dir / self.engine.log_name) or str(e)
            self.stop()
            return text
        return None

    def stop(self):
        if self.engine is not None:
            self.engine.shutdown()
            (self.out / self.ctx["run_dir"] / "engine.json").write_text(json.dumps(self.engine.info, indent=1, default=str))
            self.engine = None

    def alive(self) -> bool:
        """The engine's process runs and its HTTP server answers (SGLang's launcher can outlive its server)."""
        e = self.engine
        return e is not None and e.proc is not None and e.proc.poll() is None and e.health()

    def gone(self, wait_s: float = 20.0) -> str | None:
        """After a call that got no HTTP answer: did the engine stop serving? Its last error lines, or None."""
        t0 = time.time()
        while time.time() - t0 < wait_s:
            if not self.alive():
                return log_error(self.out / self.ctx["run_dir"] / self.engine.log_name) or "the engine stopped serving"
            time.sleep(1)
        return None

    # ---- calls ---------------------------------------------------------------------------------------------
    def call(self, path: str, body: dict, timeout: float = 300) -> tuple[int, str]:
        try:
            return http("POST", f"{self.engine.base_url}{path}", body, timeout=timeout)
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            return 0, f"no answer: {e!r}"

    def load(self, name: str, path: Path, **more) -> tuple[int, str]:
        p = "/v1/load_lora_adapter" if self.engine.name == "vllm" else "/load_lora_adapter"
        return self.call(p, {"lora_name": name, "lora_path": str(path), **more})

    def unload(self, name: str) -> tuple[int, str]:
        p = "/v1/unload_lora_adapter" if self.engine.name == "vllm" else "/unload_lora_adapter"
        return self.call(p, {"lora_name": name})

    def ask(self, name: str | None, probe: dict, prompt=None, n_out: int = OUT_TOKENS):
        """(HTTP status, top log-probabilities of the first token or None, error text)."""
        ids = prompt if prompt is not None else K.probe_ids(self.table["seed"], probe["index"], self.vocab,
                                                            self.table["probe_len"], probe["variant"])
        sg = self.engine.name == "sglang"
        body = {"model": self.engine.model_field(name), "prompt": [int(x) for x in ids], "max_tokens": n_out,
                "min_tokens": n_out, "ignore_eos": True, "temperature": 0.0, **(self.engine.extra_request_fields() or {}),
                **(SGLANG_PROBE_FIELDS if sg else K.REQUEST_FIELDS)}
        status, raw = self.call("/v1/completions", body, timeout=300)
        if status != 200:
            return status, None, raw[:900]
        try:
            obj = json.loads(raw)
        except ValueError:
            return status, None, raw[:300]
        return status, (self.text_parse if sg else K.parse_top_logprobs)(obj), ""

    def base(self, probe: dict):
        key = (probe["index"], probe["variant"])
        if key not in self.bases:
            self.bases[key] = self.ask(None, probe)[1]
        return self.bases[key]

    def read(self, cid: str, step: str = "answer", **more) -> str:
        """Ask under the case's name and write the word."""
        c = self.plan["cases"][cid]
        status, top, text = self.ask(cid, c["probe"])
        if status != 200:
            died = self.gone() if status == 0 else None
            self.rec(cid, step, "refused", http=status, text=text + (f" | {died}" if died else ""), at="request",
                     exited=bool(died), hash_check=c["hash_check"], **more)
            return "refused"
        dt = db = None
        if c.get("donor"):
            dt, db = self.ask(cid, c["donor"]["probe"])[1], self.base(c["donor"]["probe"])
        word, why = I.read_case(c, self.margin, top, self.base(c["probe"]), dt, db)
        self.rec(cid, step, word, why=why, expected=c["expected_token"], hash_check=c["hash_check"],
                 top=sorted(top.items(), key=lambda kv: -kv[1])[:5] if top else None, **more)
        return word

    # ---- swap 3 ----------------------------------------------------------------------------------------------
    def swap3(self, way: str):
        """s3 is loaded as version A and has answered. Replace, ask; the engine's own calls, ask; and back."""
        path, vllm = self.root / "s3", self.engine.name == "vllm"
        I.renew(self.root, self.plan, "A'")
        self.read("s3", "3a replaced, no call")
        if way == "resolver":
            st, tx = self.unload("s3")
            self.read("s3", "3b unload, resolved again", call={"unload": [st, tx[:300]]})
        else:
            st, tx = self.load("s3", path)
            self.read("s3", "3 same-name load, no unload", call={"load": [st, tx[:300]]})
            u, l = self.unload("s3"), self.load("s3", path)
            self.read("s3", "3b unload + load", call={"unload": [u[0], u[1][:300]], "load": [l[0], l[1][:300]]})
        I.renew(self.root, self.plan, "A")
        self.read("s3", "3a replaced back, no call")
        if vllm and way != "resolver":
            st, tx = self.load("s3", path, load_inplace=True)
            self.read("s3", "3c load_inplace", call={"load": [st, tx[:300]]})
        if vllm and self.a.evict:                 # with the resolver the engine is stale at this point: no new replacement
            self.evict(way, replace=way != "resolver")

    def evict(self, way: str, replace: bool = True):
        """vLLM keeps max_cpu_loras adapters in host memory, least recently used out first. With the engine
        holding a version the disk no longer has (replace: make it so and ask), use that many other adapters
        (the catalog's own, only read), ask s3 again: no call names s3 in between."""
        if replace:
            I.renew(self.root, self.plan, "A'")
            if self.read("s3", "3e replaced, before other adapters") == "refused":
                return
        names = self.manifest["adapters"][:SETTING["max_cpu_loras"]]
        short, bad = self.vocab[:16], 0
        t0 = time.time()
        for n in names:
            fill = f"fill-{n}"
            if way == "resolver":
                link = self.root / fill
                if not link.exists():
                    link.symlink_to(self.catalog / n, target_is_directory=True)
            elif self.load(fill, self.catalog / n)[0] != 200:
                bad += 1
                continue
            bad += self.ask(fill, None, prompt=short, n_out=1)[0] != 200
        self.read("s3", "3e after 128 other adapters", fillers={"used": len(names), "failed": bad, "seconds": round(time.time() - t0, 1)})

    # ---- the ways --------------------------------------------------------------------------------------------
    def control_ok(self) -> bool:
        return self.read("control", "control") == "right"

    def way_start(self, name: str, k: int, cases: list[str]):
        for cid in cases:
            self.ctx = {"engine": name, "way": "start", "repeat": k}
            tag = f"{name}-start-r{k}-{cid}"
            self.new_set(tag)
            err = self.start(name, tag, at_start=sorted({"control", cid}))
            try:
                if err is not None:
                    self.rec(cid, "answer", "refused", text=err, at="start", hash_check=self.plan["cases"][cid]["hash_check"])
                    continue
                if cid != "control":
                    self.control_ok()
                self.read(cid, "control" if cid == "control" else "answer")
                if cid == "s3":
                    self.swap3("start")
            finally:
                self.stop()
                shutil.rmtree(self.root, ignore_errors=True)

    def way_running(self, name: str, way: str, k: int, cases: list[str], prefix_cache: bool = False):
        self.ctx = {"engine": name, "way": way, "repeat": k}
        todo, part = list(cases), 0
        while todo:
            tag = f"{name}-{way}-r{k}" + (f"-p{part}" if part else "")
            self.new_set(tag)
            err = self.start(name, tag, resolver=way == "resolver", prefix_cache=prefix_cache)
            if err is not None:
                raise SystemExit(f"{name} did not start without any adapter: {err}")
            try:
                while todo:
                    cid = todo.pop(0)
                    c = self.plan["cases"][cid]
                    if way == "load":
                        st, tx = self.load(cid, self.root / cid)
                        if st != 200:
                            died = self.gone() if st == 0 else None
                            self.rec(cid, "answer", "refused", http=st, text=tx[:900] + (f" | {died}" if died else ""),
                                     at="load", exited=bool(died), hash_check=c["hash_check"])
                            if not died:
                                after = self.ask(cid, c["probe"])
                                self.rec(cid, "request after a refused load", "refused" if after[0] != 200 else "answered",
                                         http=after[0], text=after[2])
                    if way != "load" or st == 200:
                        self.read(cid, "control" if cid == "control" else "answer")
                        if cid == "s3":
                            self.swap3(way)
                    if not self.alive():              # the rest of the cases get a new process
                        self.rec(cid, "engine", "exited", text=log_error(self.out / tag / self.engine.log_name))
                        break
            finally:
                self.stop()
                shutil.rmtree(self.root, ignore_errors=True)
            part += 1

    # ---- the prefix cache (not the pilot's setting) ----------------------------------------------------------
    def way_cache(self, name: str, k: int, on: bool):
        """A renewed adapter and the engine's prefix cache. Versions P and Q differ in every layer (no canary).
        Under the name v the engine answers prompt X with P; the files become Q; the engine's own call; X again.
        The answer is compared with Q's and P's answers to X under names of their own (same files, other folder),
        which share no cached prefix with v. Then the same on a prompt the name never saw."""
        self.ctx = {"engine": name, "way": "cache-on" if on else "cache-off", "repeat": k}
        tag = f"{name}-cache-{'on' if on else 'off'}-r{k}"
        self.root = self.work / tag
        if self.root.exists():
            shutil.rmtree(self.root)
        src = self.catalog / self.sources["control"]
        for folder, rev in (("v", 0), ("refP", 0), ("refQ", 1), ("_staged/v", 1)):
            I.plain_version(src, self.root / folder, self.manifest, rev, b_std=self.a.b_std)
        self.plan = {"format": "mlora-integrity-cache/1", "b_std": self.a.b_std, "listed": {f: I.listed(self.root / f) for f in ("refP", "refQ")}}
        err = self.start(name, tag, prefix_cache=on)
        if err is not None:
            raise SystemExit(f"{name} did not start: {err}")
        try:
            v = self.root / "v"
            loads = {n: self.load(n, self.root / n)[0] for n in ("v", "refP", "refQ")}
            X, Y = (K.probe_ids(self.table["seed"], 1 << 19, self.vocab, self.table["probe_len"], i) for i in (0, 1))
            ask = lambda n, p: self.ask(n, None, prompt=p)[1]                      # noqa: E731
            old_x, old_x2 = ask("v", X), ask("v", X)                               # the second is answered from v's own cache
            p_x, q_x, base_x = ask("refP", X), ask("refQ", X), ask(None, X)
            if not all((old_x, old_x2, p_x, q_x, base_x)):
                self.rec("v", "cache: setup", "refused", text=f"loads {loads}; an answer is missing")
                return
            power = {"P_vs_Q": I.same_answer(p_x, q_x)[1], "v_vs_refP": I.same_answer(old_x, p_x)[1],
                     "v_twice": I.same_answer(old_x, old_x2)[1], "Q_vs_base": I.same_answer(q_x, base_x)[1]}
            ok = not I.same_answer(p_x, q_x)[0] and I.same_answer(old_x, p_x)[0] and I.same_answer(old_x, old_x2)[0]
            self.rec("v", "cache: versions tell apart", "right" if ok else "garbage", why=power)
            # renew to Q, the engine's unload and load, the same prompt again
            os.replace(self.root / "_staged/v" / I.WEIGHTS, v / I.WEIGHTS)
            u, l = self.unload("v"), self.load("v", v)
            got = ask("v", X)
            w, why = I.which_version(got, q_x, p_x)
            self.rec("v", "cache: unload + load, same prompt", w, why=why, call={"unload": [u[0], u[1][:200]], "load": [l[0], l[1][:200]]},
                     hash_check=I.check(v, self.plan["listed"]["refQ"]))
            w, why = I.which_version(ask("v", Y), ask("refQ", Y), ask("refP", Y))
            self.rec("v", "cache: unload + load, new prompt", w, why=why)
            if name == "vllm":                           # Y is now cached under v with Q; back to P with load_inplace
                I._write(v, I.WEIGHTS, (self.root / "refP" / I.WEIGHTS).read_bytes())
                st, tx = self.load("v", v, load_inplace=True)
                w, why = I.which_version(ask("v", Y), ask("refP", Y), ask("refQ", Y))
                self.rec("v", "cache: load_inplace, same prompt", w, why=why, call={"load": [st, tx[:200]]},
                         hash_check=I.check(v, self.plan["listed"]["refP"]))
        finally:
            self.stop()
            shutil.rmtree(self.root, ignore_errors=True)

    def run(self):
        a = self.a
        if a.cmd == "cache":
            for name in a.engines:
                for k in range(a.first_repeat, a.first_repeat + a.repeats):
                    for on in (True, False):
                        print(f"== {name} prefix cache {'on' if on else 'off'} repeat {k}", flush=True)
                        self.way_cache(name, k, on)
            return
        (self.out / "sources.json").write_text(json.dumps({"catalog": a.catalog, "catalog_hash": self.manifest["catalog_hash"],
                                                           "sources": self.sources, "margin_nats": self.margin}, indent=1))
        cases = [c for c in ORDER if not a.cases or c in a.cases]
        for name in a.engines:
            for k in range(a.first_repeat, a.first_repeat + a.repeats):
                for way in a.ways:
                    if way == "resolver" and name != "vllm":
                        continue
                    print(f"== {name} {way} repeat {k}", flush=True)
                    if way == "start":
                        self.way_start(name, k, cases)
                    else:
                        self.way_running(name, way, k, cases)


# ---- the table -----------------------------------------------------------------------------------------------

def table(out: Path) -> str:
    recs = [json.loads(ln) for ln in (Path(out) / "records.jsonl").read_text().splitlines() if ln.strip()]
    cells = {}
    for r in recs:
        if r["step"] in ("control", "engine", "request after a refused load") and r["case"] != "control":
            continue
        word = "refused: engine exits" if r["word"] == "refused" and r.get("exited") else r["word"]
        cells.setdefault((r["engine"], r["way"], r["case"], r["step"]), []).append((r["repeat"], word))
    ways = ["start", "resolver", "load", "cache-on", "cache-off"]
    cols = sorted({(e, w) for e, w, _, _ in cells}, key=lambda x: (x[0] != "vllm", ways.index(x[1])))
    rows = []
    for cid in [*ORDER, "v"]:
        for step in sorted({s for (_, _, c, s) in cells if c == cid}, key=lambda s: (s != "answer", s)):
            line = [cid, I.CASES[cid][0] or "" if cid in I.CASES else 3, step]
            for e, w in cols:
                got = cells.get((e, w, cid, step))
                if got and cid == "control" and len({x for _, x in got}) == 1:      # many per repeat, all the same
                    got = got[:1] * len({k for k, _ in got})
                line.append(I.agree([w for _, w in sorted(got)]) + f" ({len(got)})" if got else "")
            rows.append(line)
    head = ["case", "swap", "step", *[f"{e} {w}" for e, w in cols]]
    out_lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out_lines += ["| " + " | ".join(str(x) for x in ln) + " |" for ln in rows]
    return "\n".join(out_lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--catalog", default="adapters/p0-smoke-census-128", help="a catalog with its canary.json; only read")
    r.add_argument("--out", required=True)
    r.add_argument("--work", default="adapters/integrity-work", help="where the swap folders are made (and removed)")
    r.add_argument("--engines", nargs="+", default=["vllm", "sglang"])
    r.add_argument("--ways", nargs="+", default=["load", "resolver", "start"], choices=["start", "load", "resolver"])
    r.add_argument("--repeats", type=int, default=3)
    r.add_argument("--first-repeat", type=int, default=1)
    r.add_argument("--cases", nargs="*")
    r.add_argument("--min-free-gib", type=float, default=20.0)
    r.add_argument("--no-evict", dest="evict", action="store_false", help="skip the host-cache eviction step of swap 3 (vLLM)")
    c = sub.add_parser("cache", help="swap 3 with versions that differ everywhere, prefix cache on and off")
    for x in (c,):
        x.add_argument("--catalog", default="adapters/p0-smoke-census-128")
        x.add_argument("--out", required=True)
        x.add_argument("--work", default="adapters/integrity-work")
        x.add_argument("--engines", nargs="+", default=["vllm", "sglang"])
        x.add_argument("--repeats", type=int, default=3)
        x.add_argument("--first-repeat", type=int, default=1)
        x.add_argument("--min-free-gib", type=float, default=20.0)
        x.add_argument("--b-std", type=float, default=0.05, help="size of the plain versions' B (the catalog's is 0.02)")
    t = sub.add_parser("table")
    t.add_argument("out", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "table":
        print(table(a.out))
        return
    from bench.repo_env import require_repo_env
    require_repo_env()
    run = Run(a)
    try:
        run.run()
    except Stop as e:
        print(str(e), flush=True)
        raise SystemExit(3)
    finally:
        run.stop()
    print(table(run.out))


if __name__ == "__main__":
    main()
