"""Logprob-based LoRA correctness check against HF PEFT (docs/DESIGN.md, "Correctness check").

    source env.sh
    .venv-bench/bin/python -m bench.correctness.check --engine vllm --tag corr
    .venv-bench/bin/python -m bench.correctness.check --engine sglang --tag corr
    .venv-bench/bin/python -m bench.correctness.check --engine sglang --deterministic --tag corr-determ
    # re-analyse saved engine logprobs (new results dir; the source run is untouched):
    .venv-bench/bin/python -m bench.correctness.check --from-run results/<dir> --tag corr-reanalysis

Phase 1 (engine up): teacher-forced scoring of fixed passages, isolated twice (noise) and all in
flight at once (mixed batch), plus greedy decode isolated and mixed. Phase 2: engine down, HF
reference in float32 (truth) and bfloat16 (numerical floor of a bf16 LoRA path) on the same tokens.
Phase 3: compare.

Prefill statistic: adapter delta  d(a) = lp(a) - lp(base)  on the same tokens, engine vs HF fp32,
residual = mean_t |d_engine(a) - d_hf(a)|. The delta cancels the engine's common-mode bf16 error on
the base model, so the test measures whether the *adapter* is applied correctly.
tolerance = max(k * max(engine repeat noise of d, engine base-model error vs HF fp32), abs_min), per
engine. (HF's own bf16-vs-fp32 error on d is reported as a reference for a correct bf16 implementation.)
Every correct item must be within tolerance AND closest to its own reference among all references
(identity). Negative controls (wrong adapter, base model, alpha x2 scaling bug) must exceed it.
A negative control on a passage/adapter pair whose effect size |d_hf| is < 2 x tolerance cannot be
decided and is reported as underpowered, not as a pass.
Decode statistic (different tokens per request, no base on the same tokens): absolute
mean_t |lp_engine - lp_hf_fp32(a)| over generated tokens, tolerance from the engine's base-model
absolute error and repeat noise, plus the same identity requirement over all references.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import traceback
from pathlib import Path

import numpy as np

from ..engines.base import ALL_LINEAR, EngineConfig, make_engine
from ..repo_env import REPO, require_repo_env
from ..results import new_run_dir, snapshot_env, write_json
from .engine_probe import run_jobs
from .hf_ref import hf_scores
from .passages import PASSAGES

MODEL = "Qwen/Qwen3-1.7B"
R16 = REPO / "adapters" / "qwen3-1.7b-r16-all-8"
MIXED = REPO / "adapters" / "qwen3-1.7b-mixed-20"
DECODE_PROMPT = 24
DECODE_N = 32


def pick_adapters() -> dict[str, Path]:
    sel = {n: R16 / n for n in json.loads((R16 / "manifest.json").read_text())["adapters"][:4]}
    seen = set()
    for e in json.loads((MIXED / "manifest.json").read_text())["entries"]:
        if e["rank"] in (8, 32, 64, 128) and e["rank"] not in seen:
            seen.add(e["rank"])
            sel[e["name"]] = MIXED / e["name"]
    if seen != {8, 32, 64, 128}:
        raise SystemExit(f"mixed catalog lacks ranks: {seen}")
    return sel


def make_alpha2(src: Path, name: str) -> Path:
    """Deliberately wrong adapter: same weights, lora_alpha doubled (a scaling bug)."""
    d = REPO / "adapters" / "negative" / name
    if not d.exists():
        d.mkdir(parents=True)
        cfg = json.loads((src / "adapter_config.json").read_text())
        cfg["lora_alpha"] = cfg["lora_alpha"] * 2
        (d / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        (d / "adapter_model.safetensors").symlink_to((src / "adapter_model.safetensors").resolve())
    return d


def mabs(a, b) -> float:
    x = np.array([p - q for p, q in zip(a, b) if p is not None and q is not None], dtype=float)
    return float(np.abs(x).mean())


def sub(a, b):
    return [None if (p is None or q is None) else p - q for p, q in zip(a, b)]


# ---------------------------------------------------------------- phase 1: engine --------
def collect(args) -> tuple[Path, dict, dict]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    seqs = [tok(p, add_special_tokens=False)["input_ids"] for p in PASSAGES]
    adapters = pick_adapters()
    first = next(iter(adapters))
    neg_name = f"neg-alpha2-{first}"
    neg = {neg_name: make_alpha2(adapters[first], neg_name)}
    names = [None] + list(adapters)

    run_dir = new_run_dir(args.engine, args.tag)
    print(f"run dir: {run_dir}", flush=True)
    snapshot_env(run_dir, {"vllm": ".venv-vllm", "sglang": ".venv-sglang"}[args.engine])
    ranks = {n: json.loads((p / "adapter_config.json").read_text())["r"] for n, p in {**adapters, **neg}.items()}
    cfg = EngineConfig(model=MODEL, max_lora_rank=128, max_loras=len(adapters), max_cpu_loras=len(adapters) + 1,
                       gpu_budget_gib=args.budget_gib, lora_target_modules=list(ALL_LINEAR),
                       deterministic=args.deterministic, max_batched_tokens=4096 if args.deterministic else 2048,
                       extra_env=dict(kv.split("=", 1) for kv in args.env),
                       extra_args=list(getattr(args, "engine_arg", None) or []))
    meta = {"engine": args.engine, "deterministic": args.deterministic, "extra_env": cfg.extra_env, "extra_args": cfg.extra_args, "rounds": args.rounds, "adapters": {n: str(p) for n, p in adapters.items()},
            "first": first, "negative": {n: str(p) for n, p in neg.items()}, "neg_name": neg_name, "ranks": ranks,
            "engine_config": cfg.to_dict(), "seqs": seqs, "copies": args.copies}
    write_json(run_dir / "check_config.json", meta)

    score_jobs = [{"kind": "score", "ids": s, "adapter": a, "p": i} for i, s in enumerate(seqs) for a in names]
    neg_jobs = [{"kind": "score", "ids": s, "adapter": neg_name, "p": i} for i, s in enumerate(seqs)]
    dec_jobs = [{"kind": "generate", "ids": s[:DECODE_PROMPT], "adapter": a, "n": DECODE_N, "p": i}
                for i, s in enumerate(seqs) for a in names]
    rng = random.Random(1234)
    mixed_score = [dict(j, copy=c) for c in range(args.copies) for j in score_jobs]
    mixed_dec = [dict(j, copy=c) for c in range(args.copies) for j in dec_jobs]
    rng.shuffle(mixed_score)
    rng.shuffle(mixed_dec)
    # Adversarial mixed batches (Task 3, item 4): every round sends all scoring targets together with
    # 32 filler requests (random adapter or base, longer prompts), shuffled, all in flight at once.
    filler_ids = [t for sq in seqs for t in sq][:300]
    adv_rounds = []
    for r in range(args.rounds):
        fill = [{"kind": "score", "ids": filler_ids[: 120 + 6 * k], "adapter": rng.choice(names), "filler": True}
                for k in range(32)]
        jobs = [dict(j, round=r, target=True) for j in score_jobs] + fill
        rng.shuffle(jobs)
        adv_rounds.append(jobs)

    engine = make_engine(args.engine, cfg, run_dir)
    eng: dict = {}
    try:
        engine.launch_calibrated()
        engine.register_adapters({**adapters, **neg})
        eng["iso1"] = asyncio.run(run_jobs(engine, score_jobs, concurrent=False))
        eng["iso2"] = asyncio.run(run_jobs(engine, score_jobs, concurrent=False))
        eng["neg"] = asyncio.run(run_jobs(engine, neg_jobs, concurrent=False))
        eng["mixed"] = asyncio.run(run_jobs(engine, mixed_score, concurrent=True))
        eng["dec_iso"] = asyncio.run(run_jobs(engine, dec_jobs, concurrent=False))
        eng["dec_mixed"] = asyncio.run(run_jobs(engine, mixed_dec, concurrent=True))
        eng["adv"] = []
        for jobs in adv_rounds:
            out = asyncio.run(run_jobs(engine, jobs, concurrent=True))
            eng["adv"] += [o for o in out if o.get("target")]
    except Exception:
        eng["error"] = traceback.format_exc()
        print(eng["error"], flush=True)
    finally:
        engine.shutdown()
        write_json(run_dir / "engine.json", engine.info)
        write_json(run_dir / "engine_logprobs.json", eng)
    return run_dir, eng, meta


# ---------------------------------------------------------------- phase 2+3: analysis -----
def analyze(run_dir: Path, eng: dict, meta: dict, k: float, abs_min: float, min_sep: float = 2.0) -> dict:
    adapters = {n: Path(p) for n, p in meta["adapters"].items()}
    first, neg_name, ranks = meta["first"], meta["neg_name"], meta["ranks"]
    seqs = meta["seqs"]
    refs = [None] + list(adapters)

    pf_items = [(s, a) for s in seqs for a in refs]
    dec_jobs = eng["dec_iso"] + eng["dec_mixed"]
    dec_items = [(j["ids"] + j["tokens"], r) for j in dec_jobs for r in refs]
    print(f"HF fp32 reference: {len(pf_items) + len(dec_items)} items; bf16 reference: {len(pf_items)} items", flush=True)
    fp32 = hf_scores(MODEL, adapters, pf_items + dec_items, dtype="float32")
    bf16 = hf_scores(MODEL, adapters, pf_items, dtype="bfloat16")
    H = {(tuple(i), a): v for (i, a), v in zip(pf_items + dec_items, fp32)}
    H16 = {(tuple(i), a): v for (i, a), v in zip(pf_items, bf16)}
    write_json(run_dir / "hf_logprobs.json", {
        "fp32": [{"ids": list(k_[0]), "adapter": k_[1], "logprobs": v} for k_, v in H.items()],
        "bf16": [{"ids": list(k_[0]), "adapter": k_[1], "logprobs": v} for k_, v in H16.items()]})

    base_iso = {j["p"]: j["logprobs"] for j in eng["iso1"] if j["adapter"] is None}
    base_iso2 = {j["p"]: j["logprobs"] for j in eng["iso2"] if j["adapter"] is None}

    def d_hf(p, a, table=H):
        s = tuple(seqs[p])
        return [0.0] * len(seqs[p]) if a is None else sub(table[(s, a)], table[(s, None)])

    def d_eng(job):
        return sub(job["logprobs"], base_iso[job["p"]])

    # ---- noise floors (per engine) -------------------------------------------------------
    iso2 = {(j["p"], j["adapter"]): j for j in eng["iso2"]}
    rep_d = [mabs(sub(j["logprobs"], base_iso[j["p"]]),
                  sub(iso2[(j["p"], j["adapter"])]["logprobs"], base_iso2[j["p"]]))
             for j in eng["iso1"] if j["adapter"] is not None]
    num_d = [mabs(d_hf(p, a, H16), d_hf(p, a)) for p in range(len(seqs)) for a in adapters]
    base_abs = [mabs(base_iso[p], H[(tuple(seqs[p]), None)]) for p in range(len(seqs))]
    # Per-engine floors only: run-to-run noise of the delta, and the engine's own bf16-vs-fp32 error
    # on the base model. The HF bf16 delta error is reported as an independent reference, not used.
    floor = {"engine_repeat_delta_mean_abs_max": max(rep_d), "engine_vs_hf_base_abs_mean_max": max(base_abs)}
    adv = eng.get("adv") or []
    adv_noise = None
    if adv:
        import collections
        byitem = collections.defaultdict(list)
        for j in adv:
            byitem[(j["p"], j["adapter"])].append(j)
        base_by_round = {(j["p"], j["round"]): j["logprobs"] for j in adv if j["adapter"] is None}
        abs_dev, abs_tok, d_dev = [], [], []
        for (pp, a), js in byitem.items():
            V = np.array([[x for x in j["logprobs"][1:]] for j in js], float)
            med = np.median(V, axis=0)
            abs_dev += [float(np.abs(v - med).mean()) for v in V]
            abs_tok += [float(np.abs(v - med).max()) for v in V]
            if a is not None:
                D = np.array([np.array(j["logprobs"][1:], float) - np.array(base_by_round[(pp, j["round"])][1:], float)
                              for j in js])
                dmed = np.median(D, axis=0)
                d_dev += [float(np.abs(dd - dmed).mean()) for dd in D]
        adv_noise = {"n_items": len(byitem), "repeats_per_item": len(next(iter(byitem.values()))),
                     "abs_mean_dev_max": max(abs_dev), "abs_per_token_dev_max": max(abs_tok),
                     "delta_mean_dev_max": max(d_dev) if d_dev else None}
        floor["engine_adversarial_delta_mean_abs_max"] = adv_noise["delta_mean_dev_max"]
    reference = {"hf_bf16_vs_fp32_delta_mean_abs_max": max(num_d),
                 "hf_bf16_vs_fp32_base_abs_mean_max": max(mabs(H16[(tuple(s), None)], H[(tuple(s), None)]) for s in seqs)}
    tol = max(k * max(floor.values()), abs_min)
    rep_abs = [mabs(j["logprobs"], iso2[(j["p"], j["adapter"])]["logprobs"]) for j in eng["iso1"]]
    floor_dec = {"engine_vs_hf_base_abs_mean_max": max(base_abs), "engine_repeat_abs_mean_max": max(rep_abs)}
    tol_dec = max(k * max(floor_dec.values()), abs_min)
    effect = {(p, a): mabs(d_hf(p, a), [0.0] * len(seqs[p])) for p in range(len(seqs)) for a in adapters}

    rows = []

    def row(test, job, ref, val, tolerance, expect_within, closest=None, powered=True):
        within = val <= tolerance
        decided = expect_within or powered
        ok = (within == expect_within) and (closest is None or closest == job["adapter"]) if decided else None
        rows.append({"test": test, "passage": job["p"], "adapter": job["adapter"], "rank": ranks.get(job["adapter"]),
                     "ref": ref, "value": val, "tol": tolerance, "within_tol": within, "expected_within": expect_within,
                     "closest_ref": closest if closest is not None else "n/a", "powered": powered, "ok": ok})

    for test, jobs in (("prefill_isolated", eng["iso1"]), ("prefill_mixed_batch", eng["mixed"])):
        for j in jobs:
            if j["adapter"] is None:
                # base items: delta is zero by construction for iso1; check mixed base vs iso base
                v = mabs(j["logprobs"], base_iso[j["p"]]) if test == "prefill_mixed_batch" else 0.0
                rows.append({"test": test + "_base", "passage": j["p"], "adapter": None, "rank": None, "ref": None,
                             "value": v, "tol": tol, "within_tol": v <= tol, "expected_within": True,
                             "closest_ref": "n/a", "powered": True, "ok": v <= tol})
                continue
            de = d_eng(j)
            dist = {r: mabs(de, d_hf(j["p"], r)) for r in refs}
            row(test, j, j["adapter"], dist[j["adapter"]], tol, True, closest=min(dist, key=dist.get))
    if adv:
        base_by_round = {(j["p"], j["round"]): j["logprobs"] for j in adv if j["adapter"] is None}
        for j in adv:
            if j["adapter"] is None:
                continue
            de = sub(j["logprobs"], base_by_round[(j["p"], j["round"])])
            dist = {r: mabs(de, d_hf(j["p"], r)) for r in refs}
            row("prefill_adversarial_batch", j, j["adapter"], dist[j["adapter"]], tol, True, closest=min(dist, key=dist.get))
    for j in eng["iso1"]:
        if j["adapter"] is None:
            continue
        lst = list(adapters)
        wrong = lst[(lst.index(j["adapter"]) + 1) % len(lst)]
        de = d_eng(j)
        row("neg_wrong_adapter", j, wrong, mabs(de, d_hf(j["p"], wrong)), tol, False,
            powered=max(effect[(j["p"], j["adapter"])], effect[(j["p"], wrong)]) >= 2 * tol)
        row("neg_vs_base_model", j, None, mabs(de, d_hf(j["p"], None)), tol, False,
            powered=effect[(j["p"], j["adapter"])] >= 2 * tol)
    for j in eng["neg"]:
        row("neg_alpha2_scaling_bug", j, first, mabs(d_eng(j), d_hf(j["p"], first)), tol, False,
            powered=effect[(j["p"], first)] >= 2 * tol)
    for test, jobs in (("decode_isolated", eng["dec_iso"]), ("decode_mixed_batch", eng["dec_mixed"])):
        for j in jobs:
            seq = tuple(j["ids"] + j["tokens"])
            dist = {r: mabs(j["logprobs"], H[(seq, r)][len(j["ids"]):]) for r in refs}
            row(test, j, j["adapter"], dist[j["adapter"]], tol_dec, True, closest=min(dist, key=dist.get))

    by_test: dict = {}
    for r in rows:
        t = by_test.setdefault(r["test"], {"n": 0, "ok": 0, "failed": 0, "underpowered": 0, "min": float("inf"), "max": 0.0})
        t["n"] += 1
        t["ok"] += r["ok"] is True
        t["failed"] += r["ok"] is False
        t["underpowered"] += r["ok"] is None
        t["min"], t["max"] = min(t["min"], r["value"]), max(t["max"], r["value"])
    decided_neg = [r for r in rows if not r["expected_within"] and r["ok"] is not None]
    excluded = [r for r in rows if r["ok"] is None]
    pos = [r for r in rows if r["expected_within"] and r["test"].startswith("prefill") and r["adapter"]]
    worst_correct = max(r["value"] for r in pos)
    closest_wrong = min(r["value"] for r in decided_neg) if decided_neg else None
    separation = closest_wrong / worst_correct if closest_wrong is not None and worst_correct > 0 else None
    identity_ok = all(r["closest_ref"] in ("n/a", r["adapter"]) for r in rows if r["expected_within"])
    primary = separation is not None and separation >= min_sep and identity_ok
    tolerance_ok = all(r["ok"] is not False for r in rows)
    verdict = {
        "pass": primary and tolerance_ok,
        "primary_criterion": {"separation_closest_wrong_over_worst_correct": separation, "min_required": min_sep,
                              "identity_all_correct": identity_ok, "pass": primary},
        "secondary_tolerance_criterion_pass": tolerance_ok,
        "adversarial_noise": adv_noise,
        "n_decided_negative": len(decided_neg), "n_excluded_no_power": len(excluded),
        "excluded_no_power_by_passage": {str(pp): sum(1 for r in excluded if r["passage"] == pp) for pp in range(len(seqs))},
        "engine": meta["engine"], "deterministic": meta["deterministic"], "k": k, "abs_min": abs_min,
        "prefill_tolerance": tol, "prefill_noise_floor": floor, "reference_bf16_implementation_error": reference, "decode_tolerance": tol_dec, "decode_noise_floor": floor_dec,
        "worst_correct_prefill_residual": worst_correct,
        "closest_decided_negative": closest_wrong,
        "n_underpowered": sum(r["ok"] is None for r in rows),
        "by_test": by_test, "failures": [r for r in rows if r["ok"] is False][:50],
    }
    write_json(run_dir / "comparisons.json", rows)
    write_json(run_dir / "verdict.json", verdict)
    print(json.dumps({k_: verdict[k_] for k_ in ("pass", "primary_criterion", "secondary_tolerance_criterion_pass", "prefill_tolerance",
                                                  "prefill_noise_floor", "adversarial_noise", "decode_tolerance",
                                                  "worst_correct_prefill_residual", "closest_decided_negative",
                                                  "n_decided_negative", "n_excluded_no_power", "excluded_no_power_by_passage")}, indent=1))
    for t, v in by_test.items():
        print(f"  {t:28s} ok {v['ok']:3d}  failed {v['failed']:3d}  excluded(no power) {v['underpowered']:3d}   "
              f"value range [{v['min']:.4f}, {v['max']:.4f}]")
    return verdict


def main(argv=None):
    require_repo_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["vllm", "sglang"])
    ap.add_argument("--from-run", type=Path, help="re-analyse engine logprobs saved by an earlier run")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--deterministic", action="store_true", help="SGLang deterministic reference mode")
    ap.add_argument("--budget-gib", type=float, default=10.0)
    ap.add_argument("--k", type=float, default=3.0, help="tolerance = max(k * noise floor, abs_min)")
    ap.add_argument("--abs-min", type=float, default=0.005)
    ap.add_argument("--copies", type=int, default=2, help="copies of each job in the mixed batch")
    ap.add_argument("--rounds", type=int, default=10, help="adversarial mixed-batch rounds (noise estimate)")
    ap.add_argument("--env", action="append", default=[], help="KEY=VALUE for the engine (e.g. VLLM_BATCH_INVARIANT=1)")
    ap.add_argument("--engine-arg", action="append", default=[],
                    help="extra server flag passed through (repeat; use --engine-arg=--flag), e.g. vLLM "
                         "--lora-target-modules and its values")
    ap.add_argument("--min-separation", type=float, default=2.0,
                    help="primary criterion: closest decided wrong / worst correct must be >= this")
    args = ap.parse_args(argv)
    if args.from_run:
        src = args.from_run.resolve()
        eng = json.loads((src / "engine_logprobs.json").read_text())
        meta = json.loads((src / "check_config.json").read_text())
        if "first" not in meta:   # runs saved before the analysis rewrite
            meta["first"] = next(iter(meta["adapters"]))
            meta["neg_name"] = next(iter(meta["negative"]))
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(MODEL)
            meta["seqs"] = [tok(p, add_special_tokens=False)["input_ids"] for p in PASSAGES]
            meta["engine"] = src.name.split("_")[1]
            meta["deterministic"] = meta["engine_config"]["deterministic"]
        run_dir = new_run_dir(meta["engine"], args.tag)
        write_json(run_dir / "source_run.json", {"source_run": str(src.relative_to(REPO)), "note":
                                                 "re-analysis of saved engine logprobs; no engine was launched"})
        write_json(run_dir / "check_config.json", meta)
    else:
        if not args.engine:
            ap.error("--engine or --from-run is required")
        run_dir, eng, meta = collect(args)
    if "error" in eng:
        write_json(run_dir / "verdict.json", {"pass": False, "error": "engine phase failed; see engine_logprobs.json"})
        raise SystemExit(1)
    v = analyze(run_dir, eng, meta, args.k, args.abs_min, args.min_separation)
    raise SystemExit(0 if v["pass"] else 1)


if __name__ == "__main__":
    main()
