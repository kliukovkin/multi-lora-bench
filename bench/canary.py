"""Canary check: did the right adapter, in the right revision, answer? (docs/P0.md, validity rule 1)

Every adapter's canary raises one of its two own tokens (bench/catalog.py), by an amount that is known from
the model's unembedding once the push is large against the residual stream (the pair's saturated lead).
Every adapter has probe prompts (token ids drawn from the catalog seed, the adapter's index and a probe
number) and a reference: the token that is on top after one of them, measured once per catalog in fp32 on
the real model. The client sends the probe as an ordinary request of the stream, asks the API for the top
log-probabilities of the first generated token, and looks at which token is on top and by how much. The
client needs numpy only.

lead of a reference token T in an answer = log-probability of T minus the largest log-probability of any
other token; minus infinity when T is not in the answer's top list; NaN when the answer cannot be read.

- own probe: adapter i is asked its own probe; T_i must lead by at least the margin;
- cross probe: adapter i is asked adapter j's probe; T_j must not be on top (lead <= 0);
- after eviction and reload the own probe still passes (probes run through the whole stream);
- after a rewrite under the same name the new revision has another pair of tokens: its reference must pass
  and the old one not.

A reference is taken on the first of an adapter's probe prompts on which the token leads by at least 90 % of
its saturated lead in fp32 and in bf16, the two leads differ by at most 3 % of it (otherwise the adapter
reads too little from the prompt: the lead would follow a small number that bf16 rounding moves, and whose
sign it can flip) and the base model does not put the token on top.
tolerance = max(3 x the largest difference between the bf16 lead and the fp32 lead over all adapters, 1 nat);
margin = 2 x tolerance. A table is refused when an adapter has no such probe prompt, when a reference leads
by less than 3 x tolerance, or when the base model or a neighbour's weights put an adapter's token on top.

The first design (format mlora-canary/1) compared the log-probabilities of five tokens to a tenth of a nat
and was refused on the real model at every gain: a bf16 forward pass rounds the logits by 0.06 to 0.12.
"""

from __future__ import annotations

import hashlib
import math
from typing import Callable

import numpy as np

FORMAT = "mlora-canary/2"
K_REQUEST = 20             # top log-probabilities asked from the API (vLLM's default --max-logprobs)
TOL_FACTOR, TOL_ABS_MIN = 3.0, 1.0
MARGIN_FACTOR = 2.0        # margin = MARGIN_FACTOR x tolerance: what an own probe's token must lead by in a run
REFERENCE_FACTOR = 3.0     # x tolerance: what every reference's fp32 lead must be for the table to be accepted
SATURATED_SHARE = 0.9      # a reference is taken where the lead is at least this share of the pair's saturated lead
STABLE_SHARE = 0.03        # and where the bf16 lead is within this share of the saturated lead of the fp32 lead
MAX_PROBES = 32            # probe prompts tried per adapter before the table is refused
MIN_PROBE_FRACTION = 0.01


class Underpowered(ValueError):
    pass


def probe_ids(seed: int, index: int, vocab: np.ndarray, length: int, variant: int = 0) -> np.ndarray:
    """Probe prompt number `variant` of adapter `index`: `length` token ids. Does not depend on the revision;
    the table says which number an adapter uses (0 unless its canary reads too little from that prompt)."""
    key = int.from_bytes(hashlib.sha256(b"canary-probe").digest()[:8], "little")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, key, index] + ([variant] if variant else []))))
    return vocab[rng.integers(0, len(vocab), size=length)]


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    return z - math.log(np.exp(z).sum())


def top_k(logprobs: np.ndarray, k: int) -> dict[int, float]:
    idx = np.argsort(-logprobs, kind="stable")[:k]
    return {int(i): float(logprobs[i]) for i in idx}


def lead(token: int, observed: dict[int, float] | None) -> float:
    """Nats by which `token` leads the best other token of an answer (token id -> log-probability).
    Negative: it is not on top. -inf: it is not in the list. NaN (never a pass, for an own or a cross
    probe): nothing to read, fewer than two tokens, or a value that is not a finite number."""
    if not observed or len(observed) < 2 or not all(math.isfinite(v) for v in observed.values()):
        return math.nan
    if token not in observed:
        return -math.inf
    return observed[token] - max(v for t, v in observed.items() if t != token)


def _pick(e: dict, got: dict) -> tuple[int, float]:
    """(the one of the adapter's two tokens that is higher in an answer, its saturated lead)."""
    tok = max(e["canary_tokens"], key=lambda t: got.get(t, -math.inf))
    return int(tok), float(e["canary_leads"][e["canary_tokens"].index(tok)])


def _try(e: dict, v: int, seed: int, vocab: np.ndarray, probe_len: int, score, seen: dict) -> tuple[dict, str | None]:
    """Probe prompt number v of one adapter: (reference entry, None) when one of its two tokens leads by
    SATURATED_SHARE of its saturated lead in fp32 and in bf16, the two leads differ by at most STABLE_SHARE of
    it, and the base model alone (bf16) does not put that token on top; else (entry, why not).
    seen: answers already computed, by (precision or "base", adapter index, probe prompt number)."""
    p, key = None, (e["index"], v)

    def answer(kind, name, precision):
        nonlocal p
        if (kind, *key) not in seen:
            p = probe_ids(seed, e["index"], vocab, probe_len, v) if p is None else p
            seen[(kind, *key)] = top_k(score(name, p, precision), K_REQUEST)
        return seen[(kind, *key)]
    got = answer("fp32", e["name"], "fp32")
    tok, sat = _pick(e, got)
    ref = {"index": e["index"], "revision": e["revision"], "variant": v, "token": tok, "lead": lead(tok, got),
           "lead_bf16": None, "saturated": sat}
    if not ref["lead"] >= SATURATED_SHARE * sat:
        return ref, (f"{e['name']}: its token leads by {ref['lead']:.2f} nats on probe prompt {v}, "
                     f"{SATURATED_SHARE:g} x its saturated lead {sat:.2f} required")
    ref["lead_bf16"] = lead(tok, answer("bf16", e["name"], "bf16"))
    if not (ref["lead_bf16"] >= SATURATED_SHARE * sat and abs(ref["lead_bf16"] - ref["lead"]) <= STABLE_SHARE * sat):
        return ref, (f"{e['name']}: in bf16 its token leads by {ref['lead_bf16']:.2f} nats on probe prompt {v}, "
                     f"{ref['lead']:.2f} in fp32 (saturated {sat:.2f}): not stable")
    if not lead(tok, answer("base", None, "bf16")) <= 0:
        return ref, f"{e['name']}: the base model alone puts its token {tok} on top on probe prompt {v}"
    return ref, None


def _reference(e: dict, seed: int, vocab: np.ndarray, probe_len: int, score, seen: dict) -> tuple[dict, str | None]:
    """The reference of one adapter: the first of its probe prompts that _try takes. Returns (entry, None) or
    (the entry of the last prompt tried, why it is not good enough)."""
    ref, why = None, None
    for v in range(MAX_PROBES):
        ref, why = _try(e, v, seed, vocab, probe_len, score, seen)
        if why is None:
            break
    return ref, why


def build_table(manifest: dict, vocab: np.ndarray, probe_len: int,
                score: Callable[[str, np.ndarray, str], np.ndarray], calibrate_on: int = 64,
                allow_underpowered: bool = False, progress=None, score_batch=None, batch: int = 1,
                seen: dict | None = None) -> dict:
    """The reference table of a catalog.

    score(adapter name or None for the base model, prompt ids, precision) -> next-token log-probabilities
    over the vocabulary, with precision "fp32" (the reference) or "bf16" (what a correct bf16 engine may
    return). On the real model this is scripts/p0/canary_reference.py (transformers, fp32 and bf16); in the
    tests a numpy model.
    Every adapter: an fp32 and a bf16 answer with its own weights and a bf16 answer of the base model on its
    probe prompt (the reference, the tolerance, the base-model check). The first `calibrate_on` adapters also:
    a neighbour's weights on the adapter's probe (the power check). Raises Underpowered when an adapter has no
    usable reference or a wrong answer passes.
    score_batch(names, prompts, precision) -> one array per prompt: the same as score for `batch` adapters of
    one rank at once (or the base model, names all None); only a faster way to the same numbers.
    seen: answers computed earlier, by (precision or "base", adapter index, probe prompt number); new ones are
    added to it (the caller may keep it on disk, so an interrupted build continues)."""
    seed, entries = manifest["seed"], manifest["entries"]
    if not all(len(e.get("canary_tokens") or ()) == 2 and len(e.get("canary_leads") or ()) == 2 for e in entries):
        raise Underpowered("the catalog's adapters carry no canary token pair with its saturated leads "
                           "(generated before the second canary design?)")
    cal, refs, why = entries[:calibrate_on], {}, {}
    seen = {} if seen is None else seen

    def prefill(pending, v):                # probe prompt v of the adapters still without a reference, several at a time
        todo = sorted(pending, key=lambda e: (e.get("rank", 0), e["index"]))
        while todo:
            chunk = [e for e in todo[:batch] if e.get("rank") == todo[0].get("rank")]
            todo = todo[len(chunk):]
            prompts = {e["index"]: probe_ids(seed, e["index"], vocab, probe_len, v) for e in chunk}

            def fill(kind, es, precision, base=False):
                es = [e for e in es if (kind, e["index"], v) not in seen]
                if es:
                    out = score_batch([None if base else e["name"] for e in es], [prompts[e["index"]] for e in es], precision)
                    for e, x in zip(es, out):
                        seen[(kind, e["index"], v)] = top_k(x, K_REQUEST)
            fill("fp32", chunk, "fp32")
            strong = []
            for e in chunk:                 # bf16 and the base model only where the fp32 answer is strong enough
                got = seen[("fp32", e["index"], v)]
                tok, sat = _pick(e, got)
                if lead(tok, got) >= SATURATED_SHARE * sat:
                    strong.append(e)
            fill("bf16", strong, "bf16")
            fill("base", strong, "bf16", base=True)

    pending = list(entries)
    for v in range(MAX_PROBES):
        if not pending:
            break
        if score_batch is not None and batch > 1:
            prefill(pending, v)
        still = []
        for e in pending:
            refs[e["name"]], why[e["name"]] = _try(e, v, seed, vocab, probe_len, score, seen)
            if why[e["name"]]:
                still.append(e)
        pending = still
        if progress:
            progress(len(entries) - len(pending), len(entries), f"references after probe prompt {v}")
    bad = [w for w in why.values() if w]
    if bad:                                 # never written, not even as a wiring table: probes would have no reference
        raise Underpowered(f"{len(bad)} of {len(entries)} adapters have no usable reference on {MAX_PROBES} probe "
                           f"prompts, e.g. {bad[0]}: raise --canary-gain")
    refs = {e["name"]: refs[e["name"]] for e in entries}            # catalog order
    d = [abs(r["lead_bf16"] - r["lead"]) for r in refs.values()]
    tol = max(TOL_FACTOR * max(d), TOL_ABS_MIN)
    wrong = []                                         # leads of the adapter's token in answers that are not its own
    for n, e in enumerate(entries):
        r = refs[e["name"]]
        wrong.append(lead(r["token"], seen[("base", e["index"], r["variant"])]))            # the base model answers
        if n < len(cal) and len(cal) > 1:
            other = cal[(n + 1) % len(cal)]            # the neighbour's weights on this adapter's probe
            key = ("neighbour", e["index"], r["variant"])
            if key not in seen:
                p = probe_ids(seed, e["index"], vocab, probe_len, r["variant"])
                seen[key] = top_k(score(other["name"], p, "bf16"), K_REQUEST)
            wrong.append(lead(r["token"], seen[key]))
    leads = [r["lead"] for r in refs.values()]
    leads16 = [r["lead_bf16"] for r in refs.values()]
    present = [w for w in wrong if math.isfinite(w)]
    variants = {}
    for r in refs.values():
        variants[str(r["variant"])] = variants.get(str(r["variant"]), 0) + 1
    table = {"format": FORMAT, "catalog_hash": manifest["catalog_hash"], "seed": seed, "probe_len": probe_len,
             "k_request": K_REQUEST,
             "tolerance": {"nats": tol, "rule": f"max({TOL_FACTOR:g} x max |bf16 lead - fp32 lead|, {TOL_ABS_MIN:g})",
                           "margin_nats": MARGIN_FACTOR * tol, "reference_lead_required": REFERENCE_FACTOR * tol,
                           "reference_rule": f"fp32 and bf16 lead >= {SATURATED_SHARE:g} x the pair's saturated lead and within "
                                             f"{STABLE_SHARE:g} x it of each other; fp32 lead >= {REFERENCE_FACTOR:g} x tolerance",
                           "bf16_vs_fp32_max": max(d), "bf16_vs_fp32_mean": float(np.mean(d)), "calibrated_on": len(entries),
                           "own_lead_min": min(leads), "own_lead_median": float(np.median(leads)),
                           "own_lead_min_bf16": min(leads16),
                           "saturated_lead_min": min(r["saturated"] for r in refs.values()),
                           "wrong_answers": len(wrong), "wrong_from_neighbours": len(wrong) - len(entries),
                           "wrong_token_absent": sum(1 for w in wrong if w == -math.inf),
                           "wrong_lead_max": max(present) if present else None,
                           "probe_prompt_used": dict(sorted(variants.items(), key=lambda kv: int(kv[0])))},
             "entries": refs}
    reason = None
    if min(leads) < REFERENCE_FACTOR * tol or min(leads16) < MARGIN_FACTOR * tol:
        reason = (f"the weakest reference leads by {min(leads):.2f} nats in fp32 and {min(leads16):.2f} in bf16; "
                  f"{REFERENCE_FACTOR:g} x the tolerance {tol:.2f} is required: raise --canary-gain or the pairs' minimum lead")
    elif not all(w <= 0 for w in wrong):
        reason = (f"the base model or a neighbour's weights put an adapter's token on top on its probe "
                  f"(lead {max(w for w in wrong if not w <= 0):.2f} nats): the check has no power")
    if reason and not allow_underpowered:
        raise Underpowered(reason)
    if reason:                              # wiring tests only: the cell runner refuses this table outside a smoke
        table["underpowered"] = reason
    return table


def update_entry(table: dict, entry: dict, vocab: np.ndarray, score) -> dict:
    """After a rewrite: the reference of the new revision replaces the old one, which is returned."""
    old = table["entries"][entry["name"]]
    ref, why = _reference(entry, table["seed"], vocab, table["probe_len"], score, {})
    t = table["tolerance"]
    if not why and not (ref["lead"] >= t["reference_lead_required"] and ref["lead_bf16"] >= t["margin_nats"]
                        and abs(ref["lead_bf16"] - ref["lead"]) <= t["nats"]):
        why = (f"{entry['name']} revision {entry['revision']}: leads by {ref['lead']:.2f} nats in fp32 and "
               f"{ref['lead_bf16']:.2f} in bf16, outside the table's tolerance {t['nats']:.2f}")
    if why:
        raise Underpowered(why)
    table["entries"][entry["name"]] = ref
    return old


def canary_vocab(tokenizer) -> np.ndarray:
    """Token ids a canary may use: ordinary tokens (no special or added ones) whose text is not empty, is
    valid text on its own (no byte fragment) and belongs to no other token, so that an engine which returns
    top log-probabilities by token text (SGLang's completions endpoint) names the token without doubt."""
    special = set(tokenizer.all_special_ids) | set(tokenizer.get_added_vocab().values())
    texts = token_texts(tokenizer, range(len(tokenizer)))
    ok = [ids[0] for text, ids in texts.items()
          if len(ids) == 1 and text and "\ufffd" not in text and ids[0] not in special and ids[0] < tokenizer.vocab_size
          and tokenizer.decode([ids[0]]) == text]
    return np.asarray(sorted(ok), dtype=np.int64)


# ---- what the API returns ------------------------------------------------------------------------

REQUEST_FIELDS = {"logprobs": K_REQUEST, "return_tokens_as_token_ids": True}


def parse_top_logprobs(obj) -> dict[int, float] | None:
    """Top log-probabilities of the FIRST generated token, as token id -> logprob, from:
    - an OpenAI completions chunk or response with return_tokens_as_token_ids (vLLM): keys "token_id:123";
    - SGLang's native meta_info.output_top_logprobs: [[logprob, token id, text], ...] for each position;
    - a plain {id: logprob} mapping.
    None when there is nothing to read (the request then counts as a mismatch)."""
    if not obj:
        return None
    if isinstance(obj, dict) and "choices" in obj:
        ch = obj["choices"][0] if obj["choices"] else {}
        obj = ch.get("logprobs") or (ch.get("meta_info") or {}).get("output_top_logprobs")
    if isinstance(obj, dict) and "meta_info" in obj:
        obj = obj["meta_info"].get("output_top_logprobs")
    if isinstance(obj, dict) and "top_logprobs" in obj:
        obj = (obj["top_logprobs"] or [None])[0]
    if isinstance(obj, list):
        if obj and isinstance(obj[0], list) and obj[0] and isinstance(obj[0][0], list):
            obj = obj[0]                                # per-position list -> first position
        try:
            return {int(e[1]): float(e[0]) for e in obj} or None
        except (TypeError, ValueError, IndexError):
            return None
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            ks = str(k)
            ks = ks.split(":", 1)[1] if ks.startswith("token_id:") else ks
            if not ks.lstrip("-").isdigit() or v is None:
                return None                             # token texts: cannot be compared without a tokenizer
            out[int(ks)] = float(v)
        return out or None
    return None


def _byte_decoder() -> dict[str, int]:
    """The GPT-2 byte-level BPE table: vocabulary character -> raw byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAC + 1)) + list(range(0xAE, 0xFF + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_texts(tokenizer, ids) -> dict[str, list[int]]:
    """Display text -> token ids, as SGLang's OpenAI completions endpoint keys its top_logprobs (read in
    v0.5.23 and v1.0.1, entrypoints/openai/utils.py `_lossless_token_text`): the decoded token, or for a
    byte-level fragment (decodes to U+FFFD, raw bytes are not valid UTF-8) its bytes as latin-1.
    Two ids can share a text; both are kept and both receive the observed value."""
    dec, out = _byte_decoder(), {}
    for i in ids:
        i = int(i)
        text = tokenizer.decode([i])
        if "\ufffd" in text:
            piece = tokenizer.convert_ids_to_tokens(i)
            try:
                raw = bytes(dec[c] for c in piece)
                raw.decode("utf-8")
            except KeyError:
                pass                                    # not a byte-level vocabulary: keep the display text
            except UnicodeDecodeError:
                text = raw.decode("latin-1")
        out.setdefault(text, []).append(i)
    return out


def text_parser(text_ids: dict[str, list[int]]):
    """A parse function for engines whose API keys top log-probabilities by token text. A text that maps to
    several ids gives its value to each of them (a wrong match would need the same text and the same
    number); a text that maps to none is dropped, so a reference token behind it counts as missing."""
    def parse(obj):
        got = parse_top_logprobs(obj)
        if got is not None or not obj:
            return got
        if isinstance(obj, dict) and "choices" in obj:
            ch = obj["choices"][0] if obj["choices"] else {}
            obj = ch.get("logprobs")
        if isinstance(obj, dict) and "top_logprobs" in obj:
            obj = (obj["top_logprobs"] or [None])[0]
        if not isinstance(obj, dict):
            return None
        out = {}
        for k, v in obj.items():
            for i in text_ids.get(str(k), ()):
                if v is not None:
                    out[i] = float(v)
        return out or None
    return parse


# ---- which requests of a stream are probes ---------------------------------------------------------

def choose_probes(adapters: list, classes: list, fraction: float, seed: int, cross_fraction: float = 0.25,
                  min_per_class: int = 4) -> dict[int, tuple[str, str]]:
    """request position -> ("own" | "cross", name of the adapter whose probe is sent).

    Stratified by class (popularity bucket: head, middle, tail): each class gets ceil(fraction x its
    requests) probes and at least min_per_class (or all its requests), so the tail is probed too.
    A share `cross_fraction` of the probes carries another adapter's probe. Base-model requests
    (adapter None) are never probes. Deterministic in (seed, the plan)."""
    if not 0 < fraction <= 1:
        raise ValueError("probe fraction must be in (0, 1]")
    key = int.from_bytes(hashlib.sha256(b"canary-mask").digest()[:8], "little")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, key])))
    names = sorted({a for a in adapters if a is not None})
    out = {}
    for c in sorted({c for a, c in zip(adapters, classes) if a is not None}, key=str):
        pos = [i for i, (a, cc) in enumerate(zip(adapters, classes)) if a is not None and cc == c]
        k = min(len(pos), max(math.ceil(fraction * len(pos)), min_per_class))
        chosen = sorted(rng.choice(len(pos), size=k, replace=False))
        force = int(rng.integers(0, k)) if (k >= 2 and len(names) > 1 and cross_fraction > 0) else -1
        for j, i in enumerate(chosen):                  # every class with 2 or more probes has a cross probe
            p = pos[int(i)]
            if len(names) > 1 and (j == force or rng.random() < cross_fraction):
                other = names[int(rng.integers(0, len(names) - 1))]
                if other == adapters[p]:
                    other = names[-1]
                out[p] = ("cross", other)
            else:
                out[p] = ("own", adapters[p])
    return out


# ---- the verdict of a run ----------------------------------------------------------------------------

def verdict(records: list[dict], table: dict, classes: dict[str, str] | None = None, n_requests: int | None = None,
            min_fraction: float = MIN_PROBE_FRACTION, require_cross: bool = True) -> dict:
    """records: one dict per probe request with adapter, probe ("own" | "cross"), probe_of, top (parsed
    top log-probabilities or None), error. Returns {"ok", "reasons", counts, weakest own and strongest
    cross lead}.
    Not ok: an own probe whose reference token does not lead by the margin, a cross probe whose reference
    token is on top, a probe without readable log-probabilities, fewer answered probes than min_fraction of
    the stream, no answered cross probe (unless require_cross is False), or a class without an own probe.
    A probe that errored or timed out is not evidence and is not counted."""
    tol = table["tolerance"]["nats"]
    margin = table["tolerance"].get("margin_nats")
    own = [r for r in records if r["probe"] == "own" and not r.get("error")]
    cross = [r for r in records if r["probe"] == "cross" and not r.get("error")]
    reasons, own_l, cross_l, bad_own, bad_cross, unread = [], [], [], [], [], 0
    usable = all(isinstance(x, (int, float)) and math.isfinite(x) and x > 0 for x in (tol, margin))
    for r in own + cross:
        if r.get("top") is None:
            unread += 1
        x = lead(table["entries"][r["probe_of"]]["token"], r.get("top"))
        if r["probe"] == "own":
            own_l.append(x)
            if not (usable and x >= margin):
                bad_own.append((r, x))
        else:
            cross_l.append(x)
            if not x <= 0:
                bad_cross.append((r, x))
    if bad_own:
        r, x = bad_own[0]
        reasons.append(f"{len(bad_own)} of {len(own)} own probes: the adapter's token does not lead by the margin (e.g. "
                       f"{r['adapter']}: lead {x:.2f} nats, margin {margin}): wrong adapter, wrong revision or the base model answered")
    if bad_cross:
        r, x = bad_cross[0]
        reasons.append(f"{len(bad_cross)} of {len(cross)} cross probes: the other adapter's token is on top or the answer "
                       f"is unreadable (e.g. {r['adapter']} answered like {r['probe_of']}: lead {x:.2f} nats)")
    if unread:
        reasons.append(f"{unread} probes came back without readable top log-probabilities")
    if not usable:
        reasons.append(f"the table's tolerance {tol!r} and margin {margin!r} are not positive finite numbers")
    if not own:
        reasons.append("no answered own probe in the stream")
    if not cross and len(table["entries"]) > 1 and require_cross:
        reasons.append("no answered cross probe in the stream: the check was not shown to have power")
    n_probes = len(own) + len(cross)                    # answered probes only
    if n_requests and n_probes < min_fraction * n_requests:
        reasons.append(f"{n_probes} answered probes in {n_requests} requests, below {min_fraction:.0%}")
    by_class = {}
    if classes:
        for c in sorted(set(classes.values())):
            by_class[c] = sum(1 for r in own if classes.get(r["adapter"]) == c)
        seen = {classes.get(r["adapter"]) for r in records}
        missing = [c for c, k in by_class.items() if k == 0 and c in seen]
        if missing:
            reasons.append(f"no own probe in class {missing}")
    present = [x for x in cross_l if math.isfinite(x)]
    return {"ok": not reasons, "reasons": reasons, "tolerance_nats": tol, "margin_nats": margin, "n_probes": n_probes,
            "n_own": len(own), "n_cross": len(cross), "n_own_mismatch": len(bad_own), "n_cross_match": len(bad_cross),
            "probe_fraction": (n_probes / n_requests) if n_requests else None,
            "own_lead_min": (min(own_l) if not any(math.isnan(x) for x in own_l) else math.nan) if own_l else None,
            "cross_lead_max": max(present) if present else None,       # None: the token was in no cross answer's top list
            "n_cross_token_absent": sum(1 for x in cross_l if x == -math.inf),
            "own_probes_by_class": by_class, "distinct_adapters_probed": len({r["adapter"] for r in own})}
