"""Canary check: did the right adapter, in the right revision, answer? (docs/P0.md, validity rule 1)

Every adapter has a fixed probe prompt (token ids drawn from the catalog seed and the adapter's index, the
same for every revision) and a reference: the log-probabilities of the reference's top-K next tokens after
that prompt, computed once per catalog in fp32. The client sends the probe as an ordinary request of the
stream, asks the API for the top log-probabilities of the first generated token, and compares numbers.
The client needs numpy only: no PEFT, no torch.

- own probe: adapter i is asked its own probe; the distance to reference i must be <= tolerance;
- cross probe: adapter i is asked adapter j's probe; the distance to reference j must be > tolerance
  (the check has power, and i is not silently served with j's weights);
- after eviction and reload the own probe still matches (probes run through the whole stream);
- after a rewrite under the same name the reference of the new revision must match and the old one not.

distance = max over the reference's K tokens of |observed - reference| in nats; a reference token missing
from the observed top list is a mismatch (infinite distance).
tolerance = max(3 x the largest bf16-versus-fp32 difference seen in calibration, 0.005 nats); a catalog
whose adapters are closer to each other than 2 x tolerance on the same probe is refused (no power).
"""

from __future__ import annotations

import hashlib
import math
from typing import Callable

import numpy as np

FORMAT = "mlora-canary/1"
K_REFERENCE = 5            # reference tokens per adapter
K_REQUEST = 20             # top log-probabilities asked from the API (vLLM's default --max-logprobs)
TOL_FACTOR, TOL_ABS_MIN, SEPARATION = 3.0, 0.005, 2.0
MIN_PROBE_FRACTION = 0.01


class Underpowered(ValueError):
    pass


def probe_ids(seed: int, index: int, vocab: np.ndarray, length: int) -> np.ndarray:
    """The probe prompt of adapter `index`: `length` token ids. Does not depend on the revision."""
    key = int.from_bytes(hashlib.sha256(b"canary-probe").digest()[:8], "little")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, key, index])))
    return vocab[rng.integers(0, len(vocab), size=length)]


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max()
    return z - math.log(np.exp(z).sum())


def top_k(logprobs: np.ndarray, k: int) -> dict[int, float]:
    idx = np.argsort(-logprobs, kind="stable")[:k]
    return {int(i): float(logprobs[i]) for i in idx}


def distance(ref: dict, observed: dict[int, float] | None) -> float:
    """ref: {"token_ids": [...], "logprobs": [...]}; observed: token id -> logprob."""
    if not observed or not ref["token_ids"]:
        return math.inf
    d = 0.0
    for t, lp in zip(ref["token_ids"], ref["logprobs"]):
        if t not in observed:
            return math.inf
        diff = abs(observed[t] - lp)
        if not math.isfinite(diff):                  # NaN or inf on either side is never a match
            return math.inf
        d = max(d, diff)
    return d


def build_table(manifest: dict, vocab: np.ndarray, probe_len: int,
                score: Callable[[str, np.ndarray, str], np.ndarray], calibrate_on: int = 64,
                allow_underpowered: bool = False) -> dict:
    """The reference table of a catalog.

    score(adapter name or None for the base model, prompt ids, precision) -> next-token log-probabilities
    over the vocabulary, with precision "fp32" (the reference) or "bf16" (what a correct bf16 engine may
    return). On the real model
    this is scripts/p0_canary_reference.py (transformers, fp32 and bf16); in the tests a numpy model.
    Calibration over the first `calibrate_on` adapters: bf16 drift on their own probes, and the distance
    of a neighbour's weights and of the base model on the same probe. Raises Underpowered when either is
    not far enough from the reference."""
    seed, entries, refs = manifest["seed"], manifest["entries"], {}
    for e in entries:
        lp = score(e["name"], probe_ids(seed, e["index"], vocab, probe_len), "fp32")
        t = top_k(lp, K_REFERENCE)
        refs[e["name"]] = {"index": e["index"], "revision": e["revision"], "token_ids": list(t), "logprobs": list(t.values())}
    cal = entries[:calibrate_on]
    drift, sep = [], []
    for n, e in enumerate(cal):
        p = probe_ids(seed, e["index"], vocab, probe_len)
        drift.append(distance(refs[e["name"]], top_k(score(e["name"], p, "bf16"), K_REQUEST)))
        sep.append(distance(refs[e["name"]], top_k(score(None, p, "bf16"), K_REQUEST)))      # the base model answers
        if len(cal) > 1:
            other = cal[(n + 1) % len(cal)]            # the neighbour's weights on this adapter's probe
            sep.append(distance(refs[e["name"]], top_k(score(other["name"], p, "bf16"), K_REQUEST)))
    tol = max(TOL_FACTOR * max(drift), TOL_ABS_MIN)
    table = {"format": FORMAT, "catalog_hash": manifest["catalog_hash"], "seed": seed, "probe_len": probe_len,
             "k_reference": K_REFERENCE, "k_request": K_REQUEST,
             "tolerance": {"nats": tol, "rule": f"max({TOL_FACTOR:g} x max bf16-vs-fp32 distance, {TOL_ABS_MIN})",
                           "bf16_vs_fp32_max": max(drift), "bf16_vs_fp32_mean": float(np.mean(drift)),
                           "calibrated_on": len(cal), "min_wrong_adapter_distance": min(sep) if sep else None,
                           "required_separation": SEPARATION},
             "entries": refs}
    why = None
    if not math.isfinite(tol):
        why = "a bf16 result lost a reference token from its top list: the canary is too weak or K_REQUEST too small"
    elif sep and min(sep) < SEPARATION * tol:
        why = (f"another adapter or the base model is {min(sep):.4f} nats from a reference on the same probe; the "
               f"tolerance is {tol:.4f} and {SEPARATION:g} x that is required: raise --canary-gain")
    if why and not (allow_underpowered and math.isfinite(tol)):
        raise Underpowered(why)
    if why:                                 # wiring tests only: the cell runner refuses this table outside a smoke
        table["underpowered"] = why
    return table


def update_entry(table: dict, entry: dict, vocab: np.ndarray, score) -> dict:
    """After a rewrite: the reference of the new revision replaces the old one, which is returned."""
    old = table["entries"][entry["name"]]
    t = top_k(score(entry["name"], probe_ids(table["seed"], entry["index"], vocab, table["probe_len"]), "fp32"), K_REFERENCE)
    table["entries"][entry["name"]] = {"index": entry["index"], "revision": entry["revision"],
                                       "token_ids": list(t), "logprobs": list(t.values())}
    return old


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
    top log-probabilities or None), error. Returns {"ok", "reasons", counts, worst distances}.
    Not ok: an own probe farther than the tolerance, a cross probe within it, a probe without readable
    log-probabilities, fewer answered probes than min_fraction of the stream, no answered cross probe
    (unless require_cross is False), or a class without an own probe. A probe that errored or timed out
    is not evidence and is not counted."""
    tol = table["tolerance"]["nats"]
    own = [r for r in records if r["probe"] == "own" and not r.get("error")]
    cross = [r for r in records if r["probe"] == "cross" and not r.get("error")]
    reasons, own_d, cross_d, bad_own, bad_cross, unread = [], [], [], [], [], 0
    for r in own + cross:
        if r.get("top") is None:
            unread += 1
        d = distance(table["entries"][r["probe_of"]], r.get("top"))
        if r["probe"] == "own":
            own_d.append(d)
            if d > tol:
                bad_own.append((r, d))
        else:
            cross_d.append(d)
            if d <= tol:
                bad_cross.append((r, d))
    if bad_own:
        r, d = bad_own[0]
        reasons.append(f"{len(bad_own)} of {len(own)} own probes do not match their adapter (e.g. {r['adapter']}: "
                       f"{d:.4f} nats, tolerance {tol:.4f}): wrong adapter, wrong revision or the base model answered")
    if bad_cross:
        r, d = bad_cross[0]
        reasons.append(f"{len(bad_cross)} of {len(cross)} cross probes match the other adapter (e.g. {r['adapter']} "
                       f"answered like {r['probe_of']}: {d:.4f} nats)")
    if unread:
        reasons.append(f"{unread} probes came back without readable top log-probabilities")
    if not (isinstance(tol, (int, float)) and math.isfinite(tol) and tol > 0):
        reasons.append(f"the table's tolerance is {tol!r}: not a positive finite number")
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
    finite = [d for d in cross_d if math.isfinite(d)]
    return {"ok": not reasons, "reasons": reasons, "tolerance_nats": tol, "n_probes": n_probes, "n_own": len(own),
            "n_cross": len(cross), "n_own_mismatch": len(bad_own), "n_cross_match": len(bad_cross),
            "probe_fraction": (n_probes / n_requests) if n_requests else None,
            "own_distance_max": max(own_d) if own_d else None,
            "cross_distance_min": (min(finite) if finite else math.inf) if cross_d else None,
            "own_probes_by_class": by_class, "distinct_adapters_probed": len({r["adapter"] for r in own})}
