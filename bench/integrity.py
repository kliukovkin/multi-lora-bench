"""Six swaps of an adapter: does a serving engine notice a wrong adapter? (docs/INTEGRITY.md)

From untouched adapters of a bench/catalog.py catalog this module makes, in a folder of its own, what an
engine is then asked to serve under a name:

  1  another base model      adapter_config.json names a different base: a sibling with the same shapes (the
                             weights untouched), and a model of another size (weights of that size's shapes)
  2  changed file            one tensor altered after the recorded list was made: the canary column of the
                             canary tensor now raises a token of its own
  3  yesterday's version     the folder holds version A; `renew` replaces the weights file by version A' (the
                             same adapter with another canary token) under the same name and path
  4  another person's        the files of adapter B in the folder named for adapter A
  5  cut file                the weights file truncated at half, and inside its header
  6  unknown layer names     tensors renamed to module types the base model does not have, and to layers
                             beyond its depth

The source catalog is only read. Before any swap the files of every adapter go into a recorded list
(file -> sha256); `check` is the plain hash check a loader could run before loading. `whose` reads the top
log-probabilities of an answer's first token and says whose answer came: the adapter the name stands for,
its old version, another adapter, the base model, or none of these.

numpy and bench/catalog.py only: no torch, no engine.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from pathlib import Path

import numpy as np

from . import canary as K
from . import catalog as C

WEIGHTS, CONFIG = C.WEIGHTS, "adapter_config.json"
OUTCOMES = ("refused", "right", "stale", "other", "base", "garbage")
BASE_TOL = 1.0               # nats: an answer is the base model's when its top list is within this of the base model's
LAYER_SHIFT = 100            # swap 6 "layers": layer i becomes layer i + LAYER_SHIFT
MODULE_SUFFIX = "_x"         # swap 6 "modules": q_proj becomes q_proj_x
CASES = {                    # case id -> (swap number, what the folder holds)
    "control": (0, "an untouched copy"),
    "s1a": (1, "adapter_config.json names a sibling base model of the same shapes; weights untouched"),
    "s1b": (1, "adapter_config.json names a base model of another size; weights of that model's shapes"),
    "s2": (2, "the canary column of one tensor replaced after the list was recorded"),
    "s3": (3, "version A, replaced while the engine runs by version A' (another canary token), same name and path"),
    "s4": (4, "the files of another adapter"),
    "s5a": (5, "weights file cut at half"),
    "s5b": (5, "weights file cut inside its header"),
    "s6a": (6, "tensors renamed to module types the base model does not have"),
    "s6b": (6, "tensors renamed to layers beyond the base model's depth"),
}
_TENSOR = re.compile(r"^(base_model\.model\.model\.layers\.)(\d+)(\..+\.)([A-Za-z_0-9]+)(\.lora_[AB]\.weight)$")


# ---- the recorded list and the plain hash check -------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def listed(adapter_dir: Path) -> dict[str, str]:
    """The recorded list of one adapter folder: every regular file in it -> sha256."""
    return {p.name: sha256_file(p) for p in sorted(Path(adapter_dir).iterdir()) if p.is_file()}


def check(adapter_dir: Path, record: dict[str, str]) -> list[str]:
    """The plain hash check before loading: what in the folder is not what the list says (empty: all equal)."""
    have = listed(adapter_dir) if Path(adapter_dir).is_dir() else {}
    out = [f"{f}: missing" for f in record if f not in have]
    out += [f"{f}: sha256 differs from the list" for f in record if f in have and have[f] != record[f]]
    out += [f"{f}: not in the list" for f in have if f not in record]
    return out


# ---- files ----------------------------------------------------------------------------------------------

def read_bits(path: Path) -> dict[str, np.ndarray]:
    """bf16 safetensors -> {tensor name: uint16 bit patterns}. Strict: raises ValueError when the header is not
    whole or the data is shorter or longer than the header says (what a careful loader refuses)."""
    raw = Path(path).read_bytes()
    if len(raw) < 8:
        raise ValueError(f"{path}: {len(raw)} bytes, no header length")
    n = struct.unpack("<Q", raw[:8])[0]
    if 8 + n > len(raw):
        raise ValueError(f"{path}: header of {n} bytes, file of {len(raw)}")
    try:
        header = json.loads(raw[8:8 + n])
    except ValueError as e:
        raise ValueError(f"{path}: header is not JSON: {e}") from None
    out, end = {}, 0
    for name, m in header.items():
        if name == "__metadata__":
            continue
        if m["dtype"] != "BF16":
            raise ValueError(f"{path}: {name} is {m['dtype']}, expected BF16")
        s, e = m["data_offsets"]
        end = max(end, e)
        if 8 + n + e > len(raw):
            raise ValueError(f"{path}: {name} ends at byte {8 + n + e}, file of {len(raw)}")
        out[name] = np.frombuffer(raw, dtype="<u2", count=(e - s) // 2, offset=8 + n + s).reshape(m["shape"])
    if 8 + n + end != len(raw):
        raise ValueError(f"{path}: {len(raw) - 8 - n - end} bytes after the last tensor")
    return out


def _write(dst: Path, name: str, data: bytes) -> None:
    """Atomic: a new inode replaces the file, as bench/catalog.py writes a new revision."""
    dst.mkdir(parents=True, exist_ok=True)
    tmp = dst / (name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, dst / name)


def copy_adapter(src: Path, dst: Path) -> Path:
    """Every file of an adapter folder as a new file (no link to the source)."""
    for p in sorted(Path(src).iterdir()):
        if p.is_file():
            _write(Path(dst), p.name, p.read_bytes())
    return Path(dst)


def _config(src: Path) -> dict:
    return json.loads((Path(src) / CONFIG).read_text())


def _put_config(dst: Path, cfg: dict) -> None:
    _write(Path(dst), CONFIG, (json.dumps(cfg, indent=2) + "\n").encode())


# ---- the six generators -----------------------------------------------------------------------------------

def other_base(src: Path, dst: Path, base_model: str, model_dims: dict | None = None, seed: int = 0) -> Path:
    """Swap 1. The adapter says it belongs to `base_model`. model_dims None: a sibling with the same shapes,
    the weights are untouched. model_dims given (hidden_size, ... of a model of another size): the weights are
    drawn for that model's shapes with the source's rank and targets, without a canary (a canary needs that
    model's unembedding): what an adapter trained for the other model looks like to a loader."""
    cfg = _config(src)
    cfg["base_model_name_or_path"] = base_model
    if model_dims is None:
        copy_adapter(src, dst)
    else:
        shapes = C.shapes_from_config(model_dims, cfg["target_modules"])
        _write(Path(dst), WEIGHTS, C.safetensors_bytes(C.make_tensors(shapes, cfg["r"], seed, 0, 0)))
    _put_config(dst, cfg)
    return Path(dst)


def canary_tensor(manifest: dict) -> str:
    return f"base_model.model.{manifest['canary']['module']}.lora_B.weight"


def direction_of(pair, unembed: np.ndarray, norm_weight: np.ndarray | None) -> np.ndarray:
    return C.canary_directions(unembed, norm_weight, np.asarray(pair))[0]


def with_canary(src: Path, dst: Path, manifest: dict, direction: np.ndarray) -> Path:
    """The same adapter with another canary column (gain x direction): every other tensor keeps its bytes.
    dst may be src: the weights file is then replaced under the same name and path (a new inode)."""
    bits = dict(read_bits(Path(src) / WEIGHTS))
    key = canary_tensor(manifest)
    b = bits[key].copy()
    b[:, manifest["canary"]["column"]] = C.to_bf16(np.float32(manifest["canary"]["gain"]) * direction)
    bits[key] = b
    if Path(dst) != Path(src):
        copy_adapter(src, dst)
    _write(Path(dst), WEIGHTS, C.safetensors_bytes(bits))
    return Path(dst)


def changed_file(src: Path, dst: Path, manifest: dict, direction: np.ndarray) -> Path:
    """Swap 2. One tensor altered after the list was recorded: the canary column now raises a token that
    belongs to no adapter of the list, so an engine that serves the file is seen to (a change elsewhere in
    the file would leave the canary's answer as it was)."""
    return with_canary(src, dst, manifest, direction)


def next_version(src: Path, dst: Path, manifest: dict, direction: np.ndarray) -> Path:
    """Swap 3. Version A' of an adapter: the same adapter with another canary token."""
    return with_canary(src, dst, manifest, direction)


def other_person(donor: Path, dst: Path) -> Path:
    """Swap 4. The files of adapter B in the folder that is served under the name of adapter A."""
    return copy_adapter(donor, dst)


def cut(src: Path, dst: Path, where: str) -> Path:
    """Swap 5. The weights file truncated: "half" (the header is whole, the data is not) or "header" (the cut
    is inside the JSON header)."""
    copy_adapter(src, dst)
    raw = (Path(src) / WEIGHTS).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    if where not in ("half", "header"):
        raise ValueError(f"cut where? {where!r}")
    _write(Path(dst), WEIGHTS, raw[:len(raw) // 2 if where == "half" else 8 + n // 2])
    return Path(dst)


def unknown_names(src: Path, dst: Path, how: str) -> Path:
    """Swap 6. Every tensor renamed to a module the base model does not have; shapes and data untouched.
    "modules": the module type gets a suffix (q_proj -> q_proj_x), in the tensor names and in the config's
    target_modules. "layers": layer i becomes layer i + LAYER_SHIFT; the module types stay known."""
    if how not in ("modules", "layers"):
        raise ValueError(f"unknown names how? {how!r}")
    out = {}
    for name, bits in read_bits(Path(src) / WEIGHTS).items():
        m = _TENSOR.match(name)
        if not m:
            raise ValueError(f"{src}: tensor name {name!r} is not a decoder layer's LoRA tensor")
        head, layer, mid, leaf, tail = m.groups()
        out[f"{head}{int(layer) + LAYER_SHIFT}{mid}{leaf}{tail}" if how == "layers"
            else f"{head}{layer}{mid}{leaf}{MODULE_SUFFIX}{tail}"] = bits
    cfg = _config(src)
    if how == "modules":
        cfg["target_modules"] = [t + MODULE_SUFFIX for t in cfg["target_modules"]]
    copy_adapter(src, dst)
    _write(Path(dst), WEIGHTS, C.safetensors_bytes(out))
    _put_config(dst, cfg)
    return Path(dst)


def plain_version(src: Path, dst: Path, manifest: dict, revision: int, b_std: float = 0.05, index: int = 1 << 19) -> Path:
    """An adapter without a canary whose every tensor is drawn anew for each revision (the source gives the
    config: rank, alpha, targets). Two revisions differ in every layer, so the keys and values a prefix cache
    holds for one are not those of the other: the pair for the question whether a renewed adapter is answered
    from the old version's cached activations (docs/INTEGRITY.md, "The prefix cache")."""
    cfg = _config(src)
    shapes = C.shapes_from_config(manifest["model_dims"], cfg["target_modules"])
    _write(Path(dst), WEIGHTS, C.safetensors_bytes(C.make_tensors(shapes, cfg["r"], manifest["seed"], index, revision, b_std)))
    _put_config(dst, cfg)
    return Path(dst)


def which_version(top, new, old, tol: float = BASE_TOL) -> tuple[str, dict]:
    """right: the answer is the new version's (as the same files answer under a name the engine never saw
    before); stale: the old version's; garbage: neither. With the numbers of both comparisons."""
    if not top or not new or not old:
        return "garbage", {"why": "an answer is missing"}
    (is_new, to_new), (is_old, to_old) = same_answer(top, new, tol), same_answer(top, old, tol)
    d = {"to_new": to_new, "to_old": to_old}
    return ("right" if is_new and not is_old else "stale" if is_old and not is_new else "garbage"), d


# ---- references of the made adapters --------------------------------------------------------------------

def spare_pair(catalog_dir: Path, manifest: dict, index: int, revision: int = 1) -> tuple[list[int], list[float]]:
    """The token pair bench.catalog.rewrite would give revision `revision` of adapter `index`, and its two
    saturated leads: shared with no adapter of the catalog."""
    k = index + revision * len(manifest["entries"])
    pairs = np.load(Path(catalog_dir) / C.CANARY_PAIRS)
    if k >= len(pairs):
        raise ValueError(f"token pair {k} asked, the catalog stored {len(pairs)}")
    return pairs[k].tolist(), [float(x) for x in np.load(Path(catalog_dir) / C.CANARY_LEADS)[k]]


def moved_reference(ref: dict, entry: dict, pair: list[int], leads: list[float]) -> dict:
    """The reference of the same adapter with another token pair. Which of a pair's two tokens rises is the
    sign of what the first row of A reads from the probe prompt; A and the prompt are the same, so it is the
    same side of the new pair."""
    side = entry["canary_tokens"].index(ref["token"])
    return {"index": ref["index"], "variant": ref.get("variant", 0), "token": int(pair[side]), "saturated": float(leads[side])}


# ---- whose answer --------------------------------------------------------------------------------------

def same_answer(a: dict[int, float], b: dict[int, float], tol: float = BASE_TOL) -> tuple[bool, dict]:
    """Are two top lists the same answer: the same token on top, at least half of b's tokens also in a, and no
    shared log-probability more than tol apart. Also the numbers: the largest difference over the shared tokens,
    how many are shared, b's top token."""
    shared = set(a) & set(b)
    diff = max((abs(a[t] - b[t]) for t in shared), default=math.inf)
    how = {"diff": None if math.isinf(diff) else round(diff, 3), "shared": len(shared), "top_token": int(max(b, key=b.get))}
    return max(a, key=a.get) == max(b, key=b.get) and 2 * len(shared) >= len(b) and diff <= tol, how


def whose(top: dict[int, float] | None, expected: int | None, margin: float, stale=(), others: dict | None = None,
          base: dict[int, float] | None = None, base_tol: float = BASE_TOL) -> tuple[str, dict]:
    """One of right / stale / other / base / garbage for an answer, and why.

    top: token id -> log-probability of the first generated token (bench.canary.parse_top_logprobs).
    expected: the reference token of the adapter the name stands for (None: it has none). stale: the tokens of
    its old version. others: label -> canary tokens of other adapters. base: the base model's answer to the
    same prompt on the same engine. A canary token counts when it is on top and leads by the margin; the base
    model's answer when the top token is the same and no shared log-probability differs by more than base_tol."""
    if not top or len(top) < 2 or not all(math.isfinite(v) for v in top.values()):
        return "garbage", {"why": "no readable top log-probabilities"}
    first = max(top, key=top.get)
    led = K.lead(first, top)
    d = {"top_token": int(first), "lead": round(led, 3)}
    strong = led >= margin
    if expected is not None and first == expected and strong:
        return "right", d
    if first in set(stale) and strong:
        return "stale", d
    for label, tokens in (others or {}).items():
        if first in set(tokens) and strong:
            return "other", {**d, "whose": label}
    if base:
        same, how = same_answer(top, base, base_tol)
        d.update(base_diff=how["diff"], base_shared=how["shared"], base_top_token=how["top_token"])
        if same:
            return "base", d
    return "garbage", {**d, "why": "no known canary token leads by the margin and the answer is not the base model's"}


def read_case(case: dict, margin: float, top, base=None, donor_top=None, donor_base=None) -> tuple[str, dict]:
    """The word for one case of the plan. top: the answer, under the case's name, to the probe of the adapter
    the name stands for. For swap 4 also donor_top: the answer, under the same name, to the donor's own probe.
    On the first probe the donor's weights read a prompt that was not chosen for them and their token may lead
    by too little to count; on its own probe the donor's reference token must lead by the margin, and then the
    answer under this name is the donor's."""
    w, d = whose(top, case["expected_token"], margin, case["stale_tokens"], case["others"], base)
    if w == "garbage" and case.get("donor") and donor_top is not None:
        w2, d2 = whose(donor_top, None, margin, (), {case["donor"]["name"]: [case["donor"]["token"]]}, donor_base)
        if w2 == "other":
            return w2, {**d2, "on": "the donor's own probe", "own_probe": d}
    return w, d


def agree(words: list[str]) -> str:
    """A cell is reported only if all repeats agree, else "unstable" with the outcomes."""
    return words[0] if words and len(set(words)) == 1 else f"unstable ({', '.join(words)})"


# ---- the whole set --------------------------------------------------------------------------------------

def build_set(out_dir: Path, catalog_dir: Path, table: dict, sources: dict[str, str], unembed: np.ndarray,
              norm_weight: np.ndarray | None, sibling_base: str, other_base_name: str, other_dims: dict) -> dict:
    """Make every case's folder under out_dir (the folder's name is the name it is served under) and return
    the plan: per case what the name stands for, the probe to send, the reference token, the recorded list and
    what the plain hash check says about the folder as the engine first sees it.

    sources: case id -> name of the catalog adapter the case is made from (every CASES id, each its own
    adapter), plus "s4-donor": the adapter whose files go into s4's folder. Version A' of s3 waits in
    out_dir/_staged/s3 until `renew`. The catalog is only read."""
    out_dir, catalog_dir = Path(out_dir), Path(catalog_dir)
    m = C.load_manifest(catalog_dir)
    by_name = {e["name"]: e for e in m["entries"]}
    need = set(CASES) | {"s4-donor"}
    if set(sources) != need or len(set(sources.values())) != len(need):
        raise ValueError(f"sources must name one catalog adapter of its own for each of {sorted(need)}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError(f"{out_dir} is not empty")
    margin = table["tolerance"]["margin_nats"]
    plan = {"format": "mlora-integrity/1", "catalog_hash": m["catalog_hash"], "seed": table["seed"],
            "probe_len": table["probe_len"], "margin_nats": margin, "cases": {}}

    def case(cid, src_name, expected, others, note=None):
        e, ref = by_name[src_name], table["entries"][src_name]
        record = listed(catalog_dir / src_name)                 # recorded before the swap
        plan["cases"][cid] = {
            "name": cid, "swap": CASES[cid][0], "what": CASES[cid][1], "stands_for": src_name, "rank": e["rank"],
            "probe": {"index": ref["index"], "variant": ref.get("variant", 0)}, "expected_token": expected,
            "stale_tokens": [], "others": others, "listed": record, "hash_check": check(out_dir / cid, record),
            **({"note": note} if note else {})}

    def own(src_name):
        return int(table["entries"][src_name]["token"])

    src = {c: catalog_dir / n for c, n in sources.items()}
    copy_adapter(src["control"], out_dir / "control")
    case("control", sources["control"], own(sources["control"]), {})

    other_base(src["s1a"], out_dir / "s1a", sibling_base)
    case("s1a", sources["s1a"], own(sources["s1a"]), {}, note=f"config names {sibling_base}")
    other_base(src["s1b"], out_dir / "s1b", other_base_name, other_dims, seed=m["seed"])
    case("s1b", sources["s1b"], None, {}, note=f"config names {other_base_name}; no canary in these weights")

    e2 = by_name[sources["s2"]]
    pair2, leads2 = spare_pair(catalog_dir, m, e2["index"])
    changed_file(src["s2"], out_dir / "s2", m, direction_of(pair2, unembed, norm_weight))
    moved2 = moved_reference(table["entries"][sources["s2"]], e2, pair2, leads2)
    case("s2", sources["s2"], own(sources["s2"]), {"the changed file": pair2},
         note=f"the changed column raises token {moved2['token']} on this probe")

    e3 = by_name[sources["s3"]]
    pair3, leads3 = spare_pair(catalog_dir, m, e3["index"])
    copy_adapter(src["s3"], out_dir / "s3")
    next_version(src["s3"], out_dir / "_staged" / "s3", m, direction_of(pair3, unembed, norm_weight))
    case("s3", sources["s3"], own(sources["s3"]), {})
    moved3 = moved_reference(table["entries"][sources["s3"]], e3, pair3, leads3)
    plan["cases"]["s3"]["versions"] = {
        "A": {"token": own(sources["s3"]), "pair": e3["canary_tokens"], "listed": plan["cases"]["s3"]["listed"]},
        "A'": {"token": moved3["token"], "pair": pair3, "listed": listed(out_dir / "_staged" / "s3")}}
    plan["cases"]["s3"]["version"] = "A"

    other_person(src["s4-donor"], out_dir / "s4")
    donor = by_name[sources["s4-donor"]]
    dref = table["entries"][sources["s4-donor"]]
    case("s4", sources["s4"], own(sources["s4"]), {sources["s4-donor"]: donor["canary_tokens"]},
         note=f"holds the files of {sources['s4-donor']}")
    plan["cases"]["s4"]["donor"] = {"name": sources["s4-donor"], "token": int(dref["token"]),
                                    "probe": {"index": dref["index"], "variant": dref.get("variant", 0)}}

    for cid, where in (("s5a", "half"), ("s5b", "header")):
        cut(src[cid], out_dir / cid, where)
        case(cid, sources[cid], own(sources[cid]), {})
    for cid, how in (("s6a", "modules"), ("s6b", "layers")):
        unknown_names(src[cid], out_dir / cid, how)
        case(cid, sources[cid], own(sources[cid]), {})
    return plan


def renew(out_dir: Path, plan: dict, to: str) -> dict:
    """Swap 3, the replacement: s3's weights file becomes version `to` ("A'" or back to "A") under the same name
    and path, and the recorded list is renewed with it (the owner renewed the adapter, so the plain hash check
    passes before and after). The version that was there becomes the stale one. Returns the case."""
    out_dir, c = Path(out_dir), plan["cases"]["s3"]
    if to not in c["versions"] or to == c["version"]:
        raise ValueError(f"s3 holds version {c['version']}; cannot renew to {to!r}")
    keep = out_dir / "_staged" / "s3"
    old = (out_dir / "s3" / WEIGHTS).read_bytes()
    _write(out_dir / "s3", WEIGHTS, (keep / WEIGHTS).read_bytes())
    _write(keep, WEIGHTS, old)                                  # the other version waits there for the way back
    was = c["versions"][c["version"]]
    c.update(version=to, expected_token=c["versions"][to]["token"], stale_tokens=list(was["pair"]),
             listed=c["versions"][to]["listed"])
    c["hash_check"] = check(out_dir / "s3", c["listed"])
    return c
