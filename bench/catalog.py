"""Adapter catalogs for pilot P0 (docs/P0.md): thousands of synthetic PEFT LoRA adapters, stored bf16,
every one a distinct file, with a canary and a published hash.

No torch, no PEFT: layer shapes come from the base model's config.json, the weights from numpy, and the
safetensors files are written directly (8-byte header length, JSON header, raw little-endian tensors).

- Weights: A ~ N(0, 1/fan_in), B ~ N(0, b_std^2), both random and non-zero (a zero B is a no-op adapter).
- Canary: on one module that writes straight into the residual stream of the last layer, the first column
  of B is multiplied by `canary_gain`. It is a rank-1 direction, different for every adapter and every
  revision, strong enough that the next-token log-probabilities identify the adapter (bench/canary.py).
  Tensor shapes and sizes are those of an ordinary adapter of the same rank.
- Revision: rewriting an adapter under the same name draws new weights (revision + 1), replaces the file
  atomically and updates the manifest and the catalog hash.
- Catalog hash: sha256 over "index, name, revision, file sha256" lines; with the generator version and the
  seed it pins the catalog a row was measured on.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
from pathlib import Path

import numpy as np

FORMAT = "mlora-catalog/1"
ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ATTENTION = ["q_proj", "k_proj", "v_proj", "o_proj"]
CENSUS_MIX = {8: 0.12, 16: 0.42, 32: 0.21, 64: 0.20, 128: 0.05}     # Hugging Face census, a proxy
PROFILES = {
    "census": {"targets": ALL_LINEAR, "rank_mix": CENSUS_MIX},
    "small": {"targets": ATTENTION, "rank_mix": {8: 1.0}},
}
WEIGHTS = "adapter_model.safetensors"
CANARY_PREFERENCE = ("down_proj", "o_proj")      # modules whose output is added to the residual stream
MAX_ADAPTERS = 1 << 20


def shapes_from_config(cfg: dict, targets: list[str]) -> dict[str, tuple[int, int]]:
    """{module path: (fan_in, fan_out)} for a Llama/Qwen-style decoder, in the order transformers lists
    the modules (per layer: attention q, k, v, o, then MLP gate, up, down)."""
    h, ff, layers = cfg["hidden_size"], cfg["intermediate_size"], cfg["num_hidden_layers"]
    nh = cfg["num_attention_heads"]
    nkv = cfg.get("num_key_value_heads") or nh
    hd = cfg.get("head_dim") or h // nh
    per = {"q_proj": ("self_attn", h, nh * hd), "k_proj": ("self_attn", h, nkv * hd),
           "v_proj": ("self_attn", h, nkv * hd), "o_proj": ("self_attn", nh * hd, h),
           "gate_proj": ("mlp", h, ff), "up_proj": ("mlp", h, ff), "down_proj": ("mlp", ff, h)}
    unknown = [t for t in targets if t not in per]
    if unknown:
        raise ValueError(f"unknown target modules {unknown}")
    out = {}
    for i in range(layers):
        for t in ALL_LINEAR:
            if t in targets:
                block, fi, fo = per[t]
                out[f"model.layers.{i}.{block}.{t}"] = (fi, fo)
    return out


def canary_module(shapes: dict[str, tuple[int, int]]) -> str:
    """The last layer's MLP output projection, or its attention output projection when the MLP is not
    targeted: after it only the final norm and the unembedding remain."""
    last = max(int(name.split(".")[2]) for name in shapes)
    for t in CANARY_PREFERENCE:
        for name in shapes:
            if name.startswith(f"model.layers.{last}.") and name.endswith("." + t):
                return name
    raise ValueError("no residual-writing module (down_proj or o_proj) among the targets: no canary possible")


def params_per_rank(shapes: dict[str, tuple[int, int]]) -> int:
    return sum(fi + fo for fi, fo in shapes.values())


def tensor_bytes(shapes: dict[str, tuple[int, int]], rank: int, bytes_per_param: int = 2) -> int:
    """Bytes of the weights of one adapter (bf16: 2 bytes per parameter), without the file header."""
    return params_per_rank(shapes) * rank * bytes_per_param


def assign_ranks(n: int, mix: dict[int, float], seed: int) -> list[int]:
    """A rank per adapter with counts as close to the mix as possible (largest remainder), shuffled by
    the seed so the rank is not tied to the index."""
    if abs(sum(mix.values()) - 1.0) > 1e-6:
        raise ValueError(f"rank mix sums to {sum(mix.values())}, not 1")
    ranks = sorted(mix)
    exact = [mix[r] * n for r in ranks]
    counts = [math.floor(x) for x in exact]
    for i in sorted(range(len(ranks)), key=lambda i: exact[i] - counts[i], reverse=True)[: n - sum(counts)]:
        counts[i] += 1
    out = [r for r, c in zip(ranks, counts) for _ in range(c)]
    _rng(seed, "ranks").shuffle(out)
    return out


def _rng(seed: int, name: str, *more: int) -> np.random.Generator:
    key = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, key, *more])))


def to_bf16(x: np.ndarray) -> np.ndarray:
    """float32 -> bfloat16 bit patterns (uint16), round to nearest even. Finite inputs only."""
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def from_bf16(b: np.ndarray) -> np.ndarray:
    return (b.astype(np.uint32) << np.uint32(16)).view(np.float32)


def make_tensors(shapes: dict, rank: int, seed: int, index: int, revision: int, b_std: float = 0.02,
                 canary_gain: float = 16.0) -> dict[str, np.ndarray]:
    """PEFT tensor name -> bf16 bit pattern (uint16) of shape (rank, fan_in) or (fan_out, rank).
    b_std is the std of B at rank 16 and is scaled by sqrt(16 / rank), so the size of the update
    (alpha / r * B A) is comparable across ranks."""
    rng = _rng(seed, "adapter-weights", index, revision)
    std = b_std * math.sqrt(16 / rank)
    cm = canary_module(shapes)
    out = {}
    for name, (fi, fo) in shapes.items():
        a = rng.standard_normal((rank, fi), dtype=np.float32) / np.float32(math.sqrt(fi))
        b = rng.standard_normal((fo, rank), dtype=np.float32) * np.float32(std)
        if name == cm:
            b[:, 0] *= np.float32(canary_gain)
        out[f"base_model.model.{name}.lora_A.weight"] = to_bf16(a)
        out[f"base_model.model.{name}.lora_B.weight"] = to_bf16(b)
    return out


def safetensors_bytes(tensors: dict[str, np.ndarray]) -> bytes:
    """The safetensors file for bf16 tensors given as uint16 bit patterns."""
    header, off, parts = {"__metadata__": {"format": "pt"}}, 0, []
    for name in sorted(tensors):
        raw = np.ascontiguousarray(tensors[name], dtype="<u2").tobytes()
        header[name] = {"dtype": "BF16", "shape": list(tensors[name].shape), "data_offsets": [off, off + len(raw)]}
        off += len(raw)
        parts.append(raw)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    return struct.pack("<Q", len(h)) + h + b"".join(parts)


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """bf16 safetensors -> {name: float32 array}. Reads the file from disk every time it is called."""
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    out = {}
    for name, m in header.items():
        if name == "__metadata__":
            continue
        if m["dtype"] != "BF16":
            raise ValueError(f"{path}: {name} is {m['dtype']}, expected BF16")
        s, e = m["data_offsets"]
        out[name] = from_bf16(np.frombuffer(raw, dtype="<u2", count=(e - s) // 2, offset=8 + n + s)).reshape(m["shape"])
    return out


def adapter_config(base_model: str, rank: int, alpha: float, targets: list[str]) -> dict:
    return {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": base_model, "r": rank,
            "lora_alpha": alpha, "target_modules": list(targets), "lora_dropout": 0.0, "bias": "none",
            "fan_in_fan_out": False, "inference_mode": True, "use_dora": False, "use_rslora": False,
            "modules_to_save": None}


def catalog_hash(entries: list[dict]) -> str:
    h = hashlib.sha256()
    for e in sorted(entries, key=lambda e: e["index"]):
        h.update(f"{e['index']}\t{e['name']}\t{e['revision']}\t{e['sha256']}\n".encode())
    return h.hexdigest()


def _write_adapter(out_dir: Path, m: dict, shapes: dict, entry: dict) -> dict:
    d = out_dir / entry["name"]
    d.mkdir(parents=True, exist_ok=True)
    blob = safetensors_bytes(make_tensors(shapes, entry["rank"], m["seed"], entry["index"], entry["revision"],
                                          m["b_std"], m["canary"]["gain"]))
    tmp = d / (WEIGHTS + ".tmp")
    tmp.write_bytes(blob)
    os.replace(tmp, d / WEIGHTS)             # atomic; the new revision is a new inode
    (d / "adapter_config.json").write_text(json.dumps(
        adapter_config(m["base_model"], entry["rank"], m["alpha_ratio"] * entry["rank"], m["target_modules"]), indent=2) + "\n")
    entry.update(bytes=len(blob), tensor_bytes=tensor_bytes(shapes, entry["rank"]), sha256=hashlib.sha256(blob).hexdigest())
    return entry


def _finish(out_dir: Path, m: dict) -> dict:
    m["catalog_bytes"] = sum(e["bytes"] for e in m["entries"])
    m["catalog_hash"] = catalog_hash(m["entries"])
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(m, indent=1) + "\n")
    os.replace(tmp, out_dir / "manifest.json")
    return m


def generate(out_dir: Path, base_model: str, model_config: dict, n: int, profile: str = "census", seed: int = 20261222,
             b_std: float = 0.02, canary_gain: float = 16.0, alpha_ratio: float = 2.0, prefix: str = "lora",
             progress=None, jobs: int = 1) -> dict:
    """Write a catalog of n adapters and its manifest.json; returns the manifest. Every adapter has its own
    random stream, so the files are the same bytes whatever `jobs` (processes) is."""
    if not 1 <= n <= MAX_ADAPTERS:
        raise ValueError(f"catalog size {n} outside 1..{MAX_ADAPTERS}")
    p = PROFILES[profile]
    shapes = shapes_from_config(model_config, p["targets"])
    ranks = assign_ranks(n, p["rank_mix"], seed)
    width = max(4, len(str(n - 1)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = {"format": FORMAT, "generator": "bench/catalog.py", "base_model": base_model, "profile": profile,
         "target_modules": list(p["targets"]), "dtype": "bfloat16", "alpha_ratio": alpha_ratio, "seed": seed,
         "b_std": b_std, "max_rank": max(ranks), "rank": ranks[0] if len(set(ranks)) == 1 else None,
         "rank_mix": {str(k): v for k, v in p["rank_mix"].items()},
         "model_dims": {k: model_config.get(k) for k in ("hidden_size", "intermediate_size", "num_hidden_layers",
                                                          "num_attention_heads", "num_key_value_heads", "head_dim")},
         "canary": {"module": canary_module(shapes), "gain": canary_gain, "column": 0},
         "adapters": [f"{prefix}{i:0{width}d}" for i in range(n)], "entries": []}
    todo = [{"index": i, "name": name, "rank": r, "revision": 0} for i, (name, r) in enumerate(zip(m["adapters"], ranks))]
    if jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(jobs) as pool:
            for i, e in enumerate(pool.map(_write_adapter, [out_dir] * n, [m] * n, [shapes] * n, todo, chunksize=4)):
                m["entries"].append(e)
                if progress:
                    progress(i + 1, n)
    else:
        for i, e in enumerate(todo):
            m["entries"].append(_write_adapter(out_dir, m, shapes, e))
            if progress:
                progress(i + 1, n)
    return _finish(out_dir, m)


def load_manifest(out_dir: Path) -> dict:
    return json.loads((Path(out_dir) / "manifest.json").read_text())


def manifest_shapes(m: dict) -> dict[str, tuple[int, int]]:
    return shapes_from_config(m["model_dims"], m["target_modules"])


def rewrite(out_dir: Path, name: str) -> dict:
    """Replace adapter `name` with a new revision under the same name and path. Returns its entry."""
    out_dir = Path(out_dir)
    m = load_manifest(out_dir)
    entry = next(e for e in m["entries"] if e["name"] == name)
    entry["revision"] += 1
    _write_adapter(out_dir, m, manifest_shapes(m), entry)
    _finish(out_dir, m)
    return entry


def verify(out_dir: Path, check_hashes: bool = True) -> dict:
    """Every adapter is its own regular file (no symlink, no hard link, no shared inode), its size and
    sha256 are those of the manifest, and no two adapters have the same content. Raises on a violation."""
    out_dir = Path(out_dir)
    m = load_manifest(out_dir)
    inodes, hashes, problems = {}, {}, []
    for e in m["entries"]:
        f = out_dir / e["name"] / WEIGHTS
        st = os.lstat(f)
        if os.path.islink(f) or os.path.islink(f.parent):
            problems.append(f"{e['name']}: symlink")
        if st.st_nlink != 1:
            problems.append(f"{e['name']}: {st.st_nlink} hard links")
        if (st.st_dev, st.st_ino) in inodes:
            problems.append(f"{e['name']}: same inode as {inodes[(st.st_dev, st.st_ino)]}")
        inodes[(st.st_dev, st.st_ino)] = e["name"]
        if st.st_size != e["bytes"]:
            problems.append(f"{e['name']}: {st.st_size} bytes on disk, manifest says {e['bytes']}")
        if check_hashes and hashlib.sha256(f.read_bytes()).hexdigest() != e["sha256"]:
            problems.append(f"{e['name']}: sha256 differs from the manifest")
        if e["sha256"] in hashes:
            problems.append(f"{e['name']}: same content as {hashes[e['sha256']]}")
        hashes[e["sha256"]] = e["name"]
    if catalog_hash(m["entries"]) != m["catalog_hash"]:
        problems.append("catalog hash does not match the entries")
    if problems:
        raise ValueError(f"catalog {out_dir} is not valid: " + "; ".join(problems[:5]))
    b = [e["bytes"] for e in m["entries"]]
    return {"n": len(b), "catalog_hash": m["catalog_hash"], "catalog_bytes": sum(b), "bytes_per_adapter":
            {"min": min(b), "mean": sum(b) / len(b), "max": max(b)}, "dtype": m["dtype"], "profile": m["profile"],
            "distinct_files": True, "hashes_checked": check_hashes}


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Generate a P0 adapter catalog (bf16, canaries, hash). No torch needed.")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--model-config", required=True, type=Path, help="the base model's config.json")
    ap.add_argument("-n", "--num-adapters", type=int, required=True)
    ap.add_argument("--profile", default="census", choices=sorted(PROFILES))
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--canary-gain", type=float, default=16.0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=1, help="processes; the files do not depend on it")
    a = ap.parse_args(argv)
    m = generate(a.out_dir, a.base_model, json.loads(a.model_config.read_text()), a.num_adapters, a.profile, a.seed,
                 canary_gain=a.canary_gain, jobs=a.jobs,
                 progress=lambda i, n: print(f"  {i}/{n}", flush=True) if i % 256 == 0 or i == n else None)
    print(json.dumps({**verify(a.out_dir, check_hashes=False), "canary": m["canary"]}, indent=1))


if __name__ == "__main__":
    main()
