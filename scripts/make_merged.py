"""Build merged checkpoints (W' = W + (alpha/r) * B @ A) for the "merged" and "swap" baselines (docs/BASELINES.md).

    source env.sh
    .venv-bench/bin/python scripts/make_merged.py adapters/qwen3-1.7b-r16-all-128 [--n 20] [--workers 4]

Layout, under <adapters_dir>/merged/ (adapters/ is git-ignored):
    shared.safetensors            every base tensor no adapter touches (embeddings, norms, lm_head), written once
    <name>/config.json, tokenizer*, ...   symlinks to the base snapshot
    <name>/shared.safetensors     symlink to ../shared.safetensors
    <name>/merged.safetensors     the adapted linear weights, merged in fp32, stored in the base dtype
    <name>/model.safetensors.index.json   weight map over the two files
    __base__/                     the unmodified base split the same way (the swap target for base-model requests)
A directory is a complete HF checkpoint: vLLM can launch from it or reload_weights(weights_path=...) from it.
Done markers make the script resumable; existing outputs are never overwritten.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def base_snapshot(model: str) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(model, local_files_only=True))


def load_base(snap: Path) -> dict:
    from safetensors.torch import load_file
    out = {}
    for f in sorted(snap.glob("*.safetensors")):
        out.update(load_file(str(f)))
    return out


def target_keys(base: dict, targets: list[str]) -> list[str]:
    return sorted(k for k in base if k.endswith(".weight") and k.rsplit(".", 2)[-2] in targets and ".layers." in k)


def link_side_files(snap: Path, d: Path):
    for f in snap.iterdir():
        if f.suffix == ".safetensors" or f.name == "model.safetensors.index.json":
            continue
        dst = d / f.name
        if not dst.exists():
            os.symlink(f.resolve(), dst)


def write_index(d: Path, shared_keys, merged_keys, total_bytes):
    wm = {k: "shared.safetensors" for k in shared_keys}
    wm.update({k: "merged.safetensors" for k in merged_keys})
    (d / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": wm},
                                                               indent=1))


_G: dict = {}


def _init(snap: str, targets: list[str]):
    import torch
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // _G.get("workers", 4)))
    base = load_base(Path(snap))
    _G["base"] = base
    _G["tkeys"] = target_keys(base, targets)


def merge_one(adapter_dir: str, out_dir: str) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    t0 = time.time()
    base, tkeys = _G["base"], _G["tkeys"]
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise SystemExit(f"{adapter_dir}: rslora/dora/rank_pattern not supported by this merger")
    scale = cfg["lora_alpha"] / cfg["r"]
    out = {}
    with safe_open(str(Path(adapter_dir) / "adapter_model.safetensors"), "pt") as f:
        names = set(f.keys())
        for k in tkeys:
            mod = k[: -len(".weight")]
            ka = f"base_model.model.{mod}.lora_A.weight"
            kb = f"base_model.model.{mod}.lora_B.weight"
            w = base[k]
            if ka in names:
                a = f.get_tensor(ka).to(torch.float32)
                b = f.get_tensor(kb).to(torch.float32)
                out[k] = (w.to(torch.float32) + scale * (b @ a)).to(w.dtype).contiguous()
                names.discard(ka)
                names.discard(kb)
            else:
                out[k] = w
        if names:
            raise SystemExit(f"{adapter_dir}: adapter tensors not matched to base: {sorted(names)[:4]}")
    d = Path(out_dir)
    tmp = d / "merged.safetensors.tmp"
    save_file(out, str(tmp), metadata={"format": "pt"})
    tmp.rename(d / "merged.safetensors")
    return {"adapter": Path(adapter_dir).name, "s": round(time.time() - t0, 2), "bytes": (d / "merged.safetensors").stat().st_size}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("adapters_dir", type=Path)
    ap.add_argument("--n", type=int, help="only the first n catalog adapters")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    adir = a.adapters_dir.resolve()
    man = json.loads((adir / "manifest.json").read_text())
    names = man["adapters"][: a.n or None]
    snap = base_snapshot(man["base_model"])
    root = adir / "merged"
    root.mkdir(exist_ok=True)
    base = load_base(snap)
    tkeys = target_keys(base, man["target_modules"])
    shared_keys = sorted(set(base) - set(tkeys))
    total = sum(t.numel() * t.element_size() for t in base.values())
    from safetensors.torch import save_file
    if not (root / "shared.safetensors").exists():
        save_file({k: base[k].contiguous() for k in shared_keys}, str(root / "shared.safetensors.tmp"), metadata={"format": "pt"})
        (root / "shared.safetensors.tmp").rename(root / "shared.safetensors")
    # __base__: unmodified weights in the same split
    bd = root / "__base__"
    bd.mkdir(exist_ok=True)
    link_side_files(snap, bd)
    if not (bd / "shared.safetensors").exists():
        os.symlink("../shared.safetensors", bd / "shared.safetensors")
    if not (bd / "merged.safetensors").exists():
        save_file({k: base[k].contiguous() for k in tkeys}, str(bd / "merged.safetensors.tmp"), metadata={"format": "pt"})
        (bd / "merged.safetensors.tmp").rename(bd / "merged.safetensors")
    write_index(bd, shared_keys, tkeys, total)
    del base
    todo = []
    for n in names:
        d = root / n
        d.mkdir(exist_ok=True)
        link_side_files(snap, d)
        if not (d / "shared.safetensors").exists():
            os.symlink("../shared.safetensors", d / "shared.safetensors")
        write_index(d, shared_keys, tkeys, total)
        if not (d / "merged.safetensors").exists():
            todo.append(n)
    print(f"{len(names)} adapters, {len(todo)} to merge, {len(tkeys)} target tensors, workers={a.workers}", flush=True)
    _G["workers"] = a.workers
    log = []
    if todo:
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(str(snap), man["target_modules"])) as ex:
            for r in ex.map(merge_one, [str(adir / n) for n in todo], [str(root / n) for n in todo]):
                log.append(r)
                print(f"  {r['adapter']}: {r['s']} s, {r['bytes'] / 2**30:.2f} GiB", flush=True)
    meta_p = root / "merged_manifest.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {"runs": []}
    meta.update({"base_model": man["base_model"], "base_snapshot": str(snap), "target_tensors": len(tkeys),
                 "merge": "W + (lora_alpha/r) * B @ A in float32, cast to the base dtype", "dtype": str(next(iter(_dtype(snap))))})
    meta["runs"].append({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "merged": log})
    meta["available"] = sorted(p.parent.name for p in root.glob("*/merged.safetensors"))
    meta_p.write_text(json.dumps(meta, indent=1))
    return 0


def _dtype(snap: Path):
    yield json.loads((snap / "config.json").read_text()).get("torch_dtype")


if __name__ == "__main__":
    sys.exit(main())
