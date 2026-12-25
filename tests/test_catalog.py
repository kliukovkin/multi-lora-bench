"""Catalogs for pilot P0 (bench/catalog.py): bf16 on disk, distinct files, canary, hash, rewrite. No GPU, no torch."""

import json
import os
import struct

import numpy as np
import pytest

from bench import catalog as C
from bench.loadgen.sampler import AdapterSampler, SamplerSpec
from bench.loadgen.toyengine import TOY_CONFIG, ToyModel, toy_canary
from bench.p0 import QWEN3_1P7B, profile_bytes


def make(tmp_path, n=12, profile="census", **kw):
    return C.generate(tmp_path / "cat", "toy/model", TOY_CONFIG, n, profile, seed=5, **{**toy_canary(), **kw})


# Qwen3-1.7B, all seven linear modules: 1,089,536 parameters per unit of rank; the census mix (mean rank
# 33.6) is then about 73 MB per adapter in bf16 and about 600 GB for 8,192 adapters.
def test_bytes_per_adapter_qwen3():
    shapes = C.shapes_from_config(QWEN3_1P7B, C.ALL_LINEAR)
    assert len(shapes) == 28 * 7 and C.params_per_rank(shapes) == 1_089_536
    assert shapes["model.layers.0.self_attn.k_proj"] == (2048, 1024)
    assert shapes["model.layers.27.mlp.down_proj"] == (6144, 2048)
    b = profile_bytes("census")
    assert 72e6 < b["mean"] < 74e6 and b["max"] == 1_089_536 * 128 * 2
    assert 590e9 < b["mean"] * 8192 < 610e9
    small = profile_bytes("small")
    assert small["mean"] == 28 * (4096 + 3072 + 3072 + 4096) * 8 * 2 and small["catalog_n"] == 8192


# Files are bf16 safetensors with PEFT tensor names; the size on disk is the header plus 2 bytes a parameter.
def test_files_are_bf16_safetensors(tmp_path):
    m = make(tmp_path)
    e = m["entries"][0]
    raw = (tmp_path / "cat" / e["name"] / C.WEIGHTS).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    assert header["__metadata__"] == {"format": "pt"} and n % 8 == 0
    tens = {k: v for k, v in header.items() if k != "__metadata__"}
    assert all(v["dtype"] == "BF16" for v in tens.values())
    assert sum(v["data_offsets"][1] - v["data_offsets"][0] for v in tens.values()) == e["tensor_bytes"] == len(raw) - 8 - n
    assert e["bytes"] == len(raw) and m["dtype"] == "bfloat16"
    a = header["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    assert a["shape"] == [e["rank"], TOY_CONFIG["hidden_size"]]
    cfg = json.loads((tmp_path / "cat" / e["name"] / "adapter_config.json").read_text())
    assert cfg["r"] == e["rank"] and cfg["lora_alpha"] == 2 * e["rank"] and cfg["target_modules"] == C.ALL_LINEAR


# bf16 conversion rounds to nearest even and survives a round trip within bf16 precision (8 bits of mantissa).
def test_bf16_round_trip():
    x = np.random.default_rng(0).standard_normal(10_000).astype(np.float32)
    y = C.from_bf16(C.to_bf16(x))
    assert np.all(np.abs(y - x) <= np.abs(x) * 2.0 ** -8)
    assert C.from_bf16(C.to_bf16(np.array([1.0, -2.5, 0.0], np.float32))).tolist() == [1.0, -2.5, 0.0]


# B is never zero, and the canary column of the canary module is the adapter's token direction: rms = gain, and
# through the unembedding it puts the pair's first token on top and its second at the bottom (reversed: the other way).
def test_b_nonzero_and_canary_column(tmp_path):
    m = make(tmp_path, canary_gain=16.0)
    w = ToyModel().unemb
    assert m["canary"]["module"] == "model.layers.1.mlp.down_proj" and m["canary"]["gain"] == 16.0
    assert m["format"] == "mlora-catalog/2" and m["canary"]["n_pairs"] == 64
    pairs = np.load(tmp_path / "cat" / C.CANARY_PAIRS)
    assert len({int(t) for t in pairs.ravel()}) == 2 * len(pairs)                       # no token is used twice
    for e in m["entries"][:4]:
        t = C.read_safetensors(tmp_path / "cat" / e["name"] / C.WEIGHTS)
        assert all(np.abs(v).min() >= 0 and np.abs(v).mean() > 0 for k, v in t.items() if "lora_B" in k)
        col = t[f"base_model.model.{m['canary']['module']}.lora_B.weight"][:, 0]
        assert np.sqrt((col ** 2).mean()) == pytest.approx(16.0, rel=0.01) and e["canary_tokens"] == pairs[e["index"]].tolist()
        z = w @ (col / 16.0)
        up, down = e["canary_tokens"]
        assert z.argmax() == up and z.argmin() == down
        assert z[up] - np.delete(z, up).max() >= m["canary"]["min_lead"] <= np.delete(z, down).min() - z[down]
    # a smaller catalog is a prefix of a larger one: the same pair for the same adapter
    assert C.canary_pairs(w, None, np.arange(len(w)), 5, 8, m["canary"]["min_lead"]).tolist() == pairs[:8].tolist()
    with pytest.raises(ValueError):
        C.generate(tmp_path / "x", "toy/model", TOY_CONFIG, 4, seed=5)                  # no unembedding: no canary
    with pytest.raises(ValueError):
        make(tmp_path, canary_min_lead=1e6)                                             # no pair leads by that much
    assert C.canary_module(C.shapes_from_config(TOY_CONFIG, C.ATTENTION)) == "model.layers.1.self_attn.o_proj"
    with pytest.raises(ValueError):
        C.canary_module(C.shapes_from_config(TOY_CONFIG, ["q_proj", "v_proj"]))


# Same seed, same bytes and same hash; another seed, another hash; the rank mix follows the census.
def test_deterministic_and_hash(tmp_path):
    a = C.generate(tmp_path / "a", "toy/model", TOY_CONFIG, 50, seed=5, **toy_canary())
    b = C.generate(tmp_path / "b", "toy/model", TOY_CONFIG, 50, seed=5, jobs=2, **toy_canary())
    c = C.generate(tmp_path / "c", "toy/model", TOY_CONFIG, 50, seed=6, **toy_canary())
    assert a["catalog_hash"] == b["catalog_hash"] != c["catalog_hash"]
    assert [e["sha256"] for e in a["entries"]] == [e["sha256"] for e in b["entries"]]
    counts = {r: sum(1 for e in a["entries"] if e["rank"] == r) for r in C.CENSUS_MIX}
    assert counts == {8: 6, 16: 21, 32: 11, 64: 10, 128: 2}
    rep = C.verify(tmp_path / "a")
    assert rep["n"] == 50 and rep["distinct_files"] and rep["catalog_bytes"] == sum(e["bytes"] for e in a["entries"])
    assert rep["bytes_per_adapter"]["max"] > rep["bytes_per_adapter"]["mean"] > rep["bytes_per_adapter"]["min"]


# A hard link, a symlink or a copied file in place of an adapter is refused.
@pytest.mark.parametrize("cheat", ["hardlink", "symlink", "copy"])
def test_distinct_files_enforced(tmp_path, cheat):
    m = make(tmp_path, n=4, profile="small")
    d = tmp_path / "cat"
    src, dst = d / m["adapters"][0] / C.WEIGHTS, d / m["adapters"][1] / C.WEIGHTS
    dst.unlink()
    {"hardlink": os.link, "symlink": os.symlink, "copy": lambda s, t: t.write_bytes(s.read_bytes())}[cheat](src, dst)
    with pytest.raises(ValueError):
        C.verify(d)


# A rewrite keeps the name and the path, changes the weights, the revision and the catalog hash.
def test_rewrite_new_revision(tmp_path):
    m = make(tmp_path)
    name = m["adapters"][3]
    before = (tmp_path / "cat" / name / C.WEIGHTS).read_bytes()
    w = ToyModel().unemb
    e = C.rewrite(tmp_path / "cat", name, w)
    m2 = C.load_manifest(tmp_path / "cat")
    assert e["revision"] == 1 and (tmp_path / "cat" / name / C.WEIGHTS).read_bytes() != before
    used = {t for x in m["entries"] for t in x["canary_tokens"]}
    assert not set(e["canary_tokens"]) & used and m2["entries"][3]["canary_tokens"] == e["canary_tokens"]
    with pytest.raises(ValueError):
        C.rewrite(tmp_path / "cat", name, w + 1.0)                    # another model's unembedding
    assert len(before) == e["bytes"] and m2["catalog_hash"] != m["catalog_hash"]
    C.verify(tmp_path / "cat")


# The sampler takes a catalog of 8,192 (the limit was 2,048) and Zipf 1.0 over it has the right head mass.
def test_sampler_takes_8192():
    names = [f"lora{i:04d}" for i in range(8192)]
    s = AdapterSampler(names, SamplerSpec.parse("zipf:1.0"), seed=1)
    got = s.assign(np.linspace(0, 600, 60_000))
    top = s.catalog[s.initial_mapping()[0]]
    h = (1 / np.arange(1, 8193)).sum()
    assert abs(got.count(top) / len(got) - 1 / h) < 0.01 and len(set(got)) > 4000
    with pytest.raises(ValueError):
        C.generate("/nonexistent", "m", TOY_CONFIG, C.MAX_ADAPTERS + 1)
