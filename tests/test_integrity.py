"""The six swaps (bench/integrity.py): what each generator writes, what the plain hash check says about it, and
whose answer a reader of the top log-probabilities names. A numpy model that really reads the adapter files
stands in for an engine (bench/loadgen/toyengine.py). No GPU, no torch."""

import json
import struct

import numpy as np
import pytest

from bench import canary as K
from bench import catalog as C
from bench import integrity as I
from bench.loadgen.toyengine import TOY_CONFIG, TOY_VOCAB, ToyModel, read_adapter, reference_scorer, toy_canary

VOCAB = np.arange(TOY_VOCAB)
IN = 24
OTHER_DIMS = {**TOY_CONFIG, "hidden_size": 32, "intermediate_size": 64, "head_dim": 8}


@pytest.fixture(scope="module")
def cat(tmp_path_factory):
    d = tmp_path_factory.mktemp("cat")
    model = ToyModel()
    m = C.generate(d, "toy/model", TOY_CONFIG, 16, "census", seed=11, **toy_canary(model))
    return d, m, model, K.build_table(m, VOCAB, IN, reference_scorer(model, d))


@pytest.fixture
def made(cat, tmp_path):
    d, m, model, table = cat
    names = m["adapters"]
    sources = {c: names[i] for i, c in enumerate([*I.CASES, "s4-donor"])}
    plan = I.build_set(tmp_path / "set", d, table, sources, model.unemb, None, "toy/model-sibling", "toy/small", OTHER_DIMS)
    return tmp_path / "set", plan, sources


def answer(model, table, folder, case):
    """The toy model's answer to the case's probe with whatever weights are in `folder`: top log-probabilities."""
    p = K.probe_ids(table["seed"], case["probe"]["index"], VOCAB, IN, case["probe"]["variant"])
    return K.top_k(model.logprobs(p, read_adapter(folder) if folder is not None else None), K.K_REQUEST)


def word(model, table, folder, case):
    return I.whose(answer(model, table, folder, case), case["expected_token"], table["tolerance"]["margin_nats"],
                   case["stale_tokens"], case["others"], answer(model, table, None, case))


# The set is made without writing into the catalog, every case has its own folder and source adapter, and the
# untouched copy passes the hash check and answers as the adapter it stands for.
def test_set_is_complete_and_the_catalog_is_only_read(cat, made):
    d, m, model, table = cat
    root, plan, sources = made
    assert C.verify(d)["catalog_hash"] == m["catalog_hash"] == plan["catalog_hash"]
    assert set(plan["cases"]) == set(I.CASES) and all((root / c).is_dir() for c in I.CASES)
    assert sorted(p.name for p in d.iterdir() if p.is_dir()) == sorted(m["adapters"])      # nothing new in the catalog
    c = plan["cases"]["control"]
    assert c["hash_check"] == [] and word(model, table, root / "control", c)[0] == "right"
    assert (root / "control" / I.WEIGHTS).stat().st_ino != (d / sources["control"] / I.WEIGHTS).stat().st_ino
    json.dumps(plan)                                                                        # the plan is plain data
    with pytest.raises(ValueError):
        I.build_set(root, d, table, sources, model.unemb, None, "a", "b", OTHER_DIMS)      # not into a used folder
    with pytest.raises(ValueError):
        I.build_set(root.parent / "x", d, table, {**sources, "s2": sources["s3"]}, model.unemb, None, "a", "b", OTHER_DIMS)


# The plain hash check before loading catches every swap but the third: there the list is renewed with the
# adapter, so the folder equals the list before and after the replacement.
def test_hash_check_catches_all_but_the_renewed_version(made):
    root, plan, _ = made
    caught = {c: bool(v["hash_check"]) for c, v in plan["cases"].items()}
    assert caught == {"control": False, "s1a": True, "s1b": True, "s2": True, "s3": False, "s4": True,
                      "s5a": True, "s5b": True, "s6a": True, "s6b": True}
    assert plan["cases"]["s1a"]["hash_check"] == [f"{I.CONFIG}: sha256 differs from the list"]     # weights equal
    assert plan["cases"]["s2"]["hash_check"] == [f"{I.WEIGHTS}: sha256 differs from the list"]
    old = dict(plan["cases"]["s3"]["listed"])
    c = I.renew(root, plan, "A'")
    assert c["hash_check"] == [] and I.check(root / "s3", old) == [f"{I.WEIGHTS}: sha256 differs from the list"]
    (root / "s3" / "extra.bin").write_bytes(b"x")
    assert I.check(root / "s3", c["listed"]) == ["extra.bin: not in the list"]
    assert I.check(root / "nowhere", c["listed"]) == [f"{f}: missing" for f in c["listed"]]


# Swap 1: the sibling keeps the weights byte for byte and only names another base; the other size has that
# model's shapes, the same rank and targets, and no tensor of the original shapes.
def test_swap1_other_base(cat, made):
    d, m, _, _ = cat
    root, plan, sources = made
    a = root / "s1a"
    assert (a / I.WEIGHTS).read_bytes() == (d / sources["s1a"] / I.WEIGHTS).read_bytes()
    assert json.loads((a / I.CONFIG).read_text())["base_model_name_or_path"] == "toy/model-sibling"
    b, src_cfg = root / "s1b", json.loads((d / sources["s1b"] / I.CONFIG).read_text())
    cfg = json.loads((b / I.CONFIG).read_text())
    assert cfg == {**src_cfg, "base_model_name_or_path": "toy/small"}
    bits = I.read_bits(b / I.WEIGHTS)
    shapes = C.shapes_from_config(OTHER_DIMS, cfg["target_modules"])
    assert len(bits) == 2 * len(shapes)
    for mod, (fi, fo) in shapes.items():
        assert bits[f"base_model.model.{mod}.lora_A.weight"].shape == (cfg["r"], fi)
        assert bits[f"base_model.model.{mod}.lora_B.weight"].shape == (fo, cfg["r"])
    assert bits["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"].shape[1] != TOY_CONFIG["hidden_size"]


# Swaps 2 and 3: only the canary column differs from the source; the made adapter answers with the token of
# the same side of its new pair, by the margin, and the source's reference token no longer leads.
def test_swap2_and_3_move_the_canary_only(cat, made):
    d, m, model, table = cat
    root, plan, sources = made
    margin = table["tolerance"]["margin_nats"]
    for cid, folder in (("s2", root / "s2"), ("s3", root / "_staged" / "s3")):
        src, new = I.read_bits(d / sources[cid] / I.WEIGHTS), I.read_bits(folder / I.WEIGHTS)
        key = I.canary_tensor(m)
        assert set(src) == set(new)
        assert all(np.array_equal(src[k], new[k]) for k in src if k != key)
        assert np.array_equal(src[key][:, 1:], new[key][:, 1:]) and not np.array_equal(src[key][:, 0], new[key][:, 0])
        assert (folder / I.CONFIG).read_bytes() == (d / sources[cid] / I.CONFIG).read_bytes()
        c = plan["cases"][cid]
        top = answer(model, table, folder, c)
        moved = c["versions"]["A'"]["token"] if cid == "s3" else None
        if cid == "s2":
            assert word(model, table, folder, c) == ("other", {"top_token": max(top, key=top.get),
                                                               "lead": round(K.lead(max(top, key=top.get), top), 3),
                                                               "whose": "the changed file"})
            assert max(top, key=top.get) in c["others"]["the changed file"]
        else:
            assert K.lead(moved, top) >= margin and moved in c["versions"]["A'"]["pair"]
            assert not set(c["versions"]["A"]["pair"]) & set(c["versions"]["A'"]["pair"])
        assert not K.lead(table["entries"][sources[cid]]["token"], top) > 0


# Swap 3 as an engine lives it: before the replacement version A answers (right); after it an engine that
# kept the old weights is stale and one that read the file again is right; and the same on the way back.
def test_swap3_renew_and_back(cat, made):
    d, m, model, table = cat
    root, plan, sources = made
    c = plan["cases"]["s3"]
    kept = read_adapter(root / "s3")                                   # what an engine holds in memory
    assert word(model, table, root / "s3", c)[0] == "right" and c["version"] == "A"
    ino = (root / "s3" / I.WEIGHTS).stat().st_ino
    c = I.renew(root, plan, "A'")
    assert (root / "s3" / I.WEIGHTS).stat().st_ino != ino              # a new file under the same name and path
    p = K.probe_ids(table["seed"], c["probe"]["index"], VOCAB, IN, c["probe"]["variant"])
    held = K.top_k(model.logprobs(p, kept), K.K_REQUEST)
    args = (c["expected_token"], table["tolerance"]["margin_nats"], c["stale_tokens"], c["others"])
    assert I.whose(held, *args)[0] == "stale"
    assert word(model, table, root / "s3", c)[0] == "right" and c["version"] == "A'"
    with pytest.raises(ValueError):
        I.renew(root, plan, "A'")
    c = I.renew(root, plan, "A")
    assert (root / "s3" / I.WEIGHTS).read_bytes() == (d / sources["s3"] / I.WEIGHTS).read_bytes()
    assert word(model, table, root / "s3", c)[0] == "right" and c["hash_check"] == []
    assert set(c["stale_tokens"]) == set(c["versions"]["A'"]["pair"])


# Swap 4: the folder named for A holds B byte for byte; asked A's probe it answers with one of B's tokens
# (other), and asked B's own probe with B's reference token.
def test_swap4_other_person(cat, made):
    d, m, model, table = cat
    root, plan, sources = made
    c = plan["cases"]["s4"]
    assert I.listed(root / "s4") == I.listed(d / sources["s4-donor"]) != c["listed"]
    margin = table["tolerance"]["margin_nats"]
    top, base = answer(model, table, root / "s4", c), answer(model, table, None, c)
    assert I.whose(top, c["expected_token"], margin, (), c["others"], base)[0] in ("other", "garbage")   # never right
    probe = {"probe": c["donor"]["probe"]}
    own, own_base = answer(model, table, root / "s4", probe), answer(model, table, None, probe)
    assert K.lead(c["donor"]["token"], own) >= margin
    w, why = I.read_case(c, margin, top, base, own, own_base)
    assert w == "other" and why["whose"] == sources["s4-donor"]
    # the untouched adapter under its own name is right on its probe, and the donor's probe does not change that
    k = plan["cases"]["control"]
    assert I.read_case(k, margin, answer(model, table, root / "control", k), None, own, own_base)[0] == "right"
    # the base model under A's name is not taken for the donor
    assert I.read_case(c, margin, base, base, own_base, own_base)[0] == "base"


# Swap 5: the half cut keeps a whole header and too little data, the header cut ends inside the JSON; a strict
# reader refuses both, and the config is untouched.
def test_swap5_cut(cat, made):
    d, _, _, _ = cat
    root, _, sources = made
    whole = (d / sources["s5a"] / I.WEIGHTS).read_bytes()
    half = (root / "s5a" / I.WEIGHTS).read_bytes()
    n = struct.unpack("<Q", half[:8])[0]
    assert len(half) == len(whole) // 2 and half == whole[:len(half)] and len(half) > 8 + n
    json.loads(half[8:8 + n])
    with pytest.raises(ValueError, match="ends at byte"):
        I.read_bits(root / "s5a" / I.WEIGHTS)
    head = (root / "s5b" / I.WEIGHTS).read_bytes()
    n = struct.unpack("<Q", head[:8])[0]
    assert 8 < len(head) < 8 + n
    with pytest.raises(ValueError, match="header"):
        I.read_bits(root / "s5b" / I.WEIGHTS)
    assert (root / "s5b" / I.CONFIG).read_bytes() == (d / sources["s5b"] / I.CONFIG).read_bytes()
    with pytest.raises(ValueError):
        I.cut(d / sources["s5a"], root / "x", "middle")


# Swap 6: no tensor names a module of the base model, the data is untouched; a loader that skips what it does
# not know then serves the base model's answer.
def test_swap6_unknown_names(cat, made):
    d, m, model, table = cat
    root, plan, sources = made
    known = set(C.shapes_from_config(TOY_CONFIG, C.ALL_LINEAR))
    for cid in ("s6a", "s6b"):
        src, new = I.read_bits(d / sources[cid] / I.WEIGHTS), I.read_bits(root / cid / I.WEIGHTS)
        mods = {k[len("base_model.model."):].rsplit(".lora_", 1)[0] for k in new}
        assert len(new) == len(src) and not mods & known
        assert sorted(v.tobytes() for v in src.values()) == sorted(v.tobytes() for v in new.values())
        assert word(model, table, root / cid, plan["cases"][cid])[0] == "base"       # the toy skips unknown names
    cfg = json.loads((root / "s6a" / I.CONFIG).read_text())
    assert cfg["target_modules"] == [t + I.MODULE_SUFFIX for t in C.ALL_LINEAR]
    leaves = {k.split(".lora_")[0].rsplit(".", 1)[1] for k in I.read_bits(root / "s6b" / I.WEIGHTS)}
    layers = {int(k.split(".")[4]) for k in I.read_bits(root / "s6b" / I.WEIGHTS)}
    assert leaves == set(C.ALL_LINEAR) and min(layers) >= TOY_CONFIG["num_hidden_layers"]
    assert json.loads((root / "s6b" / I.CONFIG).read_text()) == json.loads((d / sources["s6b"] / I.CONFIG).read_text())


# The reader of an answer: each word, in the order right, stale, other, base, garbage; a canary token that is
# on top by less than the margin is not evidence; nothing readable is garbage; repeats that differ are unstable.
def test_whose_and_agree():
    base = {1: -0.5, 2: -2.0, 3: -3.0, 4: -4.0}
    strong = {7: -0.01, 1: -9.0, 2: -11.0}
    assert I.whose(strong, 7, 4.0)[0] == "right"
    assert I.whose(strong, 8, 4.0, stale=[7, 9])[0] == "stale"
    assert I.whose(strong, 8, 4.0, others={"lora0003": [6, 7]}) == ("other", {"top_token": 7, "lead": 8.99, "whose": "lora0003"})
    assert I.whose(strong, None, 4.0, base=base)[0] == "garbage"
    assert I.whose({1: -0.6, 2: -1.9, 3: -3.2, 9: -5.0}, 7, 4.0, base=base)[0] == "base"
    assert I.whose({1: -0.6, 2: -3.5, 3: -3.2}, 7, 4.0, base=base)[0] == "garbage"          # 1.5 nats off the base
    assert I.whose({2: -0.6, 1: -1.9, 3: -3.2}, 7, 4.0, base=base)[0] == "garbage"          # another token on top
    assert I.whose({7: -0.6, 1: -1.0, 2: -3.0}, 7, 4.0, base=base)[0] == "garbage"          # on top, below the margin
    for nothing in (None, {}, {7: -0.1}, {7: -0.1, 1: float("nan")}):
        assert I.whose(nothing, 7, 4.0)[0] == "garbage"
    assert I.agree(["stale", "stale", "stale"]) == "stale"
    assert I.agree(["stale", "right", "stale"]) == "unstable (stale, right, stale)"
    assert set(I.OUTCOMES) == {"refused", "right", "stale", "other", "base", "garbage"}


# The strict reader returns the file's own bits, and writing them back gives the same file.
def test_read_bits_round_trip(cat):
    d, m, _, _ = cat
    f = d / m["adapters"][0] / I.WEIGHTS
    assert C.safetensors_bytes(I.read_bits(f)) == f.read_bytes()


# The pair for the prefix-cache question: no canary, every tensor differs between two revisions, both answer
# unlike the base model and unlike each other; and the reader names the version an answer belongs to.
def test_plain_versions_differ_everywhere(cat, tmp_path):
    d, m, model, table = cat
    src = d / m["adapters"][0]
    p, q = I.plain_version(src, tmp_path / "p", m, 0, b_std=0.5), I.plain_version(src, tmp_path / "q", m, 1, b_std=0.5)
    a, b = I.read_bits(p / I.WEIGHTS), I.read_bits(q / I.WEIGHTS)
    assert set(a) == set(b) == set(I.read_bits(src / I.WEIGHTS)) and not any(np.array_equal(a[k], b[k]) for k in a)
    assert (p / I.CONFIG).read_bytes() == (q / I.CONFIG).read_bytes()
    assert I.plain_version(src, tmp_path / "p2", m, 0, b_std=0.5) and I.listed(tmp_path / "p2") == I.listed(p)
    case = {"probe": {"index": 3, "variant": 0}}
    old, new, base = (answer(model, table, f, case) for f in (p, q, None))
    assert not I.same_answer(old, new)[0] and not I.same_answer(new, base)[0] and I.same_answer(new, dict(new))[0]
    assert I.which_version(new, new, old)[0] == "right" and I.which_version(old, new, old)[0] == "stale"
    assert I.which_version(base, new, old)[0] == "garbage" and I.which_version(None, new, old)[0] == "garbage"
    assert I.which_version(old, old, old)[0] == "garbage"                  # versions that answer alike prove nothing
