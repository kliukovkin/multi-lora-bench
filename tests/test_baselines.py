"""Baseline configurations in the engine layer (Task 5): command lines only, no engine is launched."""

import json
from pathlib import Path

import pytest

from bench.engines.base import EngineConfig, EngineError, make_engine
from bench.engines.pool import copies_that_fit
from bench.engines.vllm import VLLMEngine

REPO = Path(__file__).resolve().parents[1]
MEM = {"total": 16303, "used": 1400, "free": 14903}


# These two build real vLLM command lines and ask the engine's own venv for its version.
needs_vllm_venv = pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / ".venv-vllm" / "bin" / "python").exists(),
                                     reason="needs the vLLM venv (.venv-vllm) of the benchmark machine")


def _flags(cmd):
    return [x for x in cmd if x.startswith("--")]


@needs_vllm_venv
def test_native_has_lora_and_base_has_none(tmp_path):
    n = make_engine("vllm", EngineConfig(memory_arm="equal_knob", gpu_budget_gib=12), tmp_path).build_cmd(MEM)
    b = make_engine("vllm", EngineConfig(memory_arm="equal_knob", gpu_budget_gib=12, baseline="base"), tmp_path)
    bc = b.build_cmd(MEM)
    assert "--enable-lora" in n and "--max-loras" in n
    assert not any("lora" in f for f in _flags(bc))
    assert b.model_field("a0003") == "Qwen/Qwen3-1.7B" == b.response_model("a0003")

    def boom(*a):
        raise AssertionError("base baseline must not register adapters")
    b._load_adapter = boom
    b.kv_cache_info = lambda: {}
    b.info["gpu_before_launch_mib"] = MEM
    import bench.engines.base as B
    orig, B.gpu_mem_mib = B.gpu_mem_mib, lambda: MEM
    try:
        assert b.register_adapters({"a0": Path("/nonexistent")}) == {}
    finally:
        B.gpu_mem_mib = orig


@pytest.mark.skipif(not (REPO / ".venv-vllm-0.9.0.1/bin/python").exists(), reason="pinned 0.9.0.1 venv not installed")
def test_old_release_flag_mapping(tmp_path):
    e = VLLMEngine(EngineConfig(memory_arm="equal_kv", kv_tokens=30720, engine_venv=".venv-vllm-0.9.0.1"), tmp_path)
    cmd = e.build_cmd(MEM)
    assert cmd[0].endswith(".venv-vllm-0.9.0.1/bin/python")
    assert "--cuda-graph-sizes" in cmd and "--max-cudagraph-capture-size" not in cmd
    assert cmd[cmd.index("--num-gpu-blocks-override") + 1] == str(30720 // 16)
    assert "--kv-cache-memory-bytes" not in cmd


def test_copies_that_fit():
    kvb = 114688       # Qwen3-1.7B bf16 bytes per token
    assert copies_that_fit(12, 3.8, 4 * 2048, kvb, 20) == 2
    assert copies_that_fit(12, 3.8, 4 * 2048, kvb, 1) == 1
    assert copies_that_fit(40, 15.0, 4 * 4096, 131072, 128) == 2     # 8B on an L40S budget


def _fake_merged(tmp_path, names):
    d = tmp_path / "merged"
    for n in ["__base__", *names]:
        (d / n).mkdir(parents=True)
        (d / n / "merged.safetensors").write_bytes(b"x" * 1024)
    return d


@needs_vllm_venv
def test_pool_commands(tmp_path):
    names = [f"a{i}" for i in range(5)]
    md = _fake_merged(tmp_path, names)
    run = tmp_path / "run"
    run.mkdir()
    cfg = EngineConfig(memory_arm="equal_knob", gpu_budget_gib=12, baseline="merged", copies=2, catalog=names,
                       merged_dir=str(md))
    e = make_engine("vllm", cfg, run)
    cmd = e.build_cmd(MEM)
    assert cmd[-3:-1] == ["-m", "bench.engines.swap_proxy"]
    pc = json.loads(Path(cmd[-1]).read_text())
    assert len(pc["backend_cmds"]) == 2 and pc["adapters"] == names
    for bc in pc["backend_cmds"]:
        assert not any("lora" in f for f in _flags(bc))
        assert bc[bc.index("--model") + 1] == str(md / "__base__")
        assert float(bc[bc.index("--gpu-memory-utilization") + 1]) == pytest.approx(6 * 1024 / 16303, abs=1e-4)
    assert pc["backend_env"]["VLLM_SERVER_DEV_MODE"] == "1"
    assert e.info["mapped_knobs"]["copies"] == 2
    s = make_engine("vllm", EngineConfig(memory_arm="equal_knob", gpu_budget_gib=12, baseline="swap", catalog=names,
                                         merged_dir=str(md)), run)
    assert len(json.loads(Path(s.build_cmd(MEM)[-1]).read_text())["backends"]) == 1


def test_pool_refuses_missing_checkpoints_and_other_arms(tmp_path):
    md = _fake_merged(tmp_path, ["a0"])
    with pytest.raises(EngineError, match="missing"):
        make_engine("vllm", EngineConfig(memory_arm="equal_knob", baseline="swap", catalog=["a0", "a1"],
                                         merged_dir=str(md)), tmp_path)
    with pytest.raises(EngineError, match="equal_knob"):
        make_engine("vllm", EngineConfig(memory_arm="equal_kv", baseline="swap", catalog=["a0"], merged_dir=str(md)),
                    tmp_path)
    with pytest.raises(EngineError, match="vllm only"):
        make_engine("sglang", EngineConfig(baseline="base"), tmp_path)
