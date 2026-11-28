"""Night run 2026-11-27: --nvml-energy adds an `energy` key to the probe summary and changes nothing else
(open-loop probe against the CPU null server; needs NVML, skipped without a GPU)."""
import types

import pytest

pynvml = pytest.importorskip("pynvml")


def _fake_engine(port):
    e = types.SimpleNamespace()
    e.base_url = f"http://127.0.0.1:{port}"
    e.model_field = lambda a: a
    e.extra_request_fields = lambda: {}
    e.proc = None
    e.response_model = None
    e.info = {"guard_ref_used_mib": None, "guard_calibration": {"swing_mib": 0, "foreign_mem_mib": None}}
    e.probe_stats = lambda: None
    e.kv_cache_info = lambda: None
    e.cfg = types.SimpleNamespace(max_loras=4)
    return e


@pytest.mark.parametrize("on", [False, True])
def test_energy_flag(tmp_path, monkeypatch, on):
    try:
        pynvml.nvmlInit()
    except Exception:
        pytest.skip("no NVML")
    from bench import matrix as M
    from bench.loadgen import nullserver
    from bench.loadgen.runner import SLO, LoadSpec
    monkeypatch.setattr(M, "ENERGY", on)
    monkeypatch.setattr(M.G, "evaluate", lambda *a, **k: {"tripped": False, "reasons": [], "mem_tripped": False,
                        "util_tripped": False, "mem_growth_over_ref_mib": 0, "mem_change_min_mib": 0, "mem_limit_mib": 0,
                        "used_mib_max": 0, "idle_util_max_pct": 0})
    port = 18731
    procs = nullserver.start(port, 1, ttft=0.02, itl=0.002)
    try:
        (tmp_path / "p").mkdir()
        spec = LoadSpec(rate=5.0, duration_s=2.0, input_len=8, output_len=4, sampler="uniform", seed=1)
        s = M.run_probe(_fake_engine(port), ["a", "b"], spec, SLO(), tmp_path / "p", __import__("numpy").arange(1000, 2000))
    finally:
        for p in procs:
            p.terminate()
    assert ("energy" in s) is on
    if on:
        e = s["energy"]
        assert e["window_s"] > 1.5 and e["counter_j"] > 0 and e["power_integral_j"] > 0
        assert e["output_tokens"] == 4 * e["requests"] and e["counter_j_per_token"] > 0 and e["counter_reads"] == 2
        assert e["idle_window"]["power_mean_w"] > 0
