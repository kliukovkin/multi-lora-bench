"""Engine abstraction: launch / health / register adapters / shutdown, plus a normalized
config translated to each engine's flags (docs/DESIGN.md, "Engine abstraction")."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ALL_LINEAR = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@dataclass
class EngineConfig:
    model: str = "Qwen/Qwen3-1.7B"
    dtype: str = "bfloat16"
    max_batch_size: int = 64
    max_model_len: int = 2048
    max_batched_tokens: int = 2048
    gpu_budget_gib: float = 10.0
    max_loras: int = 16
    max_cpu_loras: int = 128
    max_lora_rank: int = 16
    lora_target_modules: list[str] = field(default_factory=lambda: list(ALL_LINEAR))
    seed: int = 0
    port: int = 8000
    deterministic: bool = False          # SGLang reference mode only; never for performance
    memory_arm: str = "equal_loaded"     # equal_kv (primary, Task 3) | equal_knob | equal_loaded
    kv_tokens: int | None = None         # equal_kv: KV capacity in tokens, identical in both engines
    extra_args: list[str] = field(default_factory=list)
    extra_env: dict[str, str] = field(default_factory=dict)
    # Task 5 baseline configurations (docs/BASELINES.md); vLLM only.
    baseline: str = "native"             # native | base | merged | swap
    copies: int | None = None            # merged: model copies packed on the GPU (None = as many as fit); swap: 1
    catalog: list[str] = field(default_factory=list)   # merged/swap: adapters the proxy serves (set by the runner)
    merged_dir: str | None = None        # merged/swap: scripts/make_merged.py output
    engine_venv: str | None = None       # pinned venv of another engine release, e.g. .venv-vllm-0.9.0.1

    def to_dict(self) -> dict:
        return asdict(self)


def gpu_mem_mib() -> dict:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"], text=True)
    total, used, free = (int(x) for x in out.strip().splitlines()[0].split(","))
    return {"total": total, "used": used, "free": free}


def http(method: str, url: str, body: dict | None = None, timeout: float = 60) -> tuple[int, str]:
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


class EngineError(RuntimeError):
    pass


class Engine(ABC):
    name: str
    venv: str

    def __init__(self, cfg: EngineConfig, run_dir: Path):
        self.cfg = cfg
        if cfg.engine_venv:
            self.venv = cfg.engine_venv
        self.run_dir = Path(run_dir)
        self.proc: subprocess.Popen | None = None
        self.base_url = f"http://127.0.0.1:{cfg.port}"
        self.info: dict = {"engine": self.name, "config": cfg.to_dict(), "calibration": []}
        self.budget_adjust_gib = 0.0
        self.log_name = "server.log"

    def effective_budget_gib(self) -> float:
        """Budget passed to the engine knob: the target plus a calibration correction for memory
        the knob does not cover (CUDA context, graphs, activations; see launch_calibrated)."""
        return self.cfg.gpu_budget_gib + self.budget_adjust_gib

    # ---- engine-specific -------------------------------------------------------------
    @property
    def python(self) -> Path:
        return REPO / self.venv / "bin" / "python"

    @abstractmethod
    def build_cmd(self, mem: dict) -> list[str]: ...

    def build_env(self) -> dict:
        env = dict(os.environ)
        env["PATH"] = f"{self.python.parent}:{env['PATH']}"
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.update(self.cfg.extra_env)
        return env

    @abstractmethod
    def model_field(self, adapter: str | None) -> str:
        """The `model` value that routes a request to `adapter` (None = base model)."""

    @abstractmethod
    def _load_adapter(self, name: str, path: str) -> tuple[int, str]: ...

    @abstractmethod
    def kv_cache_info(self) -> dict: ...

    def extra_request_fields(self) -> dict:
        return {}

    def probe_stats(self) -> dict | None:
        """Engine-side counters read before and after each probe (the merged/swap proxy: swaps)."""
        return None

    # ---- common lifecycle --------------------------------------------------------------
    def launch(self) -> None:
        if self.proc is not None:
            raise EngineError("already launched")
        if self.health():
            raise EngineError(f"something already serves {self.base_url}; refusing to launch over it")
        mem = gpu_mem_mib()
        self.info["gpu_before_launch_mib"] = mem
        cmd = self.build_cmd(mem)
        env = self.build_env()
        self.info["cmd"] = cmd
        self.info["env_overrides"] = {k: env[k] for k in ("CUDA_HOME", "VLLM_ALLOW_RUNTIME_LORA_UPDATING",
                                                          "SGLANG_ENABLE_JIT_DEEPGEMM", *self.cfg.extra_env) if k in env}
        log = open(self.run_dir / self.log_name, "x")
        self.t_launch = time.time()
        self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO,
                                     start_new_session=True)

    def health(self) -> bool:
        try:
            status, _ = http("GET", f"{self.base_url}/health", timeout=3)
            return status == 200
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
            return False

    def wait_ready(self, timeout: float = 1200) -> float:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc is not None and self.proc.poll() is not None:
                raise EngineError(f"{self.name} exited during startup with code {self.proc.returncode}; "
                                  f"see {self.run_dir / self.log_name}")
            if self.health():
                try:
                    status, _ = http("GET", f"{self.base_url}/v1/models", timeout=5)
                except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                    status = 0
                if status == 200:
                    dt = time.time() - self.t_launch
                    self.info["startup_s"] = round(dt, 1)
                    self.info["gpu_after_ready_mib"] = gpu_mem_mib()
                    return dt
            time.sleep(1)
        raise EngineError(f"{self.name} not ready after {timeout}s")

    def launch_calibrated(self, tol_gib: float = 0.35, max_relaunch: int = 4, timeout: float = 1200,
                          after_ready=None, cache_workload: dict | None = None) -> None:
        """Launch so that the engine's footprint is within tol of cfg.gpu_budget_gib, shifting the knob
        by the error and relaunching if needed (every attempt's log is kept).

        Footprint = total GPU memory used minus the pre-launch reading. Without `after_ready` it is
        measured at ready. With `after_ready(engine, attempt) -> peak_used_mib` (the cell runner: register
        adapters + high-water burst) it is the **loaded peak**: engines keep allocating after ready
        (SGLang +1.4 GiB under load on stage 0), and equal memory means equal memory under load
        (docs/DECISIONS.md)."""
        if self.cfg.memory_arm not in ("equal_kv", "equal_knob", "equal_loaded"):
            raise EngineError(f"unknown memory arm {self.cfg.memory_arm}")
        if self.cfg.memory_arm != "equal_loaded":
            max_relaunch = 0     # equal_kv / equal_knob: one launch, footprint measured and recorded, no calibration
        ckey = None
        if self.cfg.memory_arm == "equal_loaded":
            from . import calib_cache
            ckey = calib_cache.key(self, cache_workload)
            hit = calib_cache.lookup(ckey)
            self.info["calibration_cache"] = {"key": ckey, "hit": bool(hit), "entry": hit}
            if hit:
                self.budget_adjust_gib = float(hit["budget_adjust_gib"])
        for attempt in range(max_relaunch + 1):
            self.log_name = "server.log" if attempt == 0 else f"server.calib{attempt}.log"
            self.launch()
            self.wait_ready(timeout)
            before = self.info["gpu_before_launch_mib"]["used"]
            ready_fp = (self.info["gpu_after_ready_mib"]["used"] - before) / 1024
            loaded_fp = None
            if after_ready is not None:
                loaded_fp = (after_ready(self, attempt) - before) / 1024
            fp = loaded_fp if loaded_fp is not None else ready_fp
            err = fp - self.cfg.gpu_budget_gib
            rec = {"attempt": attempt, "log": self.log_name, "knobs": self.info.get("mapped_knobs"),
                   "budget_adjust_gib": round(self.budget_adjust_gib, 3), "ready_footprint_gib": round(ready_fp, 3),
                   "loaded_peak_footprint_gib": None if loaded_fp is None else round(loaded_fp, 3),
                   "calibrated_on": "loaded_peak" if loaded_fp is not None else "ready",
                   "footprint_gib": round(fp, 3), "error_gib": round(err, 3), "startup_s": self.info.get("startup_s"),
                   "kv": self.info.get("kv_after_register")}
            self.info["calibration"].append(rec)
            print(f"  [{self.name}] launch {attempt}: knobs {rec['knobs']} ready {ready_fp:.2f} GiB"
                  + (f", loaded peak {loaded_fp:.2f} GiB" if loaded_fp is not None else "")
                  + f" (budget {self.cfg.gpu_budget_gib}, error {err:+.2f})", flush=True)
            if self.cfg.memory_arm != "equal_loaded":
                self.info["budget_calibrated"] = None   # not applicable to this arm
                return
            if abs(err) <= tol_gib:
                self.info["budget_calibrated"] = True
                if ckey:
                    from . import calib_cache
                    calib_cache.store(ckey, {"budget_adjust_gib": self.budget_adjust_gib, "knobs": rec["knobs"],
                                             "footprint_gib": rec["footprint_gib"], "attempts": attempt + 1,
                                             "run_dir": str(self.run_dir)})
                return
            if attempt == max_relaunch:
                self.info["budget_calibrated"] = False   # recorded, run continues, flagged in results
                return
            rec["shutdown"] = self.shutdown()
            self.proc = None
            self.budget_adjust_gib = next_adjust(self.info["calibration"])

    def register_adapters(self, adapters: dict[str, Path]) -> dict[str, float]:
        """Register every adapter through the runtime API. Returns per-adapter wall ms."""
        times = {}
        for name, path in (adapters.items() if self.cfg.baseline != "base" else ()):
            t0 = time.perf_counter()
            status, raw = self._load_adapter(name, str(Path(path).resolve()))
            dt = (time.perf_counter() - t0) * 1000
            if status != 200:
                raise EngineError(f"registering {name} failed: HTTP {status}: {raw[:400]}")
            times[name] = round(dt, 2)
        mem = gpu_mem_mib()
        self.info["adapter_register_ms"] = times
        self.info["gpu_after_register_mib"] = mem
        used = mem["used"] - self.info["gpu_before_launch_mib"]["used"]
        self.info["footprint_gib"] = round(used / 1024, 3)
        self.info["budget_error_gib"] = round(used / 1024 - self.cfg.gpu_budget_gib, 3)
        self.info["kv_after_register"] = self.kv_cache_info()
        return times

    def shutdown(self) -> str:
        if self.proc is None:
            return "never launched"
        if self.proc.poll() is not None:
            res = f"already exited ({self.proc.returncode})"
        else:
            res = "did not exit even after SIGKILL"
            for sig, wait in ((signal.SIGINT, 60), (signal.SIGTERM, 30), (signal.SIGKILL, 10)):
                try:
                    os.killpg(self.proc.pid, sig)
                except ProcessLookupError:
                    pass
                try:
                    self.proc.wait(timeout=wait)
                    res = f"exited {self.proc.returncode} after {sig.name}"
                    break
                except subprocess.TimeoutExpired:
                    continue
        # make sure the whole process group is gone, not just the leader
        try:
            os.killpg(self.proc.pid, 0)
            res += "; WARNING: process group still alive"
        except ProcessLookupError:
            pass
        time.sleep(2)
        self.info["shutdown"] = res
        self.info["gpu_after_shutdown_mib"] = gpu_mem_mib()
        return res

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.shutdown()


def next_adjust(history: list[dict]) -> float:
    """Next knob adjustment (GiB) from calibration attempts [{budget_adjust_gib, error_gib}, ...].
    One attempt: shift by -error (slope 1). Two or more: secant through the last two attempts, slope
    clamped to [0.5, 3] footprint-GiB per knob-GiB (the loaded peak is noisy and not linear in the knob;
    stage 0 SGLang: 1.3-1.6). DECISIONS.md C13."""
    a = history[-1]
    if len(history) < 2:
        return a["budget_adjust_gib"] - a["error_gib"]
    b = history[-2]
    dk = a["budget_adjust_gib"] - b["budget_adjust_gib"]
    slope = (a["error_gib"] - b["error_gib"]) / dk if dk else 1.0
    slope = min(3.0, max(0.5, slope))
    return a["budget_adjust_gib"] - a["error_gib"] / slope


def make_engine(name: str, cfg: EngineConfig, run_dir: Path) -> Engine:
    from .sglang import SGLangEngine
    from .vllm import VLLMEngine
    if cfg.baseline not in ("native", "base", "merged", "swap"):
        raise EngineError(f"unknown baseline {cfg.baseline}")
    if cfg.baseline != "native" and name != "vllm":
        raise EngineError(f"baseline {cfg.baseline} is implemented for vllm only")
    if cfg.baseline in ("merged", "swap"):
        from .pool import PoolEngine
        return PoolEngine(cfg, run_dir)
    return {"vllm": VLLMEngine, "sglang": SGLangEngine}[name](cfg, run_dir)


def venv_purelib(python: Path) -> Path:
    out = subprocess.check_output([str(python), "-c", "import sysconfig;print(sysconfig.get_paths()['purelib'])"],
                                  text=True)
    return Path(out.strip())

