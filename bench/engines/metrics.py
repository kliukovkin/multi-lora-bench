"""Engine-side metrics scraped from /metrics during a probe (Prometheus text format)."""

from __future__ import annotations

import re
import threading
import time
import urllib.request
from collections import OrderedDict

KEEP = re.compile(r"(running|waiting|queue|kv|cache_usage|token_usage|preempt|retract|lora|evict|swap|num_used_tokens)",
                  re.I)
LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN|\+Inf|-Inf)\s*$")

# canonical name -> list of candidate metric names (first present wins)
CANON = {
    "waiting": ["vllm:num_requests_waiting", "sglang:num_queue_reqs"],
    "running": ["vllm:num_requests_running", "sglang:num_running_reqs"],
    "kv_usage": ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc", "sglang:token_usage"],
    "preemptions_total": ["vllm:num_preemptions_total", "vllm:num_preemptions", "sglang:num_retracted_reqs_total",
                          "sglang:num_retracted_reqs"],
}


def parse(text: str) -> dict:
    out = {}
    for ln in text.splitlines():
        if not ln or ln[0] == "#":
            continue
        m = LINE.match(ln)
        if not m or not KEEP.search(m.group(1)):
            continue
        name, labels, val = m.group(1), m.group(2) or "", m.group(3)
        try:
            out[name + labels] = float(val)
        except ValueError:
            pass
    return out


def canon(sample: dict) -> dict:
    res = {}
    for k, cands in CANON.items():
        for c in cands:
            vals = [v for key, v in sample.items() if key == c or key.startswith(c + "{")]
            if vals:
                res[k] = sum(vals)
                break
    # vLLM: running LoRA adapters are a label on vllm:lora_requests_info
    for key in sample:
        if key.startswith("vllm:lora_requests_info{"):
            m = re.search(r'running_lora_adapters="([^"]*)"', key)
            if m:
                res["running_lora_adapters"] = sorted(a for a in m.group(1).split(",") if a)
    return res


class Scraper(threading.Thread):
    def __init__(self, base_url: str, period_s: float = 1.0):
        super().__init__(daemon=True)
        self.url, self.period_s = f"{base_url}/metrics", period_s
        self.samples: list[dict] = []
        self.errors = 0
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            t = time.time()
            try:
                with urllib.request.urlopen(self.url, timeout=2) as r:
                    raw = parse(r.read().decode())
                self.samples.append({"t": t, "canon": canon(raw), "raw": raw})
            except Exception:
                self.errors += 1
            self._halt.wait(self.period_s)

    def stop(self):
        self._halt.set()
        self.join(timeout=5)

    def summary(self, t0_wall: float) -> dict:
        c = [s["canon"] for s in self.samples]
        def series(k):
            return [(round(s["t"] - t0_wall, 2), s["canon"][k]) for s in self.samples if k in s["canon"]]
        out = {"n_samples": len(self.samples), "scrape_errors": self.errors,
               "metric_names": sorted({k.split("{")[0] for s in self.samples for k in s["raw"]})}
        for k in ("waiting", "running", "kv_usage"):
            v = [x[k] for x in c if k in x]
            out[k] = {"max": max(v), "mean": sum(v) / len(v)} if v else None
        pre = [x["preemptions_total"] for x in c if "preemptions_total" in x]
        out["preemptions_during_probe"] = (pre[-1] - pre[0]) if len(pre) >= 2 else None
        seen, loads, prev = set(), 0, None
        for x in c:
            cur = set(x.get("running_lora_adapters", []))
            if prev is not None:
                loads += len(cur - prev)
            prev = cur
            seen |= cur
        out["lora_running_set_entries"] = loads if any("running_lora_adapters" in x for x in c) else None
        out["series"] = {k: series(k) for k in ("waiting", "running", "kv_usage")}
        return out


def simulate_lru_misses(adapters_in_order: list, slots: int) -> int:
    """Adapter-slot misses of an LRU cache with `slots` entries over the arrival-ordered adapter sequence
    (base requests skipped). A model of slot churn, not an engine measurement."""
    cache: OrderedDict = OrderedDict()
    misses = 0
    for a in adapters_in_order:
        if a is None:
            continue
        if a in cache:
            cache.move_to_end(a)
        else:
            misses += 1
            cache[a] = True
            if len(cache) > slots:
                cache.popitem(last=False)
    return misses
