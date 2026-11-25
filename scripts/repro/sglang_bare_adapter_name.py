#!/usr/bin/env python3
"""Minimal repro: SGLang serves `"model": "<adapter>"` with the BASE model, without an error.

Greedy 32-token completions for: base, "<base>:<adapter>" (correct routing) and bare "<adapter>"
(vLLM-style). Expected on SGLang 0.5.23: bare == base != routed, all HTTP 200.

    .venv-bench/bin/python scripts/repro/sglang_bare_adapter_name.py
"""

import json
import urllib.request

from _common import MODEL, engine, write_json


def complete(base_url, model):
    body = {"model": model, "prompt": "The three most important ideas in distributed systems are",
            "max_tokens": 32, "temperature": 0}
    r = urllib.request.Request(f"{base_url}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(r) as f:
        return f.status, json.loads(f.read())["choices"][0]["text"]


with engine("sglang", "bare-adapter-name", n_adapters=1) as (e, run_dir, names):
    out = {k: complete(e.base_url, m) for k, m in
           {"base": MODEL, "routed": f"{MODEL}:{names[0]}", "bare": names[0]}.items()}
    verdict = {"bare_equals_base": out["bare"][1] == out["base"][1], "routed_differs": out["routed"][1] != out["base"][1],
               "statuses": {k: v[0] for k, v in out.items()}}
    print(json.dumps({**{k: v[1] for k, v in out.items()}, **verdict}, indent=1))
    write_json(run_dir / "repro.json", {"outputs": out, **verdict})
