"""Engine-side probes for the correctness check: teacher-forced prompt logprobs and greedy
decode with per-token logprobs, for vLLM (OpenAI endpoint) and SGLang (native /generate).

Every function returns plain lists so results can be written to JSON unchanged.
"""

from __future__ import annotations

import asyncio

import aiohttp


async def _post(session, url, body):
    async with session.post(url, json=body) as r:
        txt = await r.text()
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status} from {url}: {txt[:400]}")
        import json
        return json.loads(txt)


async def score(session, engine, ids: list[int], adapter: str | None) -> list[float | None]:
    """log p(ids[i] | ids[:i]) for every position (position 0 is None)."""
    if engine.name == "vllm":
        out = await _post(session, f"{engine.base_url}/v1/completions", {
            "model": engine.model_field(adapter), "prompt": ids, "max_tokens": 1, "temperature": 0.0,
            "prompt_logprobs": 0})
        pl = out["choices"][0]["prompt_logprobs"]
        res = []
        for i, entry in enumerate(pl):
            if entry is None:
                res.append(None)
                continue
            d = entry.get(str(ids[i]))
            if d is None:
                raise RuntimeError(f"vLLM prompt_logprobs missing token {ids[i]} at {i}: {list(entry)[:5]}")
            res.append(float(d["logprob"]))
        return res
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            "return_logprob": True, "logprob_start_len": 0}
    if adapter:
        body["lora_path"] = adapter
    out = await _post(session, f"{engine.base_url}/generate", body)
    itl = out["meta_info"]["input_token_logprobs"]
    res = []
    for i, e in enumerate(itl):
        lp, tid = e[0], e[1]
        if lp is not None and tid != ids[i]:
            raise RuntimeError(f"SGLang input_token_logprobs token mismatch at {i}: {tid} != {ids[i]}")
        res.append(None if lp is None else float(lp))
    if len(res) != len(ids):
        raise RuntimeError(f"SGLang returned {len(res)} input logprobs for {len(ids)} tokens")
    return res


async def generate(session, engine, ids: list[int], adapter: str | None, n: int) -> tuple[list[int], list[float]]:
    """Greedy decode of exactly n tokens; returns (token ids, chosen-token logprobs)."""
    if engine.name == "vllm":
        out = await _post(session, f"{engine.base_url}/v1/completions", {
            "model": engine.model_field(adapter), "prompt": ids, "max_tokens": n, "min_tokens": n, "ignore_eos": True,
            "temperature": 0.0, "logprobs": 0, "return_tokens_as_token_ids": True})
        lp = out["choices"][0]["logprobs"]
        toks = [int(t.split(":", 1)[1]) for t in lp["tokens"]]
        return toks, [float(x) for x in lp["token_logprobs"]]
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": n, "min_new_tokens": n, "ignore_eos": True,
                                                  "temperature": 0.0},
            "return_logprob": True, "logprob_start_len": len(ids)}
    if adapter:
        body["lora_path"] = adapter
    out = await _post(session, f"{engine.base_url}/generate", body)
    otl = out["meta_info"]["output_token_logprobs"]
    return [int(e[1]) for e in otl], [float(e[0]) for e in otl]


async def run_jobs(engine, jobs: list[dict], concurrent: bool) -> list[dict]:
    """jobs: {"kind": "score"|"generate", "ids", "adapter", "n"?}. Concurrent = all in flight at once
    (mixed batch); otherwise one at a time."""
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600),
                                     connector=aiohttp.TCPConnector(limit=0)) as s:
        async def one(j):
            if j["kind"] == "score":
                return {"logprobs": await score(s, engine, j["ids"], j["adapter"])}
            toks, lps = await generate(s, engine, j["ids"], j["adapter"], j["n"])
            return {"tokens": toks, "logprobs": lps}
        if concurrent:
            outs = await asyncio.gather(*[one(j) for j in jobs])
        else:
            outs = [await one(j) for j in jobs]
    return [{**j, **o} for j, o in zip(jobs, outs)]
