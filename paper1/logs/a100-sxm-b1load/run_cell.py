"""Run one load cell with the S-LoRA artifact's own request generator and client
(benchmarks/run_exp.py, benchmarks/trace.py), unchanged. This wrapper only adds a
deadline and saves per-request latencies. Run from S-LoRA/benchmarks."""
import argparse, asyncio, importlib, json, sys, time
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--client", default="run_exp")  # run_exp or run_exp_stream (one-line patch)
p.add_argument("--num-adapters", type=int, required=True)
p.add_argument("--duration", type=int, required=True)
p.add_argument("--req-rate", type=float, default=10)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--deadline", type=float, required=True)
p.add_argument("--tag", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

sys.path.insert(0, ".."); sys.path.insert(0, ".")
m = importlib.import_module(a.client)
from exp_suite import BASE_MODEL, LORA_DIR
from trace import generate_requests

N = a.num_adapters
config = (N, 1, a.req_rate, 1, a.duration, [8, 512], [8, 512])
m.config = config  # get_res_stats reads this module global
base = BASE_MODEL["S2"]
dirs = m.get_adapter_dirs(N, LORA_DIR["S2"])
dirs = [(base, dirs[i]) for i in range(N)]
reqs = generate_requests(N, 1, a.req_rate, 1, a.duration, [8, 512], [8, 512], dirs, seed=a.seed)
for i in range(N):
    m.vllm_packed_adapter_dir_to_url_map[dirs[i][1]] = f"http://127.0.0.1:{8000 + i}"
per_adapter = {}
for r in reqs:
    per_adapter[r.adapter_dir] = per_adapter.get(r.adapter_dir, 0) + 1

# Side records only; request timing and payload are untouched.
import aiohttp
STATUS = {}   # "port:status" -> count
ERRORS = []
_tc = aiohttp.TraceConfig()
async def _on_end(session, ctx, params):
    k = f"{params.url.port}:{params.response.status}"; STATUS[k] = STATUS.get(k, 0) + 1
async def _on_exc(session, ctx, params):
    k = f"{params.url.port}:exception"; STATUS[k] = STATUS.get(k, 0) + 1
_tc.on_request_end.append(_on_end); _tc.on_request_exception.append(_on_exc)
_orig_init = aiohttp.ClientSession.__init__
def _init(self, *args, **kw):
    kw.setdefault("trace_configs", [_tc]); _orig_init(self, *args, **kw)
aiohttp.ClientSession.__init__ = _init
_orig_send = m.send_request
async def _send(*args, **kw):
    try:
        return await _orig_send(*args, **kw)
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa
        ERRORS.append(repr(e)[:200]); return None
m.send_request = _send

async def go():
    try:
        await asyncio.wait_for(m.benchmark("vllm-packed", "http://localhost:8000", reqs), a.deadline)
        return False
    except asyncio.TimeoutError:
        return True

t0 = time.time()
timed_out = asyncio.run(go())
bt = time.time() - t0
done = list(m.REQUEST_LATENCY)
res = {"tag": a.tag, "client": a.client, "seed": a.seed, "num_requests": len(reqs),
       "completed": len(done), "timed_out": timed_out, "benchmark_time": bt,
       "requests_per_adapter": sorted(per_adapter.values(), reverse=True),
       "http_status_by_port": STATUS, "client_errors": len(ERRORS), "client_error_sample": ERRORS[:3]}
if done:
    try:
        res["artifact_stats"] = m.get_res_stats(done, bt, "vllm-packed", warmup_time=10,
                                                warmup_num=int(a.req_rate * 10))["result"]
    except Exception as e:  # noqa
        res["stats_error"] = repr(e)
    lat = np.array([d[2] for d in done]); ftl = np.array([d[3] for d in done if d[3] is not None])
    res["latency_p50"] = float(np.percentile(lat, 50)); res["latency_p90"] = float(np.percentile(lat, 90))
    if len(ftl):
        res["first_chunk_p50"] = float(np.percentile(ftl, 50)); res["first_chunk_p90"] = float(np.percentile(ftl, 90))
        res["first_chunk_under_6s"] = float((ftl < 6).sum() / len(reqs))
    res["latency_under_6s"] = float((lat < 6).sum() / len(reqs))
with open(a.out, "a") as f:
    f.write(json.dumps(res) + "\n")
with open(a.out.replace(".jsonl", f"_{a.tag}_requests.json"), "w") as f:
    json.dump(done, f)
s = res.get("artifact_stats", {})
print("CELL", a.tag, "completed", len(done), "of", len(reqs), "timed_out", timed_out,
      "thr", round(s.get("throughput", 0), 3), "avg_lat", round(s.get("avg_latency", 0), 2),
      "avg_first", round(s.get("avg_first_token_latency", 0), 2), "attain", round(s.get("avg_attainment", 0), 4),
      "first_chunk_p50", round(res.get("first_chunk_p50", -1), 2), "status", json.dumps(STATUS).replace(" ", ""), "errors", len(ERRORS))
