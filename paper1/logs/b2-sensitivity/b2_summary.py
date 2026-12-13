"""Print one line per cell of a matrix from its events file and result.json files."""
import json, sys
from pathlib import Path
repo = Path(__file__).resolve().parents[2]
for m in sys.argv[1:]:
    ev = repo / "matrices" / f"{m}.events.jsonl"
    if not ev.exists():
        print("SUMMARY", m, "no events"); continue
    evs = [json.loads(l) for l in ev.read_text().splitlines()]
    for e in evs:
        if e["event"] not in ("cell_done", "cell_failed"):
            continue
        r = {}
        try: r = json.loads((repo / e["dir"] / "result.json").read_text())
        except Exception as x: r = {"error": f"no result.json: {x}"}
        d = r.get("dense") or {}
        c = d.get("coarse") or {}
        b = d.get("bootstrap") or {}
        eng = {}
        try: eng = json.loads((repo / e["dir"] / "engine.json").read_text())
        except Exception: pass
        kv = (r.get("kv_final") or {}) if isinstance(r.get("kv_final"), dict) else {}
        print("SUMMARY", m, e["cell"], e["event"], "goodput", d.get("goodput_rps"), "ci", b.get("ci95") or b.get("ci") or [b.get("lo"), b.get("hi")],
              "coarse", c.get("goodput_rps"), c.get("upper_bound_rps"), "status", str(d.get("crossing_status") or d.get("status"))[:60],
              "kv_tokens", kv.get("kv_tokens"), "knobs", json.dumps(eng.get("mapped_knobs"))[:120],
              "trunc", str(r.get("truncated") or e.get("truncated"))[:40],
              "guard_trips", sum(1 for x in evs if x["event"] == "guard_trip" and x.get("cell") == e["cell"]), "err", str(r.get("error") or e.get("reason"))[:200])
