#!/usr/bin/env python3
"""Table of the vLLM #68107 rounds (results/*_vllm_repro-68107-<arm>/r*/round.json), and per round an excerpt of the
server log's error lines (server_errors.txt, access-log and throughput lines dropped, at most 150 lines) next to
round.json, since the full logs stay in the git-ignored logs/68107/.
    python scripts/repro/summarize_68107.py [--md]
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
rows = []
for d in sorted((REPO / "results").glob("*_vllm_repro-68107-*")):
    arm = json.loads((d / "arm.json").read_text())
    rounds = []
    for rd in sorted(d.glob("r*/round.json"), key=lambda p: int(p.parent.name[1:])):
        r = json.loads(rd.read_text())
        rounds.append(r)
        log = REPO / r["server_log"]
        if log.exists() and not (rd.parent / "server_errors.txt").exists():
            keep = [ln for ln in log.read_text(errors="replace").splitlines()
                    if "POST /v1/completions" not in ln and "loggers.py" not in ln]
            start = next((i for i, ln in enumerate(keep) if "ERROR" in ln or "Traceback" in ln
                          or "terminate called" in ln or "VLLMValidationError" in ln), None)
            if start is not None:
                (rd.parent / "server_errors.txt").write_text("\n".join(keep[start:start + 150]) + "\n")
    died = [r for r in rounds if r.get("engine_died")]
    c = [r.get("client") or {} for r in rounds]
    not_ready = sum(1 for r in rounds if not r.get("ready"))
    rows.append({"arm": arm["arm"] + (" (server did not start)" if rounds and not_ready == len(rounds) else ""),
                 "vllm": arm["vllm"], "not_ready": not_ready, "dir": d.name, "rounds": len(rounds),
                 "refused": (d / "refused.jsonl").exists(),
                 "flags": " ".join(arm["server_cmd"][arm["server_cmd"].index("--lora-modules") + 2:]) or "default",
                 "gen_model": "base" if "--gen-model" in arm["client_cmd"] else "a32",
                 "died": len(died), "load_rounds": len(rounds) - not_ready, "time_to_death_s": [r["time_to_death_s"] for r in died],
                 "symptoms": sorted({s for r in died for s, n in r["grep"].items() if n}),
                 "gen_ok": [x.get("gen_ok") for x in c], "score_ok": [x.get("score_ok") for x in c],
                 "score_failed": [x.get("score_failed") for x in c], "first_errors": [x.get("first_error") for x in c
                                                                                    if x.get("first_error")][:2]})
if "--md" in sys.argv:
    print("| arm | vLLM | extra flags | generations to | engine died / rounds | time to death (s) | symptom |")
    print("|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['arm']} | {r['vllm']} | {r['flags']} | {r['gen_model']} | {r['died']} / {r['load_rounds']} | "
              f"{', '.join(str(t) for t in r['time_to_death_s']) or '-'} | {', '.join(r['symptoms']) or '-'} |")
else:
    print(json.dumps(rows, indent=1))
