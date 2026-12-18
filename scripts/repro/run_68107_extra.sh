#!/usr/bin/env bash
# Added 2026-12-18 after A1 rounds 1-3 (0 deaths) and before any further result, because #68107 reports only
# 1/4 deaths on 0.34.0 (4/4 on 0.33.0): 4 clean rounds would not separate "does not reproduce" from chance
# (0.75^4 = 0.32). Extra arms, reported apart from the task's arms:
#   A1x: 8 more rounds of A1 (0.34.0, default flags) -> 12 rounds in all; 0/12 at the reporter's rate has p = 0.03.
#   C1 : vLLM 0.33.0 (reporter: 4/4 deaths), default flags, 2 rounds: positive control for our client and GPU.
#   source env.sh && bash scripts/repro/run_68107_extra.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
PY=.venv-bench/bin/python
rounds() { $PY scripts/repro/vllm_68107_round.py "$@" || { rc=$?; [[ $rc == 3 ]] && exit 3; echo "rounds $* rc=$rc"; }; }
rounds --arm C1 --rounds 2 --venv .venv-vllm-0.33
rounds --arm A1x --rounds 8
echo EXTRA_DONE
