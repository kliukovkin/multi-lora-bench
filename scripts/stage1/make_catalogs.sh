#!/usr/bin/env bash
# Adapter catalogs for one base model (Task 4): uniform-rank catalogs at r8/16/32/64 and a census-mix
# catalog (r8 12 %, r16 42 %, r32 21 %, r64 20 %, r128 5 %). All-linear, float32 on disk. Usage: make_catalogs.sh <model> [n]
set -euo pipefail
cd "$(dirname "$0")/../.."; source env.sh
M="$1"; N="${2:-128}"; S=$(echo "$M" | tr '/' '_' | tr 'A-Z' 'a-z')
gen() { .venv-bench/bin/python scripts/make_synthetic_adapters.py --base-model "$M" -n "$N" --targets all-linear --dtype float32 "$@"; }
for r in 8 16 32 64; do d="adapters/$S-r$r-all-$N"; [ -f "$d/manifest.json" ] || gen --rank $r --seed $((1000*r)) --prefix a --out-dir "$d"; done
d="adapters/$S-census-all-$N"; [ -f "$d/manifest.json" ] || gen --rank-mix census --seed 77 --prefix m --out-dir "$d"
du -sh adapters/$S-* 2>/dev/null
