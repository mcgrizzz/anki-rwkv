#!/usr/bin/env bash
# EX06 follow-up (descriptive): rise scan -> loss reproduction vs EX06 rows -> report -> commit
set -u
W=/mnt/bulk/ML/anki-rwkv-work; X=$W/wt/ex06; E=$X/artifacts/ex/ex06; O=$E/rises
. $W/env.sh; cd $E; mkdir -p $O; export EX06_BUILD=$W/scratch/ex06/build
[ "${SKIP_SCAN:-}" = 1 ] || $PY ex06_rises.py scan --dump $W/dumps/ex01/big-heldout --label "sm91s2-big-showtime/w8+s8@e2s-query" --users $W/wt/ex01/artifacts/ex/ex01/users-heldout-big.json --data $W/anki-rwkv/data/anki-revlogs-10k --out $O/side.jsonl --workers 16 || exit 1
$PY - <<PY || { echo "BLOCKER: losses do not reproduce EX06 rows"; exit 1; }
import json, sys, numpy as np
rows = {(r["user_id"], r["variant"]): r["loss"] for r in map(json.loads, open("phase-d/rows.jsonl"))}
w = 0.0; n = 0
for s in map(json.loads, open("rises/side.jsonl")):
    c = np.array(s["cell"]); u = s["user_id"]; LC = c[...,1].sum()
    for v, L in (("C0", LC), ("P", LC + c[...,3].sum()), ("REF", LC + c[...,4].sum())):
        w = max(w, abs(L - rows[(u, v)]) / L)
    n += 1
json.dump({"check": "rise scan losses vs EX06 phase D rows", "users": n, "max_rel": w, "pass": bool(n == 765 and w <= 1e-9)}, open("rises/repro.json", "w"))
sys.exit(0 if n == 765 and w <= 1e-9 else 1)
PY
$PY ex06_rises.py report --side $O/side.jsonl --out-dir $O > $O/report.log 2>&1 || exit 1
sha256sum $O/side.jsonl > $O/side-server-only.sha256
cd $X && git add -f artifacts/ex/ex06/rises/rises.json artifacts/ex/ex06/rises/repro.json artifacts/ex/ex06/rises/report.log artifacts/ex/ex06/rises/side-server-only.sha256 && git commit -q -m "EX06 follow-up (descriptive): rise scan and projection-change attribution; losses reproduce EX06 rows" && git push -q
echo "rises done"
