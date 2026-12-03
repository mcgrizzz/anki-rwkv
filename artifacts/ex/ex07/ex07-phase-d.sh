#!/usr/bin/env bash
# EX07 phase D pipeline (CPU): C1-C4 (Rust) and the Python/Rust table check must pass -> replay -> C0 rows reproduce R3 -> report -> commit.
set -u
GS=${1:-129}; SFX=$([ $GS = 129 ] && echo "" || echo "-g$GS")
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; X=$W/wt/ex07; E=$X/artifacts/ex/ex07; O=$E/phase-d$SFX; S=$W/scratch/ex07
. $W/env.sh; cd $E; mkdir -p $O
L="sm91s2-big-showtime/w8+s8@e2s-query"; U=$W/wt/ex01/artifacts/ex/ex01/users-heldout-big.json
log() { echo "[$(date +%T)] $*"; }
[ -z "$(git -C $X status --porcelain artifacts/ex/ex07/*.py artifacts/ex/ex07/checks/src)" ] || { log "BLOCKER: uncommitted EX07 code"; exit 1; }
python3 -c "import json,sys; sys.exit(0 if json.load(open('checks/checks-c1-c4$SFX.json'))['pass'] else 1)" || { log "BLOCKER: C1-C4 failed"; exit 1; }
$PY ex07_phase_d.py tablecheck --grid checks/grid-g$GS.json --curves $S/curves10k.f32 --rust-tables checks/tables-first1000$SFX.f32 --out checks/tablecheck$SFX.json || { log "BLOCKER: table check failed"; exit 1; }
log "phase D start: ex07 $(git -C $X rev-parse --short HEAD)"
$PY ex07_phase_d.py replay --dump $W/dumps/ex01/big-heldout --label "$L" --users $U --data $M/data/anki-revlogs-10k --grid checks/grid-g$GS.json --out $O/rows.jsonl --workers 16 || { log "BLOCKER: replay failed"; exit 1; }
$PY - <<PY || { log "BLOCKER: C0 rows do not reproduce R3"; exit 1; }
import json, sys
mine = {r["user_id"]: r["loss"] for r in map(json.loads, open("phase-d$SFX/rows.jsonl")) if r["variant"] == "C0"}
rec = [r for r in map(json.loads, open("/mnt/bulk/ML/anki-rwkv-work/wt/ex01/artifacts/ex/ex01/fit/ex01-r3-rows-big-fork.jsonl")) if r["variant"] == "C0"]
w = max(abs(mine[r["user_id"]] - r["loss"]) / r["loss"] for r in rec); ok = len(mine) == len(rec) and w <= 1e-9
json.dump({"check": "C0 rows vs recorded R3 fork C0 rows", "users": len(rec), "max_rel": w, "pass": ok}, open("checks/c0-repro$SFX.json", "w")); sys.exit(0 if ok else 1)
PY
log "checks pass"
$PY ex07_phase_d_report.py --rows $O/rows.jsonl --out-dir $O > $O/report.log 2>&1 || { log "BLOCKER: report failed"; exit 1; }
cd $O && sha256sum rows.jsonl > rows-server-only.sha256 && cd $X
sha256sum $O/rows-side.jsonl >> $O/rows-server-only.sha256
git add -f artifacts/ex/ex07/checks/*.json artifacts/ex/ex07/phase-d$SFX/phase-d.json artifacts/ex/ex07/phase-d$SFX/report.log artifacts/ex/ex07/phase-d$SFX/rows-server-only.sha256
git commit -q -m "EX07 phase D grid $GS (developmental): checks pass; non-inferiority report N1-N5" && git push -q || log "commit/push failed (size guard?)"
log "phase D done"
