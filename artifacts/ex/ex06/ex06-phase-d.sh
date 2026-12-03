#!/usr/bin/env bash
# EX06 phase D pipeline (CPU only): replay on EX01's Big held-out dump -> E1-E6 -> report only if all pass -> commit.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; X=$W/wt/ex06; E=$X/artifacts/ex/ex06; O=$E/phase-d
. $W/env.sh; cd $E; mkdir -p $O $W/scratch/ex06/build; export EX06_BUILD=$W/scratch/ex06/build
L="sm91s2-big-showtime/w8+s8@e2s-query"; U=$W/wt/ex01/artifacts/ex/ex01/users-heldout-big.json
log() { echo "[$(date +%T)] $*"; }
[ -z "$(git -C $X status --porcelain artifacts/ex/ex06/*.py artifacts/ex/ex06/*.c)" ] || { log "BLOCKER: uncommitted EX06 code"; exit 1; }
log "phase D start: ex06 $(git -C $X rev-parse --short HEAD)"
$PY ex06_phase_d.py replay --dump $W/dumps/ex01/big-heldout --label "$L" --users $U --data $M/data/anki-revlogs-10k --out $O/rows.jsonl --workers 16 || { log "BLOCKER: replay failed"; exit 1; }
$PY ex06_phase_d.py checks --dump $W/dumps/ex01/big-heldout --label "$L" --users $U --rows $O/rows.jsonl --r3-dir $W/wt/ex01/artifacts/ex/ex01/fit --out $O/checks.json || { log "BLOCKER: integrity check failed; report not produced"; exit 1; }
log "E1-E6 pass"
$PY ex06_phase_d_report.py --rows $O/rows.jsonl --out-dir $O > $O/report.log 2>&1 || { log "BLOCKER: report failed"; exit 1; }
cd $O && sha256sum rows.jsonl > rows-server-only.sha256 && cd $X
git add -f artifacts/ex/ex06/phase-d/checks.json artifacts/ex/ex06/phase-d/phase-d.json artifacts/ex/ex06/phase-d/phase-d.md artifacts/ex/ex06/phase-d/report.log artifacts/ex/ex06/phase-d/rows-server-only.sha256 artifacts/ex/ex06/phase-d/rows-side.jsonl
git commit -q -m "EX06 phase D (developmental): E1-E6 pass; report and continue-rule evaluation (S/C not scored)" && git push -q || log "commit/push failed"
log "phase D done"
