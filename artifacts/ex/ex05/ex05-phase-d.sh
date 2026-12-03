#!/usr/bin/env bash
# EX05 phase D pipeline (CPU only): replays on EX01's held-out dumps -> checks 1-4 -> report (only if every check passes) -> commit.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; X=$W/wt/ex05; E=$X/artifacts/ex/ex05; O=$E/phase-d; F=$W/wt/ex01/artifacts/ex/ex01/fit
D=$M/data/anki-revlogs-10k; . $W/env.sh; cd $E; mkdir -p $O/checks
log() { echo "[$(date +%T)] $*"; }
SMALL="sm118-e26-dec2ep32k-t91s2/w8+s8@e2s-query"; TINY="sm130-th-dec2ep32k-t91s2/w8+s8@e2s-query"; BIG="sm91s2-big-showtime/w8+s8@e2s-query"
UST=$W/wt/ex01/artifacts/ex/ex01/users-heldout-small-tiny.json; UB=$W/wt/ex01/artifacts/ex/ex01/users-heldout-big.json
log "phase D start: ex05 $(git -C $X rev-parse --short HEAD), ex01 scripts $(git -C $W/wt/ex01 rev-parse --short HEAD)"
[ -z "$(git -C $X status --porcelain artifacts/ex/ex05/*.py)" ] || { log "BLOCKER: uncommitted EX05 code"; exit 1; }
run() {  # model curve label users workers
  $PY ex05_phase_d.py replay --dump-all $W/dumps/ex01/$1-heldout-all --dump-bench $W/dumps/ex01/$1-heldout --label "$3" --users $4 \
    --data $D --curve $2 --device cpu --model $1 --set heldout-ex05d-$2 --out $O/rows-$1-$2.jsonl --workers $5 2>&1 | grep -v RuntimeWarning | grep -v "return np.where" || return 1
}
[ "${SKIP_REPLAY:-}" = 1 ] && log "SKIP_REPLAY=1: replays from the earlier run of this pipeline (rows on disk)" || { run small scorer "$SMALL" $UST 24 && run tiny scorer "$TINY" $UST 24 && run big fork "$BIG" $UB 16 && run big scorer "$BIG" $UB 16 || { log "BLOCKER: replay failed"; exit 1; }; }
log "replays done"
ok=1
for mc in small:scorer tiny:scorer big:fork big:scorer; do
  m=${mc%:*}; c=${mc#*:}
  extra=""; [ $c = scorer ] && extra="--ex01-rows $F/ex01-rows-$m-heldout.jsonl"
  $PY ex05_phase_d.py check --rows $O/rows-$m-$c.jsonl --r3-rows $F/ex01-r3-rows-$m-$c.jsonl $extra --out $O/checks/check12-$m-$c.json > /dev/null || { ok=0; log "check 1/2 FAILED $m $c"; }
done
for x in "small scorer $SMALL $UST" "tiny scorer $TINY $UST" "big fork $BIG $UB"; do
  set -- $x
  $PY ex05_phase_d.py leak --dump-all $W/dumps/ex01/$1-heldout-all --dump-bench $W/dumps/ex01/$1-heldout --label "$3" --users $4 --data $D \
    --curve $2 --device cpu --model $1 --out $O/checks/check34-$1-$2.json 2>&1 | grep -v Warning | grep -v "return np.where" | tail -1
  [ ${PIPESTATUS[0]} -eq 0 ] || { ok=0; log "check 3/4 FAILED $1 $2"; }
done
[ $ok = 1 ] || { log "BLOCKER: integrity check failed; results not read, report not produced"; exit 1; }
log "checks 1-4 pass"
$PY ex05_phase_d_report.py --runs small:scorer:$O/rows-small-scorer.jsonl tiny:scorer:$O/rows-tiny-scorer.jsonl big:fork:$O/rows-big-fork.jsonl big:scorer:$O/rows-big-scorer.jsonl --out-dir $O > $O/report.log 2>&1 || { log "BLOCKER: report failed"; exit 1; }
cd $X && git add -f artifacts/ex/ex05/phase-d && git commit -q -m "EX05 phase D (developmental, examined cohorts): replays, checks 1-4 pass, report and continue decision" && git push -q
log "phase D done: continue_to_S=$(python3 -c "import json;print(json.load(open('$O/phase-d.json'))['decision']['continue_to_S'])")"
