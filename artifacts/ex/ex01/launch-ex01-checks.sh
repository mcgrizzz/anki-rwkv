#!/usr/bin/env bash
# EX01 checks 1-3 for one model (design.md, "Checks before any result is read"). GPU 0 only, through the queue.
# usage: launch-ex01-checks.sh NAME TAG SPEC USERS_FILE RECORDED_ROWS RECORDED_LABEL_SUFFIX
#   e.g. small sm118-e26-dec2ep32k-t91s2 expertium:w64:<pth> users-check-small.json <rows.jsonl> w8+s8@e2s-query
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; X=$W/wt/ex01; SC=$W/wt/scorer-05c20ad5
NAME=$1 TAG=$2 SPEC=$3 USERS=$4 RECORDED=$5 SUFFIX=$6
. $W/env.sh
G=$X/artifacts/ex/ex01/checks/$NAME; D=$W/dumps/ex01/check-$NAME; mkdir -p $G $D
log() { echo "[$(date +%T)] $*" | tee -a $G/launch.log; }
avail=$(df -B1 --output=avail $W/dumps | tail -1); [ "$avail" -gt 200000000000 ] || { log "STOP: free disk $avail < 200 GB"; exit 1; }
[ -z "$(git -C $SC status --porcelain rwkv scripts expertium)" ] || { log "STOP: scorer tree has source edits"; exit 1; }
log "scorer $(git -C $SC rev-parse HEAD), ex01 $(git -C $X rev-parse HEAD), model $SPEC"
score() {  # score PASS EXTRA_ENV EXTRA_ARGS
  $PY $M/scripts/r01_queue.py run --owner ex01 --purpose "EX01 check $NAME pass $1 (8 users, GPU$EX_GPU)" --claim $EX_CLAIM --expected-minutes 10 \
    --launched-by "agent, tmux" -- /usr/bin/bash -c ". $W/env.sh && gpu0_free && cd $SC && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS \
    RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json HELDOUT_GPU_MEMORY_FRACTION=0.8 $2 \
    \$PY -X utf8 $SC/scripts/small_model_heldout.py --pool 732 --users-file $USERS --model $TAG=$SPEC --only $TAG/w8+s8 \
    --inputs e2s-query --time-limit 1800 --split-existing --deleted-cards neighbour $3 --out $G/rows-$1.jsonl" >> $G/score.log 2>&1
}
rm -f $G/rows-A.jsonl $G/rows-B.jsonl; rm -f $D/*.npz
score A "" "" || { log "pass A failed"; exit 1; }
score B "EX01_DUMP_CURVE=1" "--dump $D" || { log "pass B failed"; exit 1; }
log "check 1"; $PY $M/scripts/local_compare_rows.py --ours $G/rows-A.jsonl --recorded $RECORDED --label "$TAG/$SUFFIX" --json $G/check1.json | tee -a $G/launch.log
log "check 2"; $PY $X/scripts/ex01_check_rows.py --a $G/rows-A.jsonl --b $G/rows-B.jsonl --out $G/check2.json | tee -a $G/launch.log
log "check 3"; $PY $X/scripts/ex01_curve.py check3 --dump $D --label "$TAG/$SUFFIX" --out $G/check3.json | tee -a $G/launch.log
log "check 4"; $PY $X/scripts/ex01_fit.py check4 --dump $D --label "$TAG/$SUFFIX" --users $USERS --out $G/check4.json 2>/dev/null | tee -a $G/launch.log
log "DONE"
