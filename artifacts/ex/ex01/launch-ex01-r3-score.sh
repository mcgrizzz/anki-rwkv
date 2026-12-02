#!/usr/bin/env bash
# EX01 A5 R3 scoring pass: the EX01 curve dump plus EX01_DUMP_CURVE_SCOPE=all (every curve-labelled review). GPU 0 only, through the queue; resumable (the scorer skips users
# already in --out). usage: launch-ex01-score.sh NAME SET TAG SPEC USERS_FILE POOL EST_DUMP_GB EXPECTED_MINUTES
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; X=$W/wt/ex01; SC=$W/wt/scorer-05c20ad5
NAME=$1 SET=$2 TAG=$3 SPEC=$4 USERS=$5 POOL=$6 EST=$7 MIN=$8
. $W/env.sh
G=$X/artifacts/ex/ex01/score/$NAME-$SET-all; D=$W/dumps/ex01/$NAME-$SET-all; mkdir -p $G $D
log() { echo "[$(date +%T)] $*" | tee -a $G/launch.log; }
need=$(( (2 * EST + 100) * 1000000000 )); avail=$(df -B1 --output=avail $W/dumps | tail -1)
[ "$avail" -gt "$need" ] || { log "STOP: free disk $avail < $need (2 x ${EST} GB + 100 GB)"; exit 1; }
[ -z "$(git -C $SC status --porcelain rwkv scripts expertium)" ] || { log "STOP: scorer tree has source edits"; exit 1; }
log "start: scorer $(git -C $SC rev-parse HEAD), ex01 $(git -C $X rev-parse HEAD), $SPEC, users $USERS, pool $POOL, free $avail B"
$PY $M/scripts/r01_queue.py run --owner ex01 --purpose "EX01 R3 score $NAME on $SET with all-scope curve dump (GPU$EX_GPU)" --claim $EX_CLAIM --expected-minutes $MIN \
  --launched-by "agent, tmux" -- /usr/bin/bash -c ". $W/env.sh && gpu0_free && nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader -i $EX_GPU && cd $SC && \
  time env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json \
  HELDOUT_GPU_MEMORY_FRACTION=0.8 EX01_DUMP_CURVE=1 EX01_DUMP_CURVE_SCOPE=all \$PY -X utf8 $SC/scripts/small_model_heldout.py --pool $POOL --users-file $USERS \
  --model $TAG=$SPEC --only $TAG/w8+s8 --inputs e2s-query --time-limit 21600 --split-existing --deleted-cards neighbour \
  --dump $D --out $G/rows.jsonl" >> $G/score.log 2>&1
log "exit $?; rows $(grep -c curve_log_loss $G/rows.jsonl) users scored, $(grep -c '\"error\"' $G/rows.jsonl) errors; dump $(du -sh $D | cut -f1)"
