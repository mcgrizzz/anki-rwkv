#!/usr/bin/env bash
# EX04: the five training runs (4 configurations + zero-gate control Z; design "Training recipe"), one lane per GPU, each run a resumable queue ticket.
# usage: launch-ex04-train.sh GPU FOLDER...   (a complete folder is skipped; an interrupted one resumes from its snapshot)
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; RT=$W/wt/ex04-run; E=$W/wt/ex04/artifacts/ex/ex04
export EX_GPU=$1; shift; . $W/env.sh
log() { echo "[$(date +%T)] GPU$EX_GPU $*"; }
for d in "$@"; do
  res=$RT/artifacts/small-model/$d/expertium/E89-F65e-F77a/result.json
  if [ -f $res ] && python3 -c "import json,sys; r=json.load(open('$res')); sys.exit(0 if r.get('status')=='complete' and not r.get('smoke_only') else 1)"; then
    log "$d complete; skipped"; continue
  fi
  log "train $d, run tree $(git -C $RT rev-parse --short HEAD)"
  $PY $M/scripts/r01_queue.py run --owner ex04 --purpose "EX04 train $d (GPU$EX_GPU)" --claim $EX_CLAIM --expected-minutes 70 --launched-by "agent, nohup" -- \
    /usr/bin/bash -c ". $W/env.sh && gpu_free && cd $RT && RWKV_DELETED_CARDS=neighbour EX03_GATES=G1 EX04_LOSS=binary_instant \$PY -X utf8 $E/ex04_run.py run --out artifacts/small-model/$d" \
    >> $E/train-logs/$d.log 2>&1
  rc=$?
  log "$d exit $rc: $(python3 -c "import json; r=json.load(open('$res')); print(r.get('status'), r.get('updates'), r.get('review_presentations'), round(r.get('training_seconds',0)/60,1), 'min')" 2>/dev/null)"
  [ $rc = 0 ] || { log "STOP: $d failed (see train-logs/$d.log)"; exit 1; }
done
log "lane done"
