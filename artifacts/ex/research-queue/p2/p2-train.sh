#!/usr/bin/env bash
# Prompt 2 Steps 2-3: export -> smokes (3 arms) -> control + Arm 2A in parallel (GPU 0 / GPU 1) -> Arm 2B.
# STOP_AFTER_SMOKE=1 stops after the smokes. Resumable: a rerun skips a finished export and resumes trainings.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; T=$W/wt/p2-run; P=$W/wt/research-queue/artifacts/ex/research-queue/p2
PY=$M/.venv/bin/python; REPLAY=$W/dumps/p2-replay-sm188
log() { echo "[$(date +%T)] $*" | tee -a $P/train-launch.log; }
BASE="RWKV_DELETED_CARDS=neighbour SM179_INPUTS=session SM179_TIME_DATA=$M/data/anki-revlogs-10k-id RWKV_HOST_TUNING=skip RWKV_MAIN_CHECKOUT=$M"
[ -z "$(git -C $T status --porcelain scripts expertium rwkv)" ] || { log "STOP: run tree has uncommitted code"; exit 1; }
until grep -q "P2 STEP2 TEACHER DONE" $P/step2-launch.log 2>/dev/null; do sleep 60; done
n=$(ls $W/dumps/p2-teacher/sm188-train-all | wc -l); [ "$n" = 4799 ] || { log "STOP: teacher has $n of 4799 users"; exit 1; }
if [ ! -f $REPLAY/export-stats.json ]; then
  log "export start"; $PY $P/p2_export.py --teacher-out $W/dumps/p2-teacher/sm188-train-all --teacher-ckpt $W/scratch/ex10/masters/sm188.pth \
    --data $M/data/anki-revlogs-10k --out $REPLAY >> $P/export.log 2>&1 || { log "STOP: export failed"; exit 1; }
  log "export done: $(cat $REPLAY/export-stats.json)"
fi
arm_env() { case $1 in rb) echo "$BASE P2_KD_RATING=0";; *) echo "$BASE";; esac; }
job() {  # gpu arm command minutes
  local g=$1 arm=$2 cmd=$3 min=$4 claim; claim=$([ "$g" = 0 ] && echo gpu || echo gpu1)
  EX_GPU=$g R01_EXTRA_CLAIMS=gpu1 $PY $M/scripts/r01_queue.py run --owner p2 --purpose "P2 $cmd $arm (GPU$g)" --claim $claim --expected-minutes $min \
    --launched-by "agent, nohup" -- /usr/bin/bash -c "export EX_GPU=$g; . $W/env.sh && gpu_free && cd $T && \
    env $(arm_env $arm) $PY -X utf8 scripts/sm72_big_epoch.py $cmd --out artifacts/small-model/p2-big-$arm" >> $P/$cmd-$arm.log 2>&1
}
for arm in ctl rb rbi; do
  if [ ! -f $P/smoke-$arm.ok ]; then
    log "smoke $arm"; job 0 $arm smoke 15 && touch $P/smoke-$arm.ok || { log "STOP: smoke $arm failed"; exit 1; }
  fi
done
log "smokes ok"
[ "${STOP_AFTER_SMOKE:-0}" = 1 ] && { log "STOP_AFTER_SMOKE"; exit 0; }
log "train ctl (GPU0) + rb (GPU1)"
( job 0 ctl run 600; log "ctl exit $?" ) & PC=$!
sleep 30
( job 1 rb run 600; log "rb exit $?" ) & PR=$!
wait -n $PC $PR
if kill -0 $PC 2>/dev/null; then G=1; else G=0; fi
log "train rbi on GPU$G"
( job $G rbi run 600; log "rbi exit $?" ) & PB=$!
wait
log "P2 TRAIN DONE"
