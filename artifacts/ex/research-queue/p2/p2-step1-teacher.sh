#!/usr/bin/env bash
# Prompt 2 Step 1: fp32 teacher passes (p2_teacher.py, identity-checked against the scorer) of SM188 (GPU 0) and SM187
# (GPU 1) on 200 Big training users and on the 732 set. Scoring only.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; SC=$W/wt/scorer-05c20ad5; Q=$W/wt/research-queue/artifacts/ex/research-queue; O=$Q/p2
log() { echo "[$(date +%T)] $*" | tee -a $O/step1-launch.log; }
lane() {  # gpu model
  local g=$1 m=$2 claim; claim=$([ "$g" = 0 ] && echo gpu || echo gpu1)
  for set in train200:$O/users-step1-train200.json s732:$W/wt/ex01/artifacts/ex/ex01/eval-users-732-fit.json; do
    local name=${set%%:*} uf=${set#*:}
    log "lane $g $m $name start"
    EX_GPU=$g R01_EXTRA_CLAIMS=gpu1 $M/.venv/bin/python $M/scripts/r01_queue.py run --owner p2 --purpose "P2 step1 teacher $m $name (GPU$g)" --claim $claim --expected-minutes 25 \
      --launched-by "agent, nohup" -- /usr/bin/bash -c "export EX_GPU=$g; . $W/env.sh && gpu_free && cd $SC && \
      env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS SM179_INPUTS=session SM179_TIME_DATA=$M/data/anki-revlogs-10k-id \
      RWKV_HOST_TUNING=skip RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json \
      $M/.venv/bin/python -X utf8 $Q/p2_teacher.py --ckpt $W/scratch/ex10/masters/$m.pth --users $uf --out $W/dumps/p2-teacher/$m-$name" >> $O/step1-$m-$name.log 2>&1
    log "lane $g $m $name exit $?: $(ls $W/dumps/p2-teacher/$m-$name | wc -l) users"
  done
}
lane 0 sm188 & P=$!
sleep 15
lane 1 sm187 &
wait $P; wait
log "P2 STEP1 TEACHER DONE"
