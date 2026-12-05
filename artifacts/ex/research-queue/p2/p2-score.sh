#!/usr/bin/env bash
# Prompt 2 Step 4 scoring: each arm (ctl, rb, rbi) on the 732 set as soon as its training ended, REF w8+s8hx8,
# show-time + session inputs, deleted cards neighbour, EX01 benchmark curve dump. Waits on train-launch.log.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; SC=$W/wt/scorer-05c20ad5; P=$W/wt/research-queue/artifacts/ex/research-queue/p2
T=$W/wt/p2-run/artifacts/small-model; U=$W/wt/ex01/artifacts/ex/ex01/eval-users-732-fit.json
log() { echo "[$(date +%T)] $*" | tee -a $P/score-launch.log; }
score() {  # arm gpu
  local arm=$1 g=$2 claim; claim=$([ "$g" = 0 ] && echo gpu || echo gpu1)
  local ck=$T/p2-big-$arm/expertium/big-showtime/master.pth
  [ -f $ck ] || { log "STOP: no master for $arm"; return 1; }
  log "score $arm on GPU$g (master $(sha256sum $ck | cut -c1-12))"
  EX_GPU=$g R01_EXTRA_CLAIMS=gpu1 $M/.venv/bin/python $M/scripts/r01_queue.py run --owner p2 --purpose "P2 score $arm 732 (GPU$g)" --claim $claim --expected-minutes 30 \
    --launched-by "agent, nohup" -- /usr/bin/bash -c "export EX_GPU=$g; . $W/env.sh && gpu_free && cd $SC && \
    env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS SM179_INPUTS=session SM179_TIME_DATA=$M/data/anki-revlogs-10k-id \
    RWKV_HOST_TUNING=skip RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json \
    HELDOUT_GPU_MEMORY_FRACTION=0.8 EX01_DUMP_CURVE=1 \$PY -X utf8 $SC/scripts/small_model_heldout.py --pool 732 --users-file $U \
    --model p2-$arm=fork::$ck --only p2-$arm/w8+s8hx8 --inputs e2s-query --time-limit 21600 --split-existing --deleted-cards neighbour \
    --dump $W/dumps/p2-732/$arm --out $P/rows-732-$arm.jsonl" >> $P/score-$arm.log 2>&1
  log "score $arm exit $?: $(grep -c curve_log_loss $P/rows-732-$arm.jsonl) users"
}
declare -A done_=([none]=x)
while true; do
  for arm in ctl rb rbi; do
    [ -n "${done_[$arm]:-}" ] && continue
    if grep -q "$arm exit 0" $P/train-launch.log 2>/dev/null; then
      gb=$(grep -o "train rbi on GPU[01]" $P/train-launch.log | tail -1 | grep -o "[01]$")
      [ -z "$gb" ] && { sleep 5; continue; }   # wait until the rbi GPU is known
      if [ $arm = rbi ]; then g=$gb; else g=$((1 - gb)); fi   # ctl / rb on the GPU rbi does not use (queue serialises them)
      score $arm $g & done_[$arm]=1
    elif grep -qE "$arm exit [1-9]" $P/train-launch.log 2>/dev/null; then log "STOP: training $arm failed"; done_[$arm]=failed; fi
  done
  [ ${#done_[@]} = 4 ] && break   # 3 arms + the placeholder key
  sleep 120
done
wait
log "P2 SCORE DONE"
