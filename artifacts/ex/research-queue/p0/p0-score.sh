#!/usr/bin/env bash
# EX10 stage 0b: score the rebuilt SM187 (GPU 0) and SM188 (GPU 1) on the developmental Big held-out users (= SM187
# decisive users = EX01 held-out), REF w8+s8hx8, show-time inputs with session inputs, deleted cards neighbour, with the
# EX01 benchmark curve dump and the all-scope dump; then the G0 reproduction check against SM187's / SM188's committed
# decisive rows. No training. usage: ex10-score.sh
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; E=$W/wt/ex10/artifacts/ex/ex10; SC=$W/wt/scorer-05c20ad5; O=/mnt/bulk/ML/anki-rwkv-work/wt/research-queue/artifacts/ex/research-queue/p0
PY=$M/.venv/bin/python; U=$W/wt/ex01/artifacts/ex/ex01/eval-users-732-fit.json
log() { echo "[$(date +%T)] $*" | tee -a $O/launch.log; }
[ -z "$(git -C $SC status --porcelain rwkv scripts expertium)" ] || { log "STOP: scorer tree has source edits"; exit 1; }
lane() {  # gpu tag master
  local g=$1 tag=$2 ck=$3 claim; claim=$([ "$g" = 0 ] && echo gpu || echo gpu1)
  local D=$W/dumps/p0-732/$tag; mkdir -p $D
  log "lane $g: $tag start (scorer $(git -C $SC rev-parse --short HEAD), master $(sha256sum $ck | cut -c1-12))"
  EX_GPU=$g R01_EXTRA_CLAIMS=gpu1 $PY $M/scripts/r01_queue.py run --owner p0 --purpose "P0 732 score $tag (GPU$g)" --claim $claim --expected-minutes 30 \
    --launched-by "agent, nohup" -- /usr/bin/bash -c "export EX_GPU=$g; . $W/env.sh && gpu_free && cd $SC && \
    env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS SM179_INPUTS=session SM179_TIME_DATA=$M/data/anki-revlogs-10k-id \
    RWKV_HOST_TUNING=skip RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json \
    HELDOUT_GPU_MEMORY_FRACTION=0.8 EX01_DUMP_CURVE=1 \$PY -X utf8 $SC/scripts/small_model_heldout.py --pool 732 --users-file $U \
    --model $tag=fork::$ck --only $tag/w8+s8hx8 --inputs e2s-query --time-limit 21600 --split-existing --deleted-cards neighbour \
    --dump $D --dump-scope all --out $O/rows-$tag.jsonl" >> $O/score-$tag.log 2>&1
  log "lane $g: $tag exit $?; $(grep -c curve_log_loss $O/rows-$tag.jsonl) users, $(grep -c "\"error\"" $O/rows-$tag.jsonl) errors"
}
lane 0 sm187-big-ses $W/scratch/ex10/masters/sm187.pth &
P0=$!
sleep 20
lane 1 sm188-big-ses $W/scratch/ex10/masters/sm188.pth &
wait $P0; wait
$PY $E/ex10_g0.py --ours $O/rows-sm187-big-ses.jsonl $O/rows-sm188-big-ses.jsonl --recorded $W/scratch/ex10/sm187-rows-732.jsonl $W/scratch/ex10/sm188-rows-732.jsonl --out x > $O/g0-732.json; cat $O/g0-732.json >> $O/launch.log
log "P0 732 scoring DONE"
