#!/usr/bin/env bash
# EX08 amendment A2 (report only): C1, AF, AT at fp32+lr2.16.4q6x8 (the app's float32 weights + shipped state codec), 732 set, GPU 1.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; RT=$W/wt/ex08-run; E=$W/wt/ex08/artifacts/ex/ex08; G=$E/gpu
PY=$M/.venv/bin/python; COUNTS=$M/artifacts/full-run/run-8k-20261013/run.json; S=$W/scratch/ex08; TR=$S/train; R=$S/rows-app
U732=$W/wt/ex01/artifacts/ex/ex01/eval-users-732-fit.json; V=fp32+lr2.16.4q6x8; EDGES=0,1,3,5,9,16,32,128,300,1000
export R01_EXTRA_CLAIMS=gpu1
mkdir -p $R
ENV="env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 RWKV_NO_JIT=1 RWKV_HOST_TUNING=skip RWKV_MAIN_CHECKOUT=$M SM179_TIME_DATA=$M/data/anki-revlogs-10k-id RWKV_SPLIT_JSON=$COUNTS"
C="true"
for x in "c1 w64 ex08-ctl" "af w64-ex08f ex08-fin" "at w64-ex08t ex08-tap"; do
  set -- $x
  C="$C && cd $RT && $ENV HELDOUT_GPU_MEMORY_FRACTION=0.8 $PY -X utf8 scripts/small_model_heldout.py --pool 732 --users-file $U732 --model $1=expertium:$2:$TR/$3/master.pth --only $1/$V --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 21600 --out $R/rows-$1.jsonl >> $G/score-app.log 2>&1"
done
$PY $M/scripts/r01_queue.py run --owner ex08 --purpose "EX08 A2 report-only fp32+lr2.16.4q6x8 scoring (GPU1)" --claim gpu1 --expected-minutes 75 \
  --launched-by "agent, nohup" -- /usr/bin/bash -c "export EX_GPU=1; . $W/env.sh && gpu_free && $C"
echo "EX08 APPFMT DONE rc=$?"
