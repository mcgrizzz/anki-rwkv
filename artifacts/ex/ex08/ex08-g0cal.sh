#!/usr/bin/env bash
# EX08 amendment A1: G0 calibration on 23 users (rebuilt base REF + F6; release SM118 REF as the platform reference).
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; RT=$W/wt/ex08-run; E=$W/wt/ex08/artifacts/ex/ex08; G=$E/gpu/g0-calibration
PY=$M/.venv/bin/python; COUNTS=$M/artifacts/full-run/run-8k-20261013/run.json; S=$W/scratch/ex08
REL=$W/weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth
mkdir -p $G; EDGES=0,1,3,5,9,16,32,128,300,1000
python3 -c "import json; u=json.load(open('$E/gpu/users-g0-calibration.json'))['users']; json.dump({'users': sorted(u+[2388,4676,1712])}, open('$G/users.json','w'))"
U=$G/users.json
b="env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS PYTORCH_JIT=0 RWKV_NO_JIT=1 RWKV_HOST_TUNING=skip RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$COUNTS HELDOUT_GPU_MEMORY_FRACTION=0.8 $PY -X utf8 scripts/small_model_heldout.py --pool 732 --users-file $U --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 7200"
ses="SM179_INPUTS=session SM179_TIME_DATA=$M/data/anki-revlogs-10k-id"
C="cd $RT && $ses $b --model base=expertium:w64:$S/rebuilt/master.pth --only base/w8+s8hx8 --out $G/rows-base.jsonl >> $G/score.log 2>&1"
C="$C && $ses $b --model base=expertium:w64:$S/rebuilt/master.pth --only base/w8+lr2.16.4q6x8 --out $G/rows-base.jsonl >> $G/score.log 2>&1"
C="$C && $b --model sm118-e26-dec2ep32k-t91s2=expertium:w64:$REL --only sm118-e26-dec2ep32k-t91s2/w8+s8hx8 --out $G/rows-sm118.jsonl >> $G/score.log 2>&1"
rm -f $G/rows-*.jsonl
$PY $M/scripts/r01_queue.py run --owner ex08 --purpose "EX08 A1 G0 calibration (GPU0)" --claim gpu --expected-minutes 15 \
  --launched-by "agent, nohup" -- /usr/bin/bash -c "export EX_GPU=0; . $W/env.sh && gpu_free && $C" || { echo "EX08 G0CAL FAILED"; exit 1; }
$PY $E/ex08_g0cal.py --base-rows $G/rows-base.jsonl --sm118-rows $G/rows-sm118.jsonl --committed $S/sm195-rows-732.jsonl \
  --upstream-sm148 $W/wt/scorer-05c20ad5/artifacts/small-model/sm148/gpu/sm148-rows-732.jsonl --users $U --out $E/gpu/check-g0-calibration.json
echo "EX08 G0CAL DONE rc=$?"
