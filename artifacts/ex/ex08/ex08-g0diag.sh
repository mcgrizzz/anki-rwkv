#!/usr/bin/env bash
# EX08 G0 diagnosis (after G0 failed on user 1712's REF curve, before any training): (a) the release Small SM118 (its
# original master.pth) at REF on the smoke users with this tree, against upstream's committed SM148 rows; (b) the rebuilt
# base re-scored twice (run-to-run determinism on this GPU).
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; RT=$W/wt/ex08-run; E=$W/wt/ex08/artifacts/ex/ex08; G=$E/gpu/g0-diagnosis
PY=$M/.venv/bin/python; COUNTS=$M/artifacts/full-run/run-8k-20261013/run.json; S=$W/scratch/ex08
REL=$W/weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth
mkdir -p $G; U=$E/gpu/users-smoke.json; EDGES=0,1,3,5,9,16,32,128,300,1000
base="env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS PYTORCH_JIT=0 RWKV_NO_JIT=1 RWKV_HOST_TUNING=skip RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$COUNTS HELDOUT_GPU_MEMORY_FRACTION=0.8 $PY -X utf8 scripts/small_model_heldout.py --pool 732 --users-file $U --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES --time-limit 3600"
C="cd $RT && $base --model sm118-e26-dec2ep32k-t91s2=expertium:w64:$REL --only sm118-e26-dec2ep32k-t91s2/w8+s8hx8 --out $G/rows-sm118.jsonl >> $G/score.log 2>&1"
for k in 1 2; do
  C="$C && SM179_INPUTS=session SM179_TIME_DATA=$M/data/anki-revlogs-10k-id $base --model base=expertium:w64:$S/rebuilt/master.pth --only base/w8+s8hx8 --out $G/rows-base-rerun$k.jsonl >> $G/score.log 2>&1"
done
rm -f $G/rows-*.jsonl
$PY $M/scripts/r01_queue.py run --owner ex08 --purpose "EX08 G0 diagnosis (GPU0)" --claim gpu --expected-minutes 10 \
  --launched-by "agent, nohup" -- /usr/bin/bash -c "export EX_GPU=0; . $W/env.sh && gpu_free && $C"
echo "EX08 G0DIAG DONE"
