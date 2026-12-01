#!/usr/bin/env bash
# EX02: one scorer run of the release Small model (w8+s8, show-time inputs, deleted cards neighbour) on the GPU in EX_GPU.
# usage: ex02_score.sh TREE USERS_FILE OUT_ROWS "ENV ASSIGNMENTS" [DUMP_DIR]
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv
TREE=$1 USERS=$2 OUT=$3 ENVS=$4 DUMP=${5:-}
. $W/env.sh; gpu_free || exit 1
P=$W/weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth; TAG=sm118-e26-dec2ep32k-t91s2
cd $TREE
exec env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u EX02_RESET -u EX02_BYPASS -u EX02_DECK_RANDOM -u EX02_DECK_IDS -u EX01_DUMP_CURVE \
  RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json HELDOUT_GPU_MEMORY_FRACTION=0.8 $ENVS \
  $PY -X utf8 $TREE/scripts/small_model_heldout.py --pool 732 --users-file $USERS --model $TAG=expertium:w64:$P --only $TAG/w8+s8 \
  --inputs e2s-query --time-limit 21600 --split-existing --deleted-cards neighbour ${DUMP:+--dump $DUMP} --out $OUT
