#!/usr/bin/env bash
# EX03 review check 1, part B: the scorer pipeline itself (small_model_heldout.py, fp32 variant, show-time e2s-query
# inputs, --dump) on part A's users, for A0, G1 and G2 (GPU 1); then ex03_path_check_b.py compares its per-review
# predictions with part A's full-history forward (trainer-built inputs, CPU float32).
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; RT=$W/wt/ex03-run; E=$W/wt/ex03/artifacts/ex/ex03
export EX_GPU=1; . $W/env.sh
TAG=sm118-e26-dec2ep32k-t91s2; TRACK=E89-F65e-F77a; D=$W/dumps/ex03/pathcheck-seed1; O=$E/checks/path-check
COUNTS=$M/artifacts/full-run/run-8k-20261013/run.json; U=$O/users.json; mkdir -p $O $D
echo '{"users": [1174, 3416, 1505]}' > $U
REL=$W/weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth
score() {  # NAME MASTER [ARM]
  echo "cd $RT && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u EX03_GATE_DUMP ${3:+EX03_GATES=$3} RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$COUNTS HELDOUT_GPU_MEMORY_FRACTION=0.8 \$PY -X utf8 scripts/small_model_heldout.py --pool 732 --users-file $U --model $TAG=expertium:w64:$2 --variants fp32 --only $TAG/fp32 --inputs e2s-query --split-existing --deleted-cards neighbour --seed-offset 1 --dump $D/$1 --out $O/scorer-seed1-rows-$1.jsonl > $O/scorer-seed1-$1.log 2>&1"
}
rm -rf $D/A0 $D/G1 $D/G2
CMD=". $W/env.sh && gpu_free && $(score A0 $REL) && $(score G1 $RT/artifacts/small-model/ex03-g1-lr0.0003-lam0.001/expertium/$TRACK/master.pth G1) && $(score G2 $RT/artifacts/small-model/ex03-g2-lr0.0003-lam0.001/expertium/$TRACK/master.pth G2)"
$PY $M/scripts/r01_queue.py run --owner ex03 --purpose "EX03 review check 1B control: scorer fp32 seed-offset 1 on 3 path-check users (GPU1)" --claim $EX_CLAIM --expected-minutes 10 --launched-by "agent, nohup" -- /usr/bin/bash -c "$CMD" || { echo "scoring FAILED"; exit 1; }
echo "[$(date +%T)] part B seed-offset-1 control done"
