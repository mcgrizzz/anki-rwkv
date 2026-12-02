#!/usr/bin/env bash
# EX03 review check 2: the selected G1 and G2 checkpoints rescored on the 732 set (723 users) exactly as in the screen
# (run tree ed66bdf3, GPU 0, w8+s8, show-time inputs, --dump) but WITHOUT EX03_GATE_DUMP; then ex03_dumpcheck.py
# compares rows and per-review predictions with the screen run (which had EX03_GATE_DUMP=1).
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; RT=$W/wt/ex03-run; E=$W/wt/ex03/artifacts/ex/ex03
export EX_GPU=0; . $W/env.sh
TAG=sm118-e26-dec2ep32k-t91s2; TRACK=E89-F65e-F77a; D=$W/dumps/ex03; COUNTS=$M/artifacts/full-run/run-8k-20261013/run.json
U732=$W/wt/ex01/artifacts/ex/ex01/eval-users-732-fit.json; O=$E/checks/dump-off; mkdir -p $O
[ "$(git -C $RT rev-parse --short HEAD)" = ed66bdf3 ] && [ -z "$(git -C $RT status --porcelain rwkv scripts expertium)" ] || { echo "run tree not at clean ed66bdf3"; exit 1; }
score() {  # NAME FOLDER ARM
  echo "cd $RT && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u EX03_GATE_DUMP EX03_GATES=$3 RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$COUNTS HELDOUT_GPU_MEMORY_FRACTION=0.8 \$PY -X utf8 scripts/small_model_heldout.py --pool 732 --users-file $U732 --model $TAG=expertium:w64:$RT/artifacts/small-model/$2/expertium/$TRACK/master.pth --only $TAG/w8+s8 --inputs e2s-query --split-existing --deleted-cards neighbour --time-limit 21600 --dump $D/dumpoff-$1 --out $O/rows-$1.jsonl > $O/score-$1.log 2>&1"
}
rm -rf $D/dumpoff-G1 $D/dumpoff-G2
CMD=". $W/env.sh && gpu_free && $(score G1 ex03-g1-lr0.0003-lam0.001 G1) && $(score G2 ex03-g2-lr0.0003-lam0.001 G2)"
$PY $M/scripts/r01_queue.py run --owner ex03 --purpose "EX03 review check 2: G1/G2 screen rescored with the gate dump off (GPU0)" --claim $EX_CLAIM --expected-minutes 35 --launched-by "agent, nohup" -- /usr/bin/bash -c "$CMD" || { echo "scoring FAILED"; exit 1; }
$PY $E/ex03_dumpcheck.py --out $O/summary.json
echo "[$(date +%T)] check 2 done"
