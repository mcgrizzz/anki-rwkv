#!/usr/bin/env bash
# EX03 scoring-path proofs (design "Identity and gradient proofs" 1-2, A1) and trainer smoke runs, on GPU 0:
# the 8 Small check users (EX01's users-check-small.json), w8+s8, show-time inputs, scored by
#   stock  the stock scorer tree (local-scorer-05c20ad5), release master.pth
#   off    the EX03 run tree, EX03_GATES unset, release master.pth
#   G1/G2  the EX03 run tree, EX03_GATES=G1/G2, the zero-gate start checkpoints
# then the real trainer's smoke (2 users x 512 reviews) of one folder per arm through ex03_run.py.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; RT=$W/wt/ex03-run; STOCK=$W/wt/scorer-05c20ad5; E=$W/wt/ex03/artifacts/ex/ex03
export EX_GPU=0; . $W/env.sh
O=$E/checks/score-proofs; mkdir -p $O
REL=$W/weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth
U=$W/wt/ex01/artifacts/ex/ex01/users-check-small.json
TAG=sm118-e26-dec2ep32k-t91s2
score() {  # score NAME TREE MASTER [GATES]
  echo "cd $2 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS ${4:+EX03_GATES=$4} RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json HELDOUT_GPU_MEMORY_FRACTION=0.8 \$PY -X utf8 scripts/small_model_heldout.py --pool 732 --users-file $U --model $TAG=expertium:w64:$3 --only $TAG/w8+s8 --inputs e2s-query --split-existing --deleted-cards neighbour --out $O/rows-$1.jsonl > $O/score-$1.log 2>&1"
}
rm -f $O/rows-*.jsonl
CMD=". $W/env.sh && gpu_free && $(score stock $STOCK $REL) && $(score off $RT $REL) && $(score G1 $RT $RT/artifacts/small-model/ex03-start/G1/master.pth G1) && $(score G2 $RT $RT/artifacts/small-model/ex03-start/G2/master.pth G2)"
CMD="$CMD && cd $RT && for f in ex03-g1-lr0.003-lam0.001:G1 ex03-g2-lr0.003-lam0.001:G2; do d=\${f%%:*}; a=\${f##*:}; RWKV_DELETED_CARDS=neighbour EX03_GATES=\$a \$PY -X utf8 $E/ex03_run.py smoke --out artifacts/small-model/\$d > $O/smoke-\$a.log 2>&1 || exit 1; done"
$PY $M/scripts/r01_queue.py run --owner ex03 --purpose "EX03 scoring-path proofs + trainer smoke (GPU0)" --claim $EX_CLAIM --expected-minutes 20 --launched-by "agent, nohup" -- /usr/bin/bash -c "$CMD"
echo "[$(date +%T)] score proofs exit $?"
