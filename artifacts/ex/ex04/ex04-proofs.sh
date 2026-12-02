#!/usr/bin/env bash
# EX04 proofs P1-P4 (design "Identity, objective and gradient proofs"), training path and scoring path, GPU 0.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; RT=$W/wt/ex04-run; STOCK=$W/wt/scorer-05c20ad5; E=$W/wt/ex04/artifacts/ex/ex04
export EX_GPU=0; . $W/env.sh
O=$E/checks/proofs; mkdir -p $O
F=$RT/artifacts/small-model/ex04-g1-lr0.003-lam0
REL=$W/weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth
START=$RT/artifacts/small-model/ex04-start/G1/master.pth
U=8632,6115; H="\$PY -X utf8 $E/ex04_updates.py --folder $F --users $U"
TAG=sm118-e26-dec2ep32k-t91s2; CHK=$W/wt/ex01/artifacts/ex/ex01/users-check-small.json
$PY $M/scripts/r01_queue.py run --owner ex04 --purpose "EX04 proofs P1-P4 (GPU0)" --claim $EX_CLAIM --expected-minutes 20 --launched-by "agent, nohup" -- /usr/bin/bash -c "
set -e
. $W/env.sh && gpu_free && export RWKV_DELETED_CARDS=neighbour
echo '[P1] flag off = stock, training path'
env -u EX03_GATES -u EX04_LOSS $H --tree $STOCK --master $REL --optimizer stock --out $O/p1-stock.json
env -u EX03_GATES -u EX04_LOSS $H --tree $RT --master $REL --optimizer stock --out $O/p1-off.json
echo '[P2/P3] EX04 loss, runner hook (dropout off), seed offsets 0 and 1; explicit eval; train mode (dropout on) offsets 0 and 1'
export EX03_GATES=G1 EX04_LOSS=binary_instant
$H --tree $RT --master $START --optimizer gates --runner-hooks 0 --seed-offset 0 --out $O/p23-hook-s0.json
$H --tree $RT --master $START --optimizer gates --runner-hooks 0 --seed-offset 1 --out $O/p23-hook-s1.json
$H --tree $RT --master $START --optimizer gates --force-eval --seed-offset 1 --out $O/p3-eval-s1.json
$H --tree $RT --master $START --optimizer gates --seed-offset 0 --out $O/p3-train-s0.json
$H --tree $RT --master $START --optimizer gates --seed-offset 1 --out $O/p3-train-s1.json
echo '[P4] per layer step gate gradients at step 0 (eager), runner hook'
RWKV_NO_JIT=1 $H --tree $RT --master $START --optimizer gates --runner-hooks 0 --steps 1 --per-step --out $O/p4-per-step.json
echo '[P1 scoring] EX04 run tree, every EX variable unset, release model, 8 check users'
cd $RT && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u EX03_GATES -u EX04_LOSS -u EX03_GATE_DUMP RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json HELDOUT_GPU_MEMORY_FRACTION=0.8 \$PY -X utf8 scripts/small_model_heldout.py --pool 732 --users-file $CHK --model $TAG=expertium:w64:$REL --only $TAG/w8+s8 --inputs e2s-query --split-existing --deleted-cards neighbour --out $O/rows-off.jsonl > $O/score-off.log 2>&1
"
echo "[$(date +%T)] proofs exit $?"
python3 $E/ex04_proofs_check.py
