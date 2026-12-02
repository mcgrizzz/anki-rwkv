#!/usr/bin/env bash
# EX03 identity and gradient proofs, training path (design "Identity and gradient proofs", A1), on GPU 0.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; RT=$W/wt/ex03-run; STOCK=$W/wt/scorer-05c20ad5; E=$W/wt/ex03/artifacts/ex/ex03
export EX_GPU=0; . $W/env.sh
O=$E/checks/proofs; mkdir -p $O
F=$RT/artifacts/small-model/ex03-g1-lr0.003-lam0
REL=$W/weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth
U=8632,6115
$PY $W/anki-rwkv/scripts/r01_queue.py run --owner ex03 --purpose "EX03 training-path proofs (GPU0)" --claim $EX_CLAIM --expected-minutes 20 --launched-by "agent, nohup" -- /usr/bin/bash -c "
set -e
. $W/env.sh && gpu_free && export RWKV_DELETED_CARDS=neighbour
echo '[P1] flag off vs stock: stock tree'
env -u EX03_GATES \$PY -X utf8 $E/ex03_updates.py --tree $STOCK --folder $F --master $REL --users $U --optimizer stock --out $O/p1-stock.json
echo '[P1] flag off vs stock: ex03-run tree, EX03_GATES unset'
env -u EX03_GATES \$PY -X utf8 $E/ex03_updates.py --tree $RT --folder $F --master $REL --users $U --optimizer stock --out $O/p1-off.json
for arm in G1 G2; do
  echo \"[P2/P3] gates at zero, \$arm (JIT, trainer path)\"
  EX03_GATES=\$arm \$PY -X utf8 $E/ex03_updates.py --tree $RT --folder $F --master $RT/artifacts/small-model/ex03-start/\$arm/master.pth --users $U --optimizer gates --out $O/p2-\$arm.json
  echo \"[P3] per layer step gate gradients, \$arm (eager)\"
  EX03_GATES=\$arm RWKV_NO_JIT=1 \$PY -X utf8 $E/ex03_updates.py --tree $RT --folder $F --master $RT/artifacts/small-model/ex03-start/\$arm/master.pth --users $U --optimizer gates --steps 1 --per-step --out $O/p3-\$arm.json
done
"
echo "[$(date +%T)] proofs exit $?"
