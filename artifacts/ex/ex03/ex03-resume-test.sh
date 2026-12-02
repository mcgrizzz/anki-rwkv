#!/usr/bin/env bash
# EX03 review: resume both selected runs from their users-00900 snapshot with the real trainer (scratch copies), GPU 1.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; E=/mnt/bulk/ML/anki-rwkv-work/wt/ex03/artifacts/ex/ex03; RT=/mnt/bulk/ML/anki-rwkv-work/wt/ex03-run
export EX_GPU=1; . $W/env.sh
for a in g1:G1 g2:G2; do d=ex03-review-resume-${a%%:*}; arm=${a##*:}
  $PY $W/anki-rwkv/scripts/r01_queue.py run --owner ex03 --purpose "EX03 review: trainer resume test $arm from users-00900 (GPU1)" --claim $EX_CLAIM --expected-minutes 10 --launched-by "agent, nohup" -- /usr/bin/bash -c ". $W/env.sh && gpu_free && cd $RT && RWKV_DELETED_CARDS=neighbour EX03_GATES=$arm \$PY -X utf8 $E/ex03_run.py run --out artifacts/small-model/$d" > $E/checks/resume-$arm.log 2>&1
  echo "[$(date +%T)] $arm exit $?"
done
