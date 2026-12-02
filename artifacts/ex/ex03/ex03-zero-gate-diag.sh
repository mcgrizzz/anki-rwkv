#!/usr/bin/env bash
# EX03 review diagnostic: matched zero-gate vs selected-gate training loss, forward only (ex03_zero_gate_diag.py), GPU 1.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; E=/mnt/bulk/ML/anki-rwkv-work/wt/ex03/artifacts/ex/ex03
export EX_GPU=1; . $W/env.sh
$PY $W/anki-rwkv/scripts/r01_queue.py run --owner ex03 --purpose "EX03 review: zero-gate training-loss diagnostic, forward only (GPU1)" --claim $EX_CLAIM --expected-minutes 40 --launched-by "agent, nohup" -- /usr/bin/bash -c ". $W/env.sh && gpu_free && $PY -X utf8 $E/ex03_zero_gate_diag.py --out $E/checks/zero-gate-diag-v2"
echo "[$(date +%T)] diagnostic exit $?"
