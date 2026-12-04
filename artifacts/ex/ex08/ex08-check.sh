#!/usr/bin/env bash
# EX08 proofs P1-P6 and P8 (P1-P6 on the CPU; P8's scorer on GPU 0 in a queue ticket).
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; E=$W/wt/ex08/artifacts/ex/ex08
C="cd $W && env SM179_INPUTS=session SM179_TIME_DATA=$M/data/anki-revlogs-10k-id PYTORCH_JIT=0 RWKV_NO_JIT=1 RWKV_HOST_TUNING=skip RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json EX08_SCORER_GPU=0 $M/.venv/bin/python $E/ex08_check.py cpu --base $W/scratch/ex08/rebuilt/master.pth --run $W/wt/ex08-run --stock $W/wt/ex08-stock --users 5944,9348 --data-out $W/scratch/ex08/check --out $E/check-cpu.json"
$M/.venv/bin/python $M/scripts/r01_queue.py run --owner ex08 --purpose "EX08 proofs P1-P8 (P8 scorer on GPU0)" --claim gpu --expected-minutes 20 \
  --launched-by "agent, nohup" -- /usr/bin/bash -c "export EX_GPU=0; . $W/env.sh && gpu_free && export CUDA_VISIBLE_DEVICES= && $C"
echo "EX08 CHECK DONE rc=$?"
