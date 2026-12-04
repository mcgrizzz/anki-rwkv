#!/usr/bin/env bash
W=/mnt/bulk/ML/anki-rwkv-work; S=$W/scratch/ex08/fork
BR=$W/fork/target-ex08/release/deps/anki-3e5d4a79a796173f; BA=$W/fork/target-ex08-base/release/deps/anki-3e5d4a79a796173f
export RAYON_NUM_THREADS=8 EX08_PRECISION=compact_lowrank EX08_NO_DUMP=1
run() { # user rep config
  export EX08_ROWS=$S/rows-$1.json
  case $3 in
    pristine) export EX08_WEIGHTS=$S/base/weights.f32.bin; $W/scratch/ex08/fork-run.sh $BA rwkv_ex08_replay $S/cost/$1-$3-r$2 "";;
    af|at) export EX08_WEIGHTS=$S/p8-$3/weights.f32.bin; $W/scratch/ex08/fork-run.sh $BR rwkv_ex08_replay $S/cost/$1-$3-r$2 $S/p8-$3/ex08_adapter.f32.bin;;
  esac
}
for r in 1 2 3 4 5; do for c in pristine af at; do run 9394 $r $c; done; done
for r in 1 2; do for c in pristine af at; do run 8820 $r $c; done; done
echo "COST DONE $(uptime)"
