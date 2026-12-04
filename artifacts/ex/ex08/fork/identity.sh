#!/usr/bin/env bash
W=/mnt/bulk/ML/anki-rwkv-work; S=$W/scratch/ex08/fork
BR=$W/fork/target-ex08/release/deps/anki-3e5d4a79a796173f; BA=$W/fork/target-ex08-base/release/deps/anki-3e5d4a79a796173f
export RAYON_NUM_THREADS=8 EX08_WEIGHTS=$S/base/weights.f32.bin EX08_PRECISION=compact_lowrank
for u in 9793 9394; do
  export EX08_ROWS=$S/rows-$u.json
  $W/scratch/ex08/fork-run.sh $BA rwkv_ex08_replay $S/id/$u-pristine ""
  $W/scratch/ex08/fork-run.sh $BR rwkv_ex08_replay $S/id/$u-none ""
  $W/scratch/ex08/fork-run.sh $BR rwkv_ex08_replay $S/id/$u-af0 $S/af-init/ex08_adapter.f32.bin
  $W/scratch/ex08/fork-run.sh $BR rwkv_ex08_replay $S/id/$u-at0 $S/at-init/ex08_adapter.f32.bin
done
echo IDENTITY DONE
