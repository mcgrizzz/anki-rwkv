#!/usr/bin/env bash
# EX08 trained parity, per arm as its training finishes (fin first, then ctl, then tap)
W=/mnt/bulk/ML/anki-rwkv-work; S=$W/scratch/ex08/fork; F=$W/wt/ex08/artifacts/ex/ex08/fork; M=$W/anki-rwkv; PY=$M/.venv/bin/python
TR=$W/scratch/ex08/train; BR=$W/fork/target-ex08/release/deps/anki-3e5d4a79a796173f
V=$W/fork/wt-ex08/rslib/src/rwkv/testdata/sm195th-vectors.json.gz; SPEC=$W/scratch/ex08/pkg/architecture.json
mkdir -p $S/parity
for arm in fin ctl tap; do
  until [ -e $TR/ex08-$arm/result.json ]; do sleep 120; done
  echo "[$(date +%T)] $arm"
  CUDA_VISIBLE_DEVICES= $PY $F/ex08_export.py $TR/ex08-$arm/master.pth $S/trained-$arm
  AD=""; [ -e $S/trained-$arm/ex08_adapter.f32.bin ] && AD=$S/trained-$arm/ex08_adapter.f32.bin
  export EX08_VECTORS=$V EX08_WEIGHTS=$S/trained-$arm/weights.f32.bin RAYON_NUM_THREADS=8
  $W/scratch/ex08/fork-run.sh $BR rwkv_ex08_vectors $S/vec-trained-$arm "$AD"
  OMP_NUM_THREADS=2 nice -n 10 $PY $F/ex08_ref.py fixture --trunk $S/trained-$arm/weights.f32.bin ${AD:+--adapter $AD} --spec $SPEC \
    --vectors $V --fork $S/vec-trained-$arm/vectors.json --out $S/parity/fixture-$arm.json
  for u in 9793 9394; do
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 SM179_INPUTS=session SM179_TIME_DATA=$M/data/anki-revlogs-10k-id PYTORCH_JIT=0 RWKV_NO_JIT=1 \
      RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json nice -n 10 \
      $PY $F/ex08_ref.py torch --master $TR/ex08-$arm/master.pth --spec $SPEC --user $u --max-reviews 1500 --run $W/wt/ex08-run \
      --out $S/parity/torch-$arm-$u.json
  done
done
echo "PARITY DONE"
