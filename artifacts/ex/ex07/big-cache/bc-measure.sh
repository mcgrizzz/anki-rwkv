#!/usr/bin/env bash
# Big cache cleanup: release vs branch replay identity, cross-build cache compatibility, fork-path measurements.
# rel = bc-release-measure (595ad7fb6 + EX01 harness + EX07 measurement + compat check)
# br  = bc-branch-measure  (78b028ec9 big-curve-cache + the same three test-only commits)
set -u
W=/mnt/bulk/ML/anki-rwkv-work; F=$W/fork; P=$W/weights/rwkv-family-2026-11-28; O=$W/scratch/big-cache
export PATH=$HOME/.cargo/bin:$PATH PROTOC=$HOME/tools/protoc-31.1/bin/protoc RAYON_NUM_THREADS=16
declare -A BIN
for side in rel meas; do
  cd $F/wt-bc-$side
  BIN[$side]=$(CARGO_TARGET_DIR=$F/target-bc-$side nice cargo test -p anki --lib --release -j 12 --no-run 2>&1 | tee $O-build-$side.log | grep -o "/[^ )]*deps/anki-[0-9a-f]*" | tail -1)
  echo "[$(date +%T)] built $side at $(git rev-parse --short HEAD): ${BIN[$side]}"
  [ -x "${BIN[$side]}" ] || { echo "BUILD FAILED $side"; exit 1; }
done
run() {  # side model user test outdir [extra env...]
  local side=$1 m=$2 u=$3 t=$4 out=$5; shift 5
  # the test binary's primary engine is Small (it also loads Tiny); Big runs in the alternate engine's copy of the test
  [ $m = big ] && t=${t/rwkv::/rwkv::alternate::}
  mkdir -p $out
  env ANKI_RWKV_TS_INPUT=$W/scratch/fork-rows/$u.json ANKI_RWKV_TS_WEIGHTS=$P/rwkv-$m-two-head/rwkv-$m-two-head/weights.f32.bin \
    ANKI_RWKV_TS_OUTPUT=$out "$@" nice ${BIN[$side]} $t --ignored --exact --test-threads=1 > $out/test.log 2>&1
  local rc=$?; echo "[$(date +%T)] $side $m $u $t exit $rc $(grep -o "test result.*passed" $out/test.log) $(grep -o "finished in .*" $out/test.log)"
}
if [ -z "${SKIP_REPLAY:-}" ]; then
for side in rel meas; do
  for spec in small:9793:live,bulk small:9394:live,bulk small:8820:live,bulk tiny:9793:live,bulk tiny:9394:live,bulk tiny:8820:live,bulk big:1273:live,bulk big:1603:live,bulk big:912:live,bulk big:4441:bulk; do
    IFS=: read m u paths <<< "$spec"
    rm -rf $O/replay/$side/$m-$u
    run $side $m $u rwkv::time_scale_bench::rwkv_time_scale_replay_off $O/replay/$side/$m-$u ANKI_RWKV_TS_PATHS=$paths
  done
done
fi
if [ -z "${SKIP_COMPAT:-}" ]; then
for side in rel meas; do
  for spec in big:1273 big:1603 big:912 small:9793 tiny:9793; do
    IFS=: read m u <<< "$spec"; rm -rf $O/compat/write-$side/$m-$u
    run $side $m $u rwkv::cache_compat_bench::rwkv_cache_compat_write $O/compat/write-$side/$m-$u
  done
done
for reader in rel meas; do for writer in rel meas; do
  for spec in big:1273 big:1603 big:912 small:9793 tiny:9793; do
    IFS=: read m u <<< "$spec"; rm -rf $O/compat/read-$reader-from-$writer/$m-$u
    run $reader $m $u rwkv::cache_compat_bench::rwkv_cache_compat_read $O/compat/read-$reader-from-$writer/$m-$u ANKI_RWKV_CC_STORE=$O/compat/write-$writer/$m-$u/store.sqlite
  done
done; done
fi
if [ -z "${SKIP_MEASURE:-}" ]; then
# interleave sides per repetition so drift affects both equally
for spec in 1273:1:3 1603:1:3 912:1:2 4441:0:2; do
  IFS=: read u live reps <<< "$spec"
  for r in $(seq 1 $reps); do for side in rel meas; do
    rm -rf $O/measure/$side/big-$u/run$r
    run $side big $u rwkv::curve_path_bench::rwkv_curve_path_measure $O/measure/$side/big-$u/run$r ANKI_RWKV_CP_LIVE=$live
  done; done
done
fi
echo "BC MEASURE DONE"
