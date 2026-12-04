#!/usr/bin/env bash
# fork-run.sh BIN TEST OUT [adapter side file] [extra env...]: one ignored EX08 harness test, single-threaded harness
set -u
BIN=$1; TEST=$2; OUT=$3; AD=${4:-}; shift 4 2>/dev/null || shift $#
W=/mnt/bulk/ML/anki-rwkv-work
mkdir -p $OUT
cd $W/fork/wt-ex08/rslib
if [ -n "$AD" ]; then export EX08_ADAPTER=$AD EX08_ADAPTER_TRUNK=$EX08_WEIGHTS; else unset EX08_ADAPTER EX08_ADAPTER_TRUNK; fi
EX08_OUT=$OUT nice -n 5 $BIN --ignored --exact rwkv::ex08_bench::$TEST --test-threads 1 > $OUT/test.log 2>&1
echo "exit $?" >> $OUT/test.log
