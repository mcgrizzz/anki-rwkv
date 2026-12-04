#!/usr/bin/env bash
cd /mnt/bulk/ML/anki-rwkv-work/fork/wt-ex08-base || exit 1
export PATH=$HOME/.cargo/bin:$PATH PROTOC=$HOME/tools/protoc-31.1/bin/protoc CARGO_TARGET_DIR=/mnt/bulk/ML/anki-rwkv-work/fork/target-ex08-base
echo "[$(date +%T)] build at $(git rev-parse --short HEAD) dirty $(git status --porcelain | wc -l)"
nice -n 10 cargo test -p anki --lib --release -j 8 --no-run 2>&1 | grep -E "^(error|warning: unused)|^\s+-->|Finished|Executable|error\[" | head -80
echo "[$(date +%T)] build exit ${PIPESTATUS[0]}"
