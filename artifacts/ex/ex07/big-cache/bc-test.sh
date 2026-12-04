#!/usr/bin/env bash
# Big cache cleanup: build + run the fork RWKV unit tests in a given worktree with its own target dir.
# usage: bc-test.sh WORKTREE TARGET LABEL [extra cargo test args]
set -u
W=/mnt/bulk/ML/anki-rwkv-work
cd "$1" || exit 1
export PATH=$HOME/.cargo/bin:$PATH PROTOC=$HOME/tools/protoc-31.1/bin/protoc CARGO_TARGET_DIR=$2
L=$3; shift 3
echo "[$(date +%T)] $L at $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) dirty"
nice -n 10 cargo test -p anki --lib --release -j 12 rwkv:: "$@" 2>&1 | tail -n 600
echo "[$(date +%T)] $L exit ${PIPESTATUS[0]}"
