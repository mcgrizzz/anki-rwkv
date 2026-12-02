#!/usr/bin/env bash
# EX03 A2/A3: SM91s2 replay targets for the 944 training users, release recipe definition (residual-inclusive curve
# target, float32, e2s-query, deleted cards neighbour). One process per GPU, disjoint users balanced by review count.
# usage: launch-ex03-export.sh GPU   (resumable: finished users are skipped)
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; X=$W/wt/ex03; SC=$W/wt/scorer-05c20ad5
export EX_GPU=$1; . $W/env.sh
O=$W/cache/kd-replay/sm91s2-big-showtime-ex03-944-neighbour-e2s; RUN=$M/artifacts/full-run/run-8k-20261013/run.json
TEACHER=$W/weights/rwkv-family-2026-11-28/rwkv-big-two-head/rwkv-big-two-head/master.pth
USERS=$($PY - "$RUN" "$X/artifacts/ex/ex03/users-train-sm171.json" "$EX_GPU" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["review_counts"]
u = sorted(json.load(open(sys.argv[2]))["users"], key=lambda x: -c[str(x)])
load, part = [0, 0], [[], []]
for x in u:
    i = load.index(min(load)); part[i].append(x); load[i] += c[str(x)]
print(",".join(map(str, part[int(sys.argv[3])])))
PY
)
[ -n "$USERS" ] || { echo "STOP: empty user list"; exit 1; }
[ -z "$(git -C $SC status --porcelain rwkv scripts expertium)" ] || { echo "STOP: scorer tree has source edits"; exit 1; }
echo "[$(date +%T)] export GPU$EX_GPU: $(echo $USERS | tr , '\n' | wc -l) users, scorer $(git -C $SC rev-parse HEAD), ex03 $(git -C $X rev-parse HEAD)"
$PY $M/scripts/r01_queue.py run --owner ex03 --purpose "EX03 SM91s2 replay export (GPU$EX_GPU)" --claim $EX_CLAIM --expected-minutes 40 --launched-by "agent, nohup" -- \
  /usr/bin/bash -c ". $W/env.sh && gpu_free && cd $SC && env RWKV_DELETED_CARDS=neighbour RWKV_MAIN_CHECKOUT=$M \$PY -X utf8 scripts/sm11_replay_export.py export --out $O --run $RUN --data $M/data/anki-revlogs-10k --inputs e2s-query --teacher $TEACHER --users $USERS --device cuda"
rc=$?
echo "[$(date +%T)] export GPU$EX_GPU exit $rc"
exit $rc
