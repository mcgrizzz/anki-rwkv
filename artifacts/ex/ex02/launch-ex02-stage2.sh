#!/usr/bin/env bash
# EX02 stage 2 lane for one GPU (design.md "Staging", A1, A2): this GPU's 100 pilot users, one queue ticket per replay.
#   A2 check: a K = 1 reset replay on the GPU's 4 check users with and without EX02_RANK_DIR -> identical rows;
#   coalitions: the 26 kept-stream sets not run in stage 1 (EX02_BYPASS = the complement);
#   reset-period curve: K = 4, 16, 64, 256 x 5 streams, with the rank side output;
#   random deck groups, primary form (grouping only), seeds 0-2; then the secondary form (deck ids too), seeds 0-2.
# usage: launch-ex02-stage2.sh GPU WAIT_FILE   (starts once WAIT_FILE exists: EX03 no longer needs this GPU)
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; X2=$W/wt/ex02; E=$X2/artifacts/ex/ex02; SC=$W/wt/scorer-ex02
G=$1 WAIT=$2; export EX_GPU=$G; . $W/env.sh
O=$E/stage2/gpu$G; C=$E/checks/gpu$G; D=$W/dumps/ex02/stage2; mkdir -p $O $C $D
STREAMS="card_id deck_id note_id preset_id user_id"
log() { echo "[$(date +%T)] GPU$G $*" | tee -a $E/launch-stage2-gpu$G.log; }
until [ -e "$WAIT" ]; do sleep 120; done
log "start: scorer-ex02 $(git -C $SC rev-parse --short HEAD), ex02 $(git -C $X2 rev-parse --short HEAD)"
[ -z "$(git -C $SC status --porcelain rwkv scripts expertium)" ] || { log "BLOCKER: scorer-ex02 tree has source edits"; exit 1; }
ticket() { local name=$1 min=$2; shift 3
  $PY $M/scripts/r01_queue.py run --owner ex02 --purpose "EX02 $name (GPU$G)" --claim $EX_CLAIM --expected-minutes $min --launched-by "agent, ex02 stage 2 lane" -- "$@"; }
SCORE=$X2/scripts/ex02_score.sh
if [ ! -e $C/checkA2-pass ]; then
  U4=$E/users-check-gpu$G.json
  ticket "A2 rank check" 10 -- /usr/bin/bash -c "$SCORE $SC $U4 $C/rows-a2-plain.jsonl EX02_RESET=card_id:1 && $SCORE $SC $U4 $C/rows-a2-rank.jsonl 'EX02_RESET=card_id:1 EX02_RANK_DIR=$D/rank-check-gpu$G'" > $C/checkA2.log 2>&1 \
    || { log "BLOCKER: A2 check scoring failed"; exit 1; }
  $PY $X2/scripts/ex02_check_rows.py --a $C/rows-a2-plain.jsonl --b $C/rows-a2-rank.jsonl --out $C/checkA2.json > /dev/null \
    && [ -n "$(ls $D/rank-check-gpu$G 2>/dev/null)" ] || { log "BLOCKER: A2 check failed (rows differ or no ranks written)"; exit 1; }
  touch $C/checkA2-pass; log "A2 rank check pass"
fi
names=""
for mask in $(seq 0 31); do   # kept set = bits of mask over STREAMS; stage 1 ran 31 (all) and the 5 four-stream sets
  kept=""; byp=""; i=0
  for s in $STREAMS; do if [ $(( (mask >> i) & 1 )) = 1 ]; then kept="$kept,$s"; else byp="$byp,$s"; fi; i=$((i + 1)); done
  n=$(echo "${kept#,}" | tr ',' '\n' | grep -c .)
  [ $n -ge 4 ] && continue
  names="$names keep-$(echo ${kept#,} | tr ',' '+' | sed 's/_id//g; s/^$/none/')=EX02_BYPASS=${byp#,}"
done
for k in 4 16 64 256; do for s in $STREAMS; do names="$names reset$k-$s=EX02_RESET=$s:$k"; done; done
for seed in 0 1 2; do names="$names decks$seed=EX02_DECK_RANDOM=$seed"; done
for seed in 0 1 2; do names="$names decksid$seed=EX02_DECK_RANDOM=$seed@EX02_DECK_IDS=1"; done
for item in $names; do
  name=${item%%=*}; envs=$(echo ${item#*=} | tr '@' ' ')
  [ -e $O/done-$name ] && continue
  case $name in reset*) envs="$envs EX02_RANK_DIR=$D/rank-$name-gpu$G"; rm -rf $D/rank-$name-gpu$G;; esac
  rm -f $O/rows-$name.jsonl; rm -rf $D/$name-gpu$G
  t0=$(date +%s)
  ticket "stage 2 $name" 20 -- $SCORE $SC $E/users-gpu$G.json $O/rows-$name.jsonl "$envs" $D/$name-gpu$G > $O/$name.log 2>&1 \
    || { log "BLOCKER: replay $name failed ($O/$name.log)"; exit 1; }
  n=$(grep -c curve_log_loss $O/rows-$name.jsonl); touch $O/done-$name; log "$name: $n users, $(( $(date +%s) - t0 )) s"
done
log "stage 2 done"
