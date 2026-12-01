#!/usr/bin/env bash
# EX02 lane for one GPU (design.md + amendment A1): waits for EX01's last GPU phase on this card, then
#   checks: fixture (A-D) on this GPU; E unlimited K and no-variable runs == the unmodified scorer (4 users); F bypass smoke;
#   stage 1: C0, bypass x5, reset-each (K=1) x5 for this GPU's 100 pilot users, one queue ticket per replay.
# usage: launch-ex02-stage1.sh GPU
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; X2=$W/wt/ex02; E=$X2/artifacts/ex/ex02; SC=$W/wt/scorer-ex02; S0=$W/wt/scorer-05c20ad5
G=$1; export EX_GPU=$G; . $W/env.sh
WAITFOR=$([ "$G" = 0 ] && echo tiny || echo big)
P=$W/weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth; TAG=sm118-e26-dec2ep32k-t91s2
O=$E/stage1/gpu$G; C=$E/checks/gpu$G; D=$W/dumps/ex02/stage1; mkdir -p $O $C $D
STREAMS="card_id deck_id note_id preset_id user_id"
log() { echo "[$(date +%T)] GPU$G $*" | tee -a $E/launch-gpu$G.log; }
while [ ! -e $W/wt/ex01/artifacts/ex/ex01/fit/.gpu-done-$WAITFOR ]; do sleep 60; done
log "start: scorer-ex02 $(git -C $SC rev-parse --short HEAD), unmodified scorer $(git -C $S0 rev-parse --short HEAD), ex02 $(git -C $X2 rev-parse --short HEAD)"
[ -z "$(git -C $SC status --porcelain rwkv scripts expertium)" ] || { log "BLOCKER: scorer-ex02 tree has source edits"; exit 1; }
ticket() {  # ticket NAME MINUTES -- CMD...
  local name=$1 min=$2; shift 3
  $PY $M/scripts/r01_queue.py run --owner ex02 --purpose "EX02 $name (GPU$G)" --claim $EX_CLAIM --expected-minutes $min --launched-by "agent, ex02 lane" -- "$@"
}
SCORE=$X2/scripts/ex02_score.sh
if [ ! -e $C/checks-pass ]; then
  FU=$($PY -c "import json; print(json.load(open('$E/users-gpu$G.json'))['users'][0])")
  FU=$($PY -c "
import json; c=json.load(open('$M/artifacts/full-run/run-8k-20261013/run.json'))['review_counts']; u=json.load(open('$E/users-gpu$G.json'))['users']; print(min(u, key=lambda x: c[str(x)]))")
  ticket fixture 20 -- /usr/bin/bash -c ". $W/env.sh && cd $X2 && RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json \$PY scripts/ex02_fixture.py --tree $SC --checkpoint $P --users $FU --device cuda --out $C/fixture.json" > $C/fixture.log 2>&1 \
    || { log "BLOCKER: fixture failed (checks/gpu$G/fixture.log)"; exit 1; }
  log "fixture: $(grep -E 'ALL PASS|SOME' $C/fixture.log)"
  U4=$E/users-check-gpu$G.json; rm -f $C/rows-*.jsonl
  ticket "check E/F" 30 -- /usr/bin/bash -c "$SCORE $S0 $U4 $C/rows-unmodified.jsonl '' && $SCORE $SC $U4 $C/rows-novar.jsonl '' \
    && for s in $STREAMS; do $SCORE $SC $U4 $C/rows-reset-inf-\$s.jsonl EX02_RESET=\$s:1000000000 || exit 1; done \
    && for s in $STREAMS; do $SCORE $SC $U4 $C/rows-bypass-\$s.jsonl EX02_BYPASS=\$s || exit 1; done" > $C/checkEF.log 2>&1 \
    || { log "BLOCKER: check E/F scoring failed (checks/gpu$G/checkEF.log)"; exit 1; }
  ok=1
  for r in novar $(for s in $STREAMS; do echo reset-inf-$s; done); do
    $PY $X2/scripts/ex02_check_rows.py --a $C/rows-unmodified.jsonl --b $C/rows-$r.jsonl --out $C/checkE-$r.json > /dev/null || { ok=0; log "check E FAIL: $r"; }
  done
  $PY - <<PY || ok=0
import json, sys
def rows(f): return {json.loads(l)["user_id"]: json.loads(l) for l in open(f) if "curve_log_loss" in l}
base = rows("$C/rows-unmodified.jsonl"); res = {}
for s in "$STREAMS".split():
    r = rows(f"$C/rows-bypass-{s}.jsonl")
    res[s] = {"users": len(r), "complete": set(r) == set(base), "changed": sum(abs(r[u]["curve_log_loss"] - base[u]["curve_log_loss"]) > 1e-9 for u in r if u in base)}
ok = all(v["complete"] and v["changed"] > 0 for v in res.values())
json.dump({"check": "EX02 check F: bypass smoke", "streams": res, "pass": ok}, open("$C/checkF.json", "w"), indent=1)
print("check F", res); sys.exit(0 if ok else 1)
PY
  [ $ok = 1 ] || { log "BLOCKER: check E or F failed (checks/gpu$G)"; exit 1; }
  touch $C/checks-pass; log "checks fixture/E/F pass"
fi
for name in c0 $(for s in $STREAMS; do echo bypass-$s; done) $(for s in $STREAMS; do echo reset1-$s; done); do
  [ -e $O/done-$name ] && continue
  case $name in c0) envs="";; bypass-*) envs="EX02_BYPASS=${name#bypass-}";; reset1-*) envs="EX02_RESET=${name#reset1-}:1";; esac
  rm -f $O/rows-$name.jsonl; rm -rf $D/$name-gpu$G
  t0=$(date +%s)
  ticket "stage 1 $name" 20 -- $SCORE $SC $E/users-gpu$G.json $O/rows-$name.jsonl "$envs" $D/$name-gpu$G > $O/$name.log 2>&1 \
    || { log "BLOCKER: replay $name failed ($O/$name.log)"; exit 1; }
  n=$(grep -c curve_log_loss $O/rows-$name.jsonl); touch $O/done-$name; log "$name: $n users, $(( $(date +%s) - t0 )) s"
done
log "stage 1 done"
