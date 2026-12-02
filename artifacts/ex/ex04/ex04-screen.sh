#!/usr/bin/env bash
# EX04 screen and confirmation (artifacts/ex/ex04/design.md "Evaluation and go rule"), GPU 0 for every scoring:
#   waits for the frozen selection (selection.json committed by ex04-val.sh);
#   screen: A0 and the selected G1 configuration on the 732 set (w8+s8, show-time inputs, per-review dumps, gate dump);
#   confirmation: the held-out 765 users (pool 1500), A0 and the selected configuration if its screen is a go; nothing refitted.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; RT=$W/wt/ex04-run; E=$W/wt/ex04/artifacts/ex/ex04
export EX_GPU=0; . $W/env.sh
REL=$W/weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth
TAG=sm118-e26-dec2ep32k-t91s2; TRACK=E89-F65e-F77a; D=$W/dumps/ex04; DATA=$M/data/anki-revlogs-10k
COUNTS=$M/artifacts/full-run/run-8k-20261013/run.json
U732=$W/wt/ex01/artifacts/ex/ex01/eval-users-732-fit.json; UHO=$W/wt/ex01/artifacts/ex/ex01/users-heldout-small-tiny.json
log() { echo "[$(date +%T)] $*"; }
until [ -e $E/selection.json ] && git -C $W/wt/ex04 log --format=%s -1 -- artifacts/ex/ex04/selection.json | grep -q "frozen selection"; do sleep 120; done
log "selection frozen at $(git -C $W/wt/ex04 log --format=%h -1 -- artifacts/ex/ex04/selection.json); run tree $(git -C $RT rev-parse --short HEAD)"
score() {  # score SET NAME MASTER GATES POOL USERS
  echo "cd $RT && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u EX04_LOSS -u EX03_GATE_DUMP ${4:+EX03_GATES=$4 EX03_GATE_DUMP=1} RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$COUNTS HELDOUT_GPU_MEMORY_FRACTION=0.8 \$PY -X utf8 scripts/small_model_heldout.py --pool $5 --users-file $6 --model $TAG=expertium:w64:$3 --only $TAG/w8+s8 --inputs e2s-query --split-existing --deleted-cards neighbour --time-limit 21600 --dump $D/$1-$2 --out $E/$1/rows-$2.jsonl > $E/$1/score-$2.log 2>&1"
}
arms() { python3 -c "
import json; s=json.load(open('$E/selection.json'))['selected']
for arm, v in s.items():
    if v['status'] == 'selected': print(arm, v['folder'])"; }
mkdir -p $E/screen $E/confirmation
CMD=". $W/env.sh && gpu_free && $(score screen A0 $REL '' 732 $U732)"
while read arm folder; do CMD="$CMD && $(score screen $arm $RT/artifacts/small-model/$folder/expertium/$TRACK/master.pth $arm 732 $U732)"; done < <(arms)
$PY $M/scripts/r01_queue.py run --owner ex04 --purpose "EX04 732 screen, A0 + selected G1 (GPU0)" --claim $EX_CLAIM --expected-minutes 35 --launched-by "agent, nohup" -- /usr/bin/bash -c "$CMD" || { log "screen scoring FAILED"; exit 1; }
PASS=""
while read arm folder; do
  $PY $E/ex04_report.py --a0 $D/screen-A0 --arm $D/screen-$arm --name $arm --stage screen --data $DATA --counts $COUNTS --out $E/screen/report-$arm.json
  $PY $E/ex04_gates_report.py --dump $D/screen-$arm --data $DATA --out $E/screen/gates-$arm.json > /dev/null
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$E/screen/report-$arm.json'))['go'] else 1)" && PASS="$PASS $arm"
done < <(arms)
cd $W/wt/ex04 && git add -f artifacts/ex/ex04/screen && git commit -q -m "EX04 screen (732 set): A0 and the selected G1; go:${PASS:- none}" && git push -q origin ex04 2>&1 | grep -v "^remote:" | tail -1
log "screen done; go:${PASS:- none}"
if [ -n "$PASS" ]; then
  CMD=". $W/env.sh && gpu_free && $(score confirmation A0 $REL '' 1500 $UHO)"
  while read arm folder; do
    case " $PASS " in *" $arm "*) CMD="$CMD && $(score confirmation $arm $RT/artifacts/small-model/$folder/expertium/$TRACK/master.pth $arm 1500 $UHO)";; esac
  done < <(arms)
  $PY $M/scripts/r01_queue.py run --owner ex04 --purpose "EX04 confirmation (held-out 765), A0 + selected G1 (GPU0)" --claim $EX_CLAIM --expected-minutes 80 --launched-by "agent, nohup" -- /usr/bin/bash -c "$CMD" || { log "confirmation scoring FAILED"; exit 1; }
  for arm in $PASS; do
    $PY $E/ex04_report.py --a0 $D/confirmation-A0 --arm $D/confirmation-$arm --name $arm --stage confirmation --data $DATA --counts $COUNTS --out $E/confirmation/report-$arm.json
    $PY $E/ex04_gates_report.py --dump $D/confirmation-$arm --data $DATA --out $E/confirmation/gates-$arm.json > /dev/null
  done
  cd $W/wt/ex04 && git add -f artifacts/ex/ex04/confirmation && git commit -q -m "EX04 confirmation (held-out 765): A0 and the selected G1" && git push -q origin ex04 2>&1 | grep -v "^remote:" | tail -1
fi
log "EX04 screen/confirmation done"
