#!/usr/bin/env bash
# EX08 GPU launcher (artifacts/ex/ex08/design.md sections 2, 6, 7). GPUs 0 and 1 only, each ticket behind gpu_free.
#   0. preconditions: CPU proofs P1-P8 (check-cpu.json, check-p7.json) pass
#   1. smoke (GPU 0): G0 rebuilt base vs SM195's committed th-ctl rows; G1 AF / AT at init = base rows; G2 training
#      memory and speed of each arm on the longest gate user (6810) at 40,960 reviews
#   2. trainings + screen scoring, two lanes: GPU 0 = C1 then AT; GPU 1 = AF then the scorings
#   3. report (ex08_report.py) and commits
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; RT=$W/wt/ex08-run; E=$W/wt/ex08/artifacts/ex/ex08; G=$E/gpu
PY=$M/.venv/bin/python; MAIN=$M; TIME=$M/data/anki-revlogs-10k-id; COUNTS=$M/artifacts/full-run/run-8k-20261013/run.json
S=$W/scratch/ex08; BASE=$S/rebuilt/master.pth; TR=$S/train; D=$W/dumps/ex08; R=$S/rows
U732=$W/wt/ex01/artifacts/ex/ex01/eval-users-732-fit.json; COMMITTED=$S/sm195-rows-732.jsonl
SMOKE=2388,4676,1712; EDGES=0,1,3,5,9,16,32,128,300,1000; REF=w8+s8hx8; F6=w8+lr2.16.4q6x8
ENV="env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS -u SM189_ZERO_GATE -u SM189_WRITERS SM179_INPUTS=session PYTORCH_JIT=0 RWKV_NO_JIT=1 RWKV_HOST_TUNING=skip RWKV_MAIN_CHECKOUT=$MAIN SM179_TIME_DATA=$TIME RWKV_SPLIT_JSON=$COUNTS"
log() { echo "[$(date '+%F %T')] $*"; }
score_cmd() {  # TAG ARCH MASTER VARIANT USERSFILE ROWS LOG [DUMPDIR]
  local dump=""; [ -n "${8:-}" ] && dump="--dump $8 --dump-scope all"
  echo "cd $RT && $ENV HELDOUT_GPU_MEMORY_FRACTION=0.8 $PY -X utf8 scripts/small_model_heldout.py --pool 732 --users-file $5 --model $1=expertium:$2:$3 --only $1/$4 --inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets $EDGES $dump --time-limit 21600 --out $6 >> $7 2>&1"
}
train_cmd() {  # ARM OUTNAME [USERS]
  local extra=""; [ -n "${3:-}" ] && extra="--users $3"
  echo "cd $RT && $ENV $PY -X utf8 scripts/ex08_train.py --arch w64 --loss both --arm $1 --base $BASE --out $TR/$2 --max-reviews 40960 --workers 6 --memory-fraction 0.8 --log-every 100 $extra >> $G/train-$2.out 2>&1"
}
ticket() {  # GPU MINUTES PURPOSE CMD
  local claim; claim=$([ "$1" = 0 ] && echo gpu || echo gpu1)
  $PY $M/scripts/r01_queue.py run --owner ex08 --purpose "EX08 $3 (GPU$1)" --claim $claim --expected-minutes $2 \
    --launched-by "agent, nohup" -- /usr/bin/bash -c "export EX_GPU=$1; . $W/env.sh && gpu_free && $4"
}
commit() {  # MESSAGE PATHS...
  local msg=$1; shift
  (cd $W/wt/ex08 && git add -f "$@" && git commit -q -m "$msg" && git push -q origin ex08 2>&1 | grep -v "^remote:" | tail -1)
}
arch_of() { case $1 in c1) echo w64;; af) echo w64-ex08f;; at) echo w64-ex08t;; esac; }
arm_of() { case $1 in c1) echo ctl;; af) echo fin;; at) echo tap;; esac; }
mkdir -p $G $TR $D $R
STAGE=${STAGE:-0}
export R01_EXTRA_CLAIMS=gpu1   # the queue knows the gpu1 claim only with this (env.sh sets it for the tickets)

if [ "$STAGE" -le 0 ]; then
  for f in check-cpu.json check-p7.json; do
    python3 -c "import json,sys; d=json.load(open('$E/$f')); sys.exit(0 if d.get('pass_P1_P6_P8', d.get('pass')) else 1)" \
      || { log "precondition $f not passed; stop"; echo "EX08 STOP"; exit 1; }
  done
  log "preconditions pass; run tree $(git -C $RT rev-parse --short HEAD), design $(git -C $W/wt/ex08 log --format=%h -1 -- artifacts/ex/ex08/design.md)"
fi

if [ "$STAGE" -le 1 ]; then
  echo "{\"users\": [${SMOKE}]}" > $G/users-smoke.json
  RWKV_NO_JIT=1 SM179_INPUTS=session PYTORCH_JIT=0 $PY $E/ex08_gcheck.py init --base $BASE --out-dir $S --run $RT > $G/init-masters.json || { echo "EX08 STOP"; exit 1; }
  C="true"
  for v in $REF $F6; do
    C="$C && $(score_cmd base w64 $BASE $v $G/users-smoke.json $G/smoke-rows-base.jsonl $G/smoke.log)"
    C="$C && $(score_cmd af w64-ex08f $S/af-init.pth $v $G/users-smoke.json $G/smoke-rows-af.jsonl $G/smoke.log)"
    C="$C && $(score_cmd at w64-ex08t $S/at-init.pth $v $G/users-smoke.json $G/smoke-rows-at.jsonl $G/smoke.log)"
  done
  for arm in ctl fin tap; do C="$C && $(train_cmd $arm smoke-$arm 6810)"; done
  rm -f $G/smoke-rows-*.jsonl
  ticket 0 40 "smoke G0-G2" "$C" || { log "smoke tickets FAILED"; echo "EX08 STOP"; exit 1; }
  # G0 (amendment A1): the 23-user calibration (ex08-g0cal.sh) must have passed
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$G/check-g0-calibration.json'))['pass'] else 1)" \
    || { log "G0 (A1 calibration) not passed; stop"; echo "EX08 STOP"; exit 1; }
  $PY $E/ex08_gcheck.py g1 --base-rows $G/smoke-rows-base.jsonl --arm-rows $G/smoke-rows-af.jsonl $G/smoke-rows-at.jsonl --users $SMOKE --out $G/check-g1.json \
    || { log "G1 FAILED"; commit "EX08 smoke: G1 failed (stop before training)" artifacts/ex/ex08/gpu; echo "EX08 STOP"; exit 1; }
  python3 - > $G/check-g2.json <<PYEOF
import json
out = {}
for arm in ("ctl", "fin", "tap"):
    r = json.load(open("$TR/smoke-" + arm + "/result.json"))
    out[arm] = {k: r[k] for k in ("reviews", "reviews_per_second", "peak_allocated_mib", "adapter_parameters", "built_arch")}
out["pass"] = all(v["peak_allocated_mib"] < 0.8 * 97887 for v in out.values() if isinstance(v, dict))
print(json.dumps(out, indent=1))
PYEOF
  commit "EX08 smoke: G0 (rebuilt SM195 th-ctl reproduces the committed rows), G1 (AF / AT at init = base), G2 (memory, speed); before any training" artifacts/ex/ex08/gpu
  log "smoke passed"
  [ -n "${STOP_AFTER_SMOKE:-}" ] && { echo "EX08 SMOKE DONE"; exit 0; }
fi

lane0() {
  ticket 0 110 "train C1" "$(train_cmd ctl ex08-ctl)" || return 1
  ticket 0 110 "train AT" "$(train_cmd tap ex08-tap)" || return 1
  ticket 0 50 "score AT (732, REF + F6)" "$(score_cmd at w64-ex08t $TR/ex08-tap/master.pth $REF $U732 $R/rows-at.jsonl $G/score-at.log $D/at) && $(score_cmd at w64-ex08t $TR/ex08-tap/master.pth $F6 $U732 $R/rows-at.jsonl $G/score-at.log)" || return 1
}
lane1() {
  ticket 1 110 "train AF" "$(train_cmd fin ex08-fin)" || return 1
  ticket 1 50 "score AF (732, REF + F6)" "$(score_cmd af w64-ex08f $TR/ex08-fin/master.pth $REF $U732 $R/rows-af.jsonl $G/score-af.log $D/af) && $(score_cmd af w64-ex08f $TR/ex08-fin/master.pth $F6 $U732 $R/rows-af.jsonl $G/score-af.log)" || return 1
  until [ -e $TR/ex08-ctl/result.json ]; do sleep 120; done
  ticket 1 50 "score C1 (732, REF + F6)" "$(score_cmd c1 w64 $TR/ex08-ctl/master.pth $REF $U732 $R/rows-c1.jsonl $G/score-c1.log $D/c1) && $(score_cmd c1 w64 $TR/ex08-ctl/master.pth $F6 $U732 $R/rows-c1.jsonl $G/score-c1.log)" || return 1
}
if [ "$STAGE" -le 2 ]; then
  if [ -n "${LANE0_PID:-}" ]; then   # recovery: lane 0 already running as LANE0_PID; run lane 1, then wait for lane 0
    lane1; S1=$?
    while kill -0 $LANE0_PID 2>/dev/null; do sleep 60; done
    S0=1; [ -s $R/rows-at.jsonl ] && grep -q "w8+lr2.16.4q6x8" $R/rows-at.jsonl && S0=0
  else
    lane0 & P0=$!
    lane1 & P1=$!
    wait $P0; S0=$?; wait $P1; S1=$?
  fi
  for arm in ctl fin tap; do cp $TR/ex08-$arm/result.json $G/train-ex08-$arm-result.json 2>/dev/null; done
  [ $S0 = 0 ] && [ $S1 = 0 ] || { log "lane failed (lane0 $S0, lane1 $S1)"; commit "EX08: lane failure (training / scoring logs)" artifacts/ex/ex08/gpu; echo "EX08 STOP"; exit 1; }
  commit "EX08: three trainings and the 732-set scorings (REF + F6) done, before the report" artifacts/ex/ex08/gpu
fi

$PY $E/ex08_report.py --rows $R --dumps $D --data $M/data/anki-revlogs-10k --committed $COMMITTED --out-dir $E/screen > $G/report.out 2>&1
rc=$?
for f in $R/rows-*.jsonl; do sha256sum $f; done > $E/screen/rows-sha256.txt
commit "EX08 screen report (732 set, REF + F6; rc $rc)" artifacts/ex/ex08/screen artifacts/ex/ex08/gpu
log "EX08 DONE (report rc $rc)"
echo "EX08 DONE"
