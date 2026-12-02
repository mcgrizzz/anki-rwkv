#!/usr/bin/env bash
# EX04 pipeline (artifacts/ex/ex04/design.md), unattended; every GPU job through the queue on GPU 0 / 1.
#   1 prepare the start checkpoint and the 5 folders (4 configurations + Z), pair check
#   2 proofs P1-P4 (GPU 0); stop unless ALL PASS; runner smokes (configuration and Z)
#   3 the 5 training runs: GPU 0 lane Z, lr3e-4/lam1e-3, lr3e-3/lam1e-3; GPU 1 lane lr3e-4/lam0, lr3e-3/lam0
#   4 training report (run - Z, P5), committed
#   5 validation + frozen selection (ex04-val.sh, commits), then screen and conditional confirmation (ex04-screen.sh)
set -u
W=/mnt/bulk/ML/anki-rwkv-work; RT=$W/wt/ex04-run; E=$W/wt/ex04/artifacts/ex/ex04
log() { echo "[$(date +%T)] $*"; }
commit() { cd $W/wt/ex04 && git add -f "$@" && git commit -q -m "$MSG" && git push -q origin ex04 2>&1 | grep -v "^remote:" | tail -1; cd - > /dev/null; }
. $W/env.sh
cd $RT
[ -z "$(git -C $RT status --porcelain rwkv scripts expertium)" ] || { log "BLOCKER: run tree has source edits"; exit 1; }
log "run tree $(git -C $RT rev-parse --short HEAD), ex04 $(git -C $W/wt/ex04 rev-parse --short HEAD)"
$PY $E/ex04_prepare.py start --root $RT || exit 1
for c in "0 0" "3e-4 0" "3e-4 1e-3" "3e-3 0" "3e-3 1e-3"; do set -- $c
  [ -d $RT/artifacts/small-model/ex04-g1-lr$(python3 -c "print(f'{float(\"$1\"):g}')")-lam$(python3 -c "print(f'{float(\"$2\"):g}')") ] || $PY $E/ex04_prepare.py config --root $RT --lr $1 --lam $2 || exit 1
done
$PY $E/ex04_prepare.py pair --root $RT > $E/checks-pair.json || { log "BLOCKER: pair check failed"; cat $E/checks-pair.json; exit 1; }
if [ ! -e $E/checks/proofs/summary.json ] || ! grep -q '"ALL PASS": true' $E/checks/proofs/summary.json; then
  bash $E/ex04-proofs.sh || true
  grep -q '"ALL PASS": true' $E/checks/proofs/summary.json || { log "BLOCKER: proofs failed (checks/proofs/summary.json)"; exit 1; }
  export EX_GPU=0; . $W/env.sh; mkdir -p $E/checks/smoke
  for d in ex04-g1-lr0.003-lam0.001 ex04-g1-lr0-lam0; do
    $PY $W/anki-rwkv/scripts/r01_queue.py run --owner ex04 --purpose "EX04 runner smoke $d (GPU0)" --claim $EX_CLAIM --expected-minutes 5 --launched-by "agent, nohup" -- \
      /usr/bin/bash -c ". $W/env.sh && gpu_free && cd $RT && RWKV_DELETED_CARDS=neighbour EX03_GATES=G1 EX04_LOSS=binary_instant \$PY -X utf8 $E/ex04_run.py smoke --out artifacts/small-model/$d" > $E/checks/smoke/smoke-$d.log 2>&1 \
      || { log "BLOCKER: smoke $d failed"; exit 1; }
  done
  MSG="EX04: proofs P1-P4 ALL PASS, runner smokes complete (before training)"; commit artifacts/ex/ex04/checks artifacts/ex/ex04/checks-pair.json
  log "proofs pass, smokes complete"
fi
mkdir -p $E/train-logs
bash $E/launch-ex04-train.sh 0 ex04-g1-lr0-lam0 ex04-g1-lr0.0003-lam0.001 ex04-g1-lr0.003-lam0.001 > $W/logs/ex04-train-gpu0.log 2>&1 &
bash $E/launch-ex04-train.sh 1 ex04-g1-lr0.0003-lam0 ex04-g1-lr0.003-lam0 > $W/logs/ex04-train-gpu1.log 2>&1 &
wait
grep -q "lane done" $W/logs/ex04-train-gpu0.log && grep -q "lane done" $W/logs/ex04-train-gpu1.log || { log "BLOCKER: a training lane failed"; exit 1; }
log "training done"
CUDA_VISIBLE_DEVICES= $PY $E/ex04_training_report.py --out $E/training-report.json > $E/training-report.log 2>&1 || { log "BLOCKER: training report failed"; exit 1; }
grep -q '"P5_pass": true' $E/training-report.json || { log "BLOCKER: P5 failed (training-report.json)"; MSG="EX04: training report (P5 FAILED)"; commit artifacts/ex/ex04/training-report.json; exit 1; }
MSG="EX04: training report (5 runs; run - Z paired training loss, gate trajectories, P5 pass), before validation"; commit artifacts/ex/ex04/training-report.json artifacts/ex/ex04/train-logs
bash $E/ex04-val.sh > $W/logs/ex04-val.log 2>&1 || { log "BLOCKER: validation/selection failed"; exit 1; }
status=$(python3 -c "import json; print(json.load(open('$E/selection.json'))['selected']['G1']['status'])")
log "selection: $status"
[ "$status" = selected ] || { log "EX04 unsuccessful at selection (no feasible configuration): no screen, no confirmation"; exit 0; }
bash $E/ex04-screen.sh > $W/logs/ex04-screen.log 2>&1 || { log "BLOCKER: screen/confirmation failed"; exit 1; }
log "EX04 pipeline done"
