#!/usr/bin/env bash
# EX03 internal validation (design "Selection"): after all eight runs are complete, score A0 and every final checkpoint
# on the 100 validation users on GPU 0 (w8+s8, show-time inputs), then apply the pre-registered selection rule.
set -u
W=/mnt/bulk/ML/anki-rwkv-work; M=$W/anki-rwkv; RT=$W/wt/ex03-run; E=$W/wt/ex03/artifacts/ex/ex03
export EX_GPU=0; . $W/env.sh
O=$E/validation; mkdir -p $O
REL=$W/weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth
U=$E/users-val-ex03.json; TAG=sm118-e26-dec2ep32k-t91s2; TRACK=E89-F65e-F77a
FOLDERS=$(cd $RT/artifacts/small-model && ls -d ex03-g*-lr*-lam* | sort)
complete() { python3 -c "import json,sys; r=json.load(open('$RT/artifacts/small-model/$1/expertium/$TRACK/result.json')); sys.exit(0 if r.get('status')=='complete' and not r.get('smoke_only') else 1)" 2>/dev/null; }
until all=1; for f in $FOLDERS; do complete $f || all=0; done; [ $all = 1 ]; do sleep 120; done
echo "[$(date +%T)] all 8 runs complete"
score() {  # score NAME MASTER [GATES]
  echo "cd $RT && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS ${3:+EX03_GATES=$3} HELDOUT_USERS_FILE_ONLY=1 HELDOUT_EXTRA_LABEL_DB=$W/cache/label-db-ex03-val RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$M/artifacts/full-run/run-8k-20261013/run.json HELDOUT_GPU_MEMORY_FRACTION=0.8 \$PY -X utf8 scripts/small_model_heldout.py --pool 732 --users-file $U --model $TAG=expertium:w64:$2 --only $TAG/w8+s8 --inputs e2s-query --split-existing --deleted-cards neighbour --time-limit 21600 --out $O/rows-$1.jsonl > $O/score-$1.log 2>&1"
}
CMD=". $W/env.sh && gpu_free && $(score A0 $REL)"
for f in $FOLDERS; do
  arm=$(python3 -c "import json; print(json.load(open('$RT/artifacts/small-model/$f/decay.json'))['ex03']['arm'])")
  CMD="$CMD && $(score $f $RT/artifacts/small-model/$f/expertium/$TRACK/master.pth $arm)"
done
$PY $M/scripts/r01_queue.py run --owner ex03 --purpose "EX03 internal validation scoring, A0 + 8 (GPU0)" --claim $EX_CLAIM --expected-minutes 40 --launched-by "agent, nohup" -- /usr/bin/bash -c "$CMD" || { echo "validation scoring FAILED"; exit 1; }
for f in A0 $FOLDERS; do echo "$f: $(grep -c benchmark $O/rows-$f.jsonl) users"; done
$PY $E/ex03_select.py --rows-dir $O --out $E/selection.json || { echo "selection FAILED"; exit 1; }
cd $W/wt/ex03 && git add -f artifacts/ex/ex03/validation artifacts/ex/ex03/selection.json artifacts/ex/ex03/train-logs && \
  git commit -q -m "EX03: internal validation scoring (A0 + 8 configurations, 100 users) and the frozen selection (before any 732 scoring)" && \
  git push -q origin ex03 2>&1 | grep -v "^remote:" | tail -1
echo "[$(date +%T)] selection committed: $(git -C $W/wt/ex03 rev-parse --short HEAD)"
