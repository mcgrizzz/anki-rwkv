#!/usr/bin/env bash
# EX08 proof P7 (design section 6): ex08_train.py --arm ctl == SM195's sm195_train.py --arm ctl bitwise (CPU, 2 users,
# both phases); fin / tap smokes run and train the adapter. Writes artifacts/ex/ex08/check-p7.json.
set -eu
W=/mnt/bulk/ML/anki-rwkv-work; PY=$W/anki-rwkv/.venv/bin/python; O=$W/scratch/ex08/p7; E=$W/wt/ex08/artifacts/ex/ex08
BASE=$W/scratch/ex08/rebuilt/master.pth; U=5944,9348
mkdir -p $O
run() {  # run TREE SCRIPT ARM OUT
  (cd $1 && env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM189_WRITERS CUDA_VISIBLE_DEVICES= SM179_INPUTS=session \
    PYTORCH_JIT=0 RWKV_HOST_TUNING=skip RWKV_MAIN_CHECKOUT=$W/anki-rwkv SM179_TIME_DATA=$W/anki-rwkv/data/anki-revlogs-10k-id RWKV_SPLIT_JSON=$W/anki-rwkv/artifacts/full-run/run-8k-20261013/run.json \
    $PY -X utf8 scripts/$2 --arch w64 --loss both --arm $3 --base $BASE --out $O/$4 --users $U --max-reviews 3000 \
    --workers 2 --log-every 1 > $O/$4.log 2>&1)
}
run $W/wt/ex08-stock sm195_train.py ctl stock-ctl
run $W/wt/ex08-run ex08_train.py ctl ex08-ctl
run $W/wt/ex08-run ex08_train.py fin ex08-fin
run $W/wt/ex08-run ex08_train.py tap ex08-tap
$PY - <<PYEOF
import json, torch
O = "$O"
L = lambda n: torch.load(f"{O}/{n}/master.pth", weights_only=True)
s, c = L("stock-ctl"), L("ex08-ctl")
base = torch.load("$BASE", weights_only=True)
rep = {"users": "$U", "max_reviews": 3000,
       "ctl_equals_sm195_ctl": list(s) == list(c) and all(torch.equal(s[k], c[k]) for k in s),
       "ctl_moved_from_base": any(not torch.equal(s[k], base[k]) for k in s)}
for arm in ("fin", "tap"):
    m = L(f"ex08-{arm}")
    r = json.load(open(f"{O}/ex08-{arm}/result.json"))
    ad = {k: v for k, v in m.items() if k.startswith("ex08_adapter.")}
    rep[arm] = {"adapter_parameters": r["adapter_parameters"], "built_arch": r["built_arch"], "steps": r["steps"],
                "fc2_nonzero": bool(ad["ex08_adapter.fc2.weight"].abs().max() > 0),
                "fc2_absmax": float(ad["ex08_adapter.fc2.weight"].abs().max()),
                "base_keys_equal_ctl_keys": [k for k in m if not k.startswith("ex08_")] == list(c),
                "max_abs_diff_vs_ctl": max(float((m[k] - c[k]).abs().max()) for k in c)}
rep["pass"] = rep["ctl_equals_sm195_ctl"] and rep["ctl_moved_from_base"] and all(
    rep[a]["fc2_nonzero"] and rep[a]["base_keys_equal_ctl_keys"] for a in ("fin", "tap"))
json.dump(rep, open("$E/check-p7.json", "w"), indent=1)
print(json.dumps(rep, indent=1))
PYEOF
