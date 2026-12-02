"""EX01 supplementary paired comparisons between correction variants (not acceptance gates): T+BT vs T and T+BT vs BT,
curve head, on the same users and reviews. delta% = 100 (sum_u L_u(A) - sum_u L_u(B)) / sum_u L_u(B), review-weighted, paired
user bootstrap (2,000 resamples, seed 0, 95% percentile CI), overall and on the same-day re-review and post-lapse slices.
Also every variant's own same-day and post-lapse effect vs C0, side by side.
usage: ex01_paired.py --rows ex01-rows-<model>-<set>.jsonl [--out json] [--pairs A:B,...] [--vs-c0 v,...]
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

B, SEED = 2000, 0
PAIRS = (("TBT", "T"), ("TBT", "BT"))
SL = (("same_day", "same-day re-reviews"), ("after_lapse", "review right after a lapse"))


def ci(num, den, idx):
    bs = 100 * num[idx].sum(1) / den[idx].sum(1)
    return [round(float(100 * num.sum() / den.sum()), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]


ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--out")
ap.add_argument("--pairs", help="A:B,... (default TBT:T,TBT:BT)"); ap.add_argument("--vs-c0", help="v1,v2,... (default BT,T,TBT)")
a = ap.parse_args()
if a.pairs:
    PAIRS = tuple(tuple(x.split(":")) for x in a.pairs.split(","))
VS_C0 = tuple(a.vs_c0.split(",")) if a.vs_c0 else ("BT", "T", "TBT")
by = defaultdict(dict)
model = dset = None
for line in open(a.rows):
    r = json.loads(line)
    model, dset = r["model"], r["set"]
    if r["head"] == "curve":
        by[r["variant"]][r["user_id"]] = r
users = sorted(by["C0"])
idx = np.random.default_rng(SEED).integers(0, len(users), size=(B, len(users)))


def loss(v, sl=None):
    return np.array([by[v][u]["loss"] if sl is None else by[v][u]["slices"][sl][2] for u in users])


out = {"model": model, "set": dset, "users": len(users), "note": "supplementary, not an acceptance gate", "pairs": {}, "vs_C0": {}}
for A, Bv in PAIRS:
    rec = {"overall": ci(loss(A) - loss(Bv), loss(Bv), idx),
           "users_A_better": round(float((loss(A) < loss(Bv)).mean()), 4)}
    for key, name in SL:
        rec[name] = ci(loss(A, key) - loss(Bv, key), loss(Bv, key), idx)
    out["pairs"][f"{A} vs {Bv}"] = rec
c0 = {key: np.array([by["C0"][u]["slices"][key][1] for u in users]) for key, _ in SL}
for v in VS_C0:
    out["vs_C0"][v] = {"overall": ci(loss(v) - loss("C0"), loss("C0"), idx),
                       **{name: ci(loss(v, key) - c0[key], c0[key], idx) for key, name in SL}}
txt = [f"{model} {dset}: {len(users)} users (supplementary paired comparisons, curve head, delta% [95% CI])"]
for k, v in out["pairs"].items():
    txt.append(f"  {k}: overall {v['overall']}, same-day {v['same-day re-reviews']}, after lapse {v['review right after a lapse']}, users better {v['users_A_better']}")
for k, v in out["vs_C0"].items():
    txt.append(f"  {k} vs C0: overall {v['overall']}, same-day {v['same-day re-reviews']}, after lapse {v['review right after a lapse']}")
print("\n".join(txt))
if a.out:
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
