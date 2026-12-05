#!/usr/bin/env python
"""EX10 G0: rebuilt SM187 / SM188 rows vs their committed decisive rows (same label), benchmark curve and instant
LogLoss per user. Tolerance fixed before running (EX08 A1 / EX01 A1 cross-platform experience): per head mean |d| <= 5e-6
and max |d| <= 5e-5 over all users; the instant head decides for SM188 (its curve head is untrained)."""
import argparse
import json

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ours", nargs=2, required=True); ap.add_argument("--recorded", nargs=2, required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def rows(p):
    out = {}
    for l in open(p):
        r = json.loads(l)
        if "benchmark" in r:
            out[(r["label"], r["user_id"])] = r
    return out


res = {}
for ours, rec in zip(a.ours, a.recorded):
    A, B = rows(ours), rows(rec)
    keys = sorted(set(A) & set(B))
    out = {"users": len(keys), "ours_users": len(A), "recorded_users": len({k for k in B if k[0] in {x[0] for x in A}})}
    for head, f in (("curve", "ahead"), ("instant", "instant")):
        d = np.array([A[k]["benchmark"][f]["LogLoss"] - B[k]["benchmark"][f]["LogLoss"] for k in keys])
        n = np.array([A[k]["benchmark"][f]["size"] - B[k]["benchmark"][f]["size"] for k in keys])
        out[head] = {"mean_abs": float(np.abs(d).mean()), "max_abs": float(np.abs(d).max()), "size_mismatch": int((n != 0).sum()),
                     "pass": bool(np.abs(d).mean() <= 5e-6 and np.abs(d).max() <= 5e-5 and (n == 0).all())}
    out["pass"] = out["instant"]["pass"] and (out["curve"]["pass"] or "sm188" in ours) and out["users"] == out["recorded_users"]
    res[ours.split("rows-")[-1]] = out
res["pass"] = all(v["pass"] for v in res.values() if isinstance(v, dict))
print(json.dumps(res, indent=1))
