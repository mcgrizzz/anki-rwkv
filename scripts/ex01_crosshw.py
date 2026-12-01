"""EX01 amendment A1: Big's cross-hardware check 1 on the full screen set (artifacts/ex/ex01/design.md, "Amendment A1").

Compares C0 rows scored on this machine (the scoring pass with the dump; check 2 shows the dump leaves rows unchanged)
with every available recorded row of the same label. Required, else Big stays blocked:
  coverage: every recorded user of the screen set is scored here, with identical curve/instant label counts, reviews,
            benchmark sizes and coverage, per head;
  per head (curve = benchmark 'ahead', instant): every user |delta benchmark LogLoss| <= 3e-4 and
            |review-weighted mean signed delta| <= 1e-4 (weights = the head's benchmark size).
Reports per head: max |delta|, weighted signed delta, weighted |delta|, failures. Read before any correction gain.
usage: ex01_crosshw.py --ours rows.jsonl --recorded rows.jsonl --label L --users screen.json --out json
"""
import argparse
import json
from pathlib import Path

import numpy as np

PER_USER, MEAN = 3e-4, 1e-4
COUNT_KEYS = ("curve_labels", "instant_labels", "reviews")


def load(path, label):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("label") == label and "benchmark" in r:
            out[r["user_id"]] = r
    return out


ap = argparse.ArgumentParser()
for k in ("ours", "recorded", "label", "users", "out"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
screen = set(json.loads(Path(a.users).read_text())["users"])
ours, rec = load(a.ours, a.label), load(a.recorded, a.label)
rec = {u: r for u, r in rec.items() if u in screen}
missing = sorted(set(rec) - set(ours))
users = sorted(set(rec) & set(ours))
coverage_fail = []
for u in users:
    o, r = ours[u], rec[u]
    for k in COUNT_KEYS:
        if o.get(k) != r.get(k):
            coverage_fail.append(f"user {u}: {k} {o.get(k)} != {r.get(k)}")
    for h in ("ahead", "instant"):
        for k in ("size",):
            if o["benchmark"][h].get(k) != r["benchmark"][h].get(k):
                coverage_fail.append(f"user {u}: benchmark {h} {k} {o['benchmark'][h].get(k)} != {r['benchmark'][h].get(k)}")
        ck = f"{h}_coverage"
        if o["benchmark"].get(ck) != r["benchmark"].get(ck):
            coverage_fail.append(f"user {u}: {ck} {o['benchmark'].get(ck)} != {r['benchmark'].get(ck)}")
heads = {}
for h, name in (("ahead", "curve"), ("instant", "instant")):
    d = np.array([ours[u]["benchmark"][h]["LogLoss"] - rec[u]["benchmark"][h]["LogLoss"] for u in users])
    w = np.array([rec[u]["benchmark"][h]["size"] for u in users], dtype=float)
    fails = [{"user_id": u, "delta": float(x)} for u, x in zip(users, d) if abs(x) > PER_USER]
    ws = float((w * d).sum() / w.sum()); wa = float((w * np.abs(d)).sum() / w.sum())
    heads[name] = {"users": len(users), "max_abs_delta": float(np.abs(d).max()), "weighted_signed_delta": ws,
                   "weighted_abs_delta": wa, "users_over_3e-4": len(fails), "failures": fails,
                   "pass": not fails and abs(ws) <= MEAN}
ok = not missing and not coverage_fail and all(v["pass"] for v in heads.values())
out = {"check": "EX01 amendment A1: Big cross-hardware check 1, C0 vs all recorded rows on the screen set",
       "label": a.label, "recorded_users_in_screen": len(rec), "compared": len(users), "missing_here": missing,
       "coverage_failures": coverage_fail, "rule": {"per_user_abs_benchmark_logloss": PER_USER, "abs_weighted_mean_signed": MEAN},
       "heads": heads, "pass": ok}
Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({"pass": ok, "compared": len(users), "missing_here": len(missing), "coverage_failures": len(coverage_fail),
                  **{h: {k: v[k] for k in ("max_abs_delta", "weighted_signed_delta", "weighted_abs_delta", "users_over_3e-4", "pass")} for h, v in heads.items()}}))
raise SystemExit(0 if ok else 1)
