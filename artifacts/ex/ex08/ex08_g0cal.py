#!/usr/bin/env python
"""EX08 G0 calibration (design.md amendment A1). usage: ex08_g0cal.py --base-rows R --sm118-rows R --committed C --upstream-sm148 C --users J --out O"""
import argparse, json
from pathlib import Path
REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"
H = {"instant": "instant", "curve": "ahead"}
def rows(p, tag):
    o = {}
    for l in Path(p).read_text().splitlines():
        r = json.loads(l)
        if "benchmark" in r and r["label"].startswith(tag + "/"):
            o[(r["label"].split("/", 1)[1].split("@")[0], r["user_id"])] = r
    return o
def diffs(a, b, var, users):
    out = {}
    for h, k in H.items():
        d = [abs(a[(var, u)]["benchmark"][k]["LogLoss"] - b[(var, u)]["benchmark"][k]["LogLoss"]) for u in users
             if (var, u) in a and (var, u) in b]
        out[h] = {"n": len(d), "mean": sum(d) / max(len(d), 1), "max": max(d) if d else None}
    return out
ap = argparse.ArgumentParser()
for k in ("base-rows", "sm118-rows", "committed", "upstream-sm148", "users", "out"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()
users = json.load(open(a.users))["users"]
base, com = rows(a.base_rows, "base"), rows(a.committed, "th-ctl")
s118, up = rows(a.sm118_rows, "sm118-e26-dec2ep32k-t91s2"), rows(a.upstream_sm148, "sm118-e26-dec2ep32k-t91s2")
res = {"users": len(users), "rebuilt_vs_committed": {"REF": diffs(base, com, REF, users), "F6": diffs(base, com, F6, users)},
       "platform_reference_sm118_REF": diffs(s118, up, REF, users)}
r, f = res["rebuilt_vs_committed"]["REF"], res["rebuilt_vs_committed"]["F6"]
res["pass_REF"] = all(r[h]["n"] == len(users) and r[h]["mean"] <= 5e-6 and r[h]["max"] <= 5e-5 for h in H)
res["pass_F6"] = all(f[h]["n"] == len(users) and f[h]["mean"] <= 1e-4 and f[h]["max"] <= 3e-4 for h in H)
res["pass"] = res["pass_REF"] and res["pass_F6"]
Path(a.out).write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))
raise SystemExit(0 if res["pass"] else 1)
