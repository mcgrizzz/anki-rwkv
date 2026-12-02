"""RR01: scheduled vs actual intervals across anki-revlogs-10k users, from rr01_raw_schedule.py sidecars.
For each graduated interday review (state 2, elapsed_days >= 1) whose previous answer of the card assigned a day
interval (ivl > 0): delta = elapsed_days - that ivl. Users weighted equally (per-user shares averaged) and
review-weighted; 95% CI from a user bootstrap. Also the 'natural exploration' the scheduler logs already contain.
usage: python rr01_sched_vs_actual.py DATASET_DIR SCHEDULE_DIR USERS.json OUT.json"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA, SCHED, USERS, OUT = (Path(x) for x in sys.argv[1:5])
users = json.load(open(USERS))
users = [int(u) for u in (users.get("users", users) if isinstance(users, dict) else users)]
BINS = [-1e9, -7, -1, 0, 1, 2, 7, 30, 1e9]
LAB = ["early 8d+", "early 2-7d", "early 1d", "on time", "late 1d", "late 2-6d", "late 7-29d", "late 30d+"]
RB = [0, 0.25, 0.5, 0.8, 0.95, 1.05, 1.25, 2, 4, 1e9]
RL = ["<0.25", "0.25-0.5", "0.5-0.8", "0.8-0.95", "0.95-1.05", "1.05-1.25", "1.25-2", "2-4", ">4"]
per = []
for u in users:
    df = pd.read_parquet(DATA / "revlogs" / f"user_id={u}").reset_index(drop=True)
    sc = pd.read_parquet(SCHED / f"user_id={u}.parquet")
    df["ivl"], df["manual"], df["rtype"] = sc["ivl"].to_numpy(), sc["after_manual"].to_numpy(), sc["rtype"].to_numpy()
    df["prev_ivl"] = df.groupby("card_id")["ivl"].shift(1)
    g = df[(df.state == 2) & (df.elapsed_days >= 1) & (df.prev_ivl > 0)].copy()
    if not len(g):
        continue
    g["delta"] = g.elapsed_days - g.prev_ivl
    g["ratio"] = g.elapsed_days / g.prev_ivl
    g["y"] = (g.rating > 1).astype(float)
    g["b"] = pd.cut(g.delta, BINS, right=False, labels=LAB)
    g["rb"] = pd.cut(g.ratio, RB, right=False, labels=RL)
    row = {"user": u, "n": len(g), "manual": float(g.manual.mean()), "filtered_type3": float((g.rtype == 3).mean())}
    for col, labs in (("b", LAB), ("rb", RL)):
        cnt = g.groupby(col, observed=False).y.agg(["size", "sum"])
        for lab in labs:
            row[f"{col}:{lab}:n"] = int(cnt.loc[lab, "size"])
            row[f"{col}:{lab}:y"] = float(cnt.loc[lab, "sum"])
    per.append(row)
P = pd.DataFrame(per)
rng = np.random.default_rng(3)
boot = rng.integers(0, len(P), size=(400, len(P)))


def summarize(col, labs):
    rows = []
    tot = P[[f"{col}:{l}:n" for l in labs]].sum(axis=1).to_numpy()
    for l in labs:
        n = P[f"{col}:{l}:n"].to_numpy(float); y = P[f"{col}:{l}:y"].to_numpy(float)
        share_u = n / tot                                  # per-user share
        bs = [share_u[b].mean() for b in boot]
        rec = y.sum() / max(n.sum(), 1)
        br = [y[b].sum() / max(n[b].sum(), 1) for b in boot]
        rows.append({"bin": l, "reviews": int(n.sum()), "share_review_weighted": round(n.sum() / tot.sum(), 4),
                     "share_user_mean": f"{share_u.mean():.3f} [{np.quantile(bs, .025):.3f}, {np.quantile(bs, .975):.3f}]",
                     "users_with_>=50": int((n >= 50).sum()),
                     "recall": f"{rec:.3f} [{np.quantile(br, .025):.3f}, {np.quantile(br, .975):.3f}]"})
    return pd.DataFrame(rows)


a, b = summarize("b", LAB), summarize("rb", RL)
print(f"# Scheduled vs actual interval, {len(P)} users, {int(P.n.sum()):,} graduated interday reviews\n")
print(f"after a manual row (reschedule/forget) since the previous answer: {P.manual.mean():.2%} (user mean); "
      f"type 3 (filtered/early via filtered deck): {P.filtered_type3.mean():.2%}\n")
print("## elapsed minus scheduled (days)\n" + a.to_string(index=False))
print("\n## elapsed / scheduled\n" + b.to_string(index=False))
json.dump({"users": len(P), "delta": a.to_dict("records"), "ratio": b.to_dict("records")}, open(OUT, "w"), indent=1)
