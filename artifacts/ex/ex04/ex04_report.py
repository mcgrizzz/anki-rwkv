#!/usr/bin/env python
"""EX04 screen / confirmation report (artifacts/ex/ex04/design.md; EX03's report, unchanged rules) "Evaluation and go rule").

Inputs: the scorer's per-review dumps (--dump: review_th, y, p_ahead, p_instant per benchmark review) of A0 and an arm,
same users, same GPU. Per head (curve = p_ahead, instant = p_instant), per-review log loss on clip(p, 1e-15, 1 - 1e-15):
  delta% = 100 (sum_u L_u - sum_u L0_u) / sum_u L0_u, review-weighted; paired user bootstrap, 2,000 resamples, seed 0,
  95% percentile interval; user-averaged delta%; share of users improved; within-user AUC change (mean, CI);
  slices (EX01's): same-day re-reviews, reviews right after a lapse, a card's first 3 reviews, cards that eventually
  accumulate 128+ answers; light / mid / heavy users (terciles of the set's review counts).
Go rules (instant is the primary head):
  screen:       instant CI upper < 0 and instant delta <= -0.05%, and curve delta point <= +0.05%
  confirmation: instant CI upper < 0 and instant delta <= -0.05%, and curve CI upper <= +0.05%
usage: ex03_report.py --a0 DUMP_DIR --arm DUMP_DIR --name G1 --stage screen|confirmation --data DATA --counts run.json --out J
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

B, SEED = 2000, 0
LABEL = "sm118-e26-dec2ep32k-t91s2_w8+s8@e2s-query"
SLICES = {"same_day": "same-day re-reviews", "after_lapse": "review right after a lapse", "first3": "a card's first 3 reviews",
          "long128": "cards that eventually accumulate 128+ answers"}


def ll(p, y):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def auc(y, s):
    pos = y > 0.5
    if pos.all() or not pos.any():
        return None
    order = np.argsort(s, kind="mergesort"); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, weights=ranks) / cnt)[inv]
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum()))


def masks(data, user, th):
    import pandas as pd
    df = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}", columns=["card_id", "rating", "elapsed_days"])
    ans = df.groupby("card_id").cumcount().to_numpy() + 1
    total = df.groupby("card_id")["card_id"].transform("size").to_numpy()
    prev = df.groupby("card_id")["rating"].shift(1).to_numpy()
    i = th - 1
    return {"same_day": df["elapsed_days"].to_numpy()[i] == 0, "after_lapse": prev[i] == 1, "first3": ans[i] <= 3,
            "long128": total[i] >= 128}


def per_user(args):
    a0, arm, data, user = args
    z0 = np.load(Path(a0) / f"{user}_{LABEL}.npz"); z1 = np.load(Path(arm) / f"{user}_{LABEL}.npz")
    if not np.array_equal(z0["review_th"], z1["review_th"]):
        raise ValueError(f"user {user}: benchmark reviews differ between A0 and the arm")
    th, y = z0["review_th"], np.clip(z0["y"].astype(np.float64), 0, 1)
    m = masks(data, user, th)
    out = {"user_id": int(user), "n": int(len(th))}
    for head, key in (("curve", "p_ahead"), ("instant", "p_instant")):
        p0, p1 = z0[key].astype(np.float64), z1[key].astype(np.float64)
        l0, l1 = ll(p0, y), ll(p1, y)
        out[head] = {"L0": float(l0.sum()), "L": float(l1.sum()), "auc0": auc(y, p0), "auc": auc(y, p1),
                     "slices": {k: [int(v.sum()), float(l0[v].sum()), float(l1[v].sum())] for k, v in m.items()}}
    return out


def ci(num, den, idx):
    bs = 100 * num[idx].sum(1) / den[idx].sum(1)
    return [round(float(100 * num.sum() / den.sum()), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    for k in ("a0", "arm", "name", "stage", "data", "counts", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    users = sorted(int(p.name.split("_")[0]) for p in Path(a.a0).glob(f"*_{LABEL}.npz"))
    have = {int(p.name.split("_")[0]) for p in Path(a.arm).glob(f"*_{LABEL}.npz")}
    if set(users) != have:
        raise SystemExit(f"A0 has {len(users)} users, the arm {len(have)}: not the same users")
    with ProcessPoolExecutor(a.workers) as ex:
        U = list(ex.map(per_user, [(a.a0, a.arm, a.data, u) for u in users]))
    counts = json.loads(Path(a.counts).read_text())["review_counts"]
    rc = np.array([counts[str(u["user_id"])] for u in U]); t1, t2 = np.percentile(rc, [100 / 3, 200 / 3])
    groups = {"light users": rc <= t1, "mid users": (rc > t1) & (rc <= t2), "heavy users": rc > t2}
    idx = np.random.default_rng(SEED).integers(0, len(U), size=(B, len(U)))
    n = np.array([u["n"] for u in U])
    res = {"arm": a.name, "stage": a.stage, "users": len(U), "benchmark_reviews": int(n.sum()),
           "bootstrap": {"resamples": B, "seed": SEED, "interval": "95% percentile, paired over users"}, "heads": {}}
    for head in ("curve", "instant"):
        L0 = np.array([u[head]["L0"] for u in U]); L = np.array([u[head]["L"] for u in U])
        ua, ua0 = L / n, L0 / n
        bs = 100 * (ua[idx].mean(1) - ua0[idx].mean(1)) / ua0[idx].mean(1)
        ok = np.array([u[head]["auc"] is not None and u[head]["auc0"] is not None for u in U])
        dauc = np.array([(u[head]["auc"] - u[head]["auc0"]) if k else 0.0 for u, k in zip(U, ok)])[ok]
        sidx = np.random.default_rng(SEED).integers(0, len(dauc), size=(B, len(dauc)))
        h = {"logloss_A0": round(float(L0.sum() / n.sum()), 6), "logloss": round(float(L.sum() / n.sum()), 6),
             "delta_pct": ci(L - L0, L0, idx),
             "user_avg_delta_pct": [round(float(100 * (ua.mean() - ua0.mean()) / ua0.mean()), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
             "users_improved_share": round(float((L < L0).mean()), 4),
             "within_user_auc_delta": [round(float(dauc.mean()), 6)] + [round(float(x), 6) for x in np.percentile(dauc[sidx].mean(1), [2.5, 97.5])],
             "slices": {}}
        for key, label in SLICES.items():
            s0 = np.array([u[head]["slices"][key][1] for u in U]); s1 = np.array([u[head]["slices"][key][2] for u in U])
            h["slices"][label] = {"reviews": int(sum(u[head]["slices"][key][0] for u in U)),
                                  "delta_pct": ci(s1 - s0, s0, idx) if s0.sum() > 0 else None}
        for g, mk in groups.items():
            gi = np.flatnonzero(mk); gidx = np.random.default_rng(SEED).integers(0, len(gi), size=(B, len(gi)))
            h["slices"][g] = {"users": int(len(gi)), "delta_pct": ci((L - L0)[gi], L0[gi], gidx)}
        res["heads"][head] = h
    i, c = res["heads"]["instant"]["delta_pct"], res["heads"]["curve"]["delta_pct"]
    instant_ok = i[2] < 0 and i[0] <= -0.05
    res["go"] = bool(instant_ok and (c[0] <= 0.05 if a.stage == "screen" else c[2] <= 0.05))
    res["go_rule"] = ("screen: instant CI upper < 0 and delta <= -0.05%, curve delta point <= +0.05%" if a.stage == "screen" else
                      "confirmation: instant CI upper < 0 and delta <= -0.05%, curve CI upper <= +0.05%")
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    with open(Path(a.out).with_suffix(".users.jsonl"), "w") as fh:   # per-user aggregates only
        for u in U:
            fh.write(json.dumps({"user_id": u["user_id"], "n": u["n"], **{h: {k: u[h][k] for k in ("L0", "L", "auc0", "auc")} for h in ("curve", "instant")}}) + "\n")
    print(json.dumps({"arm": a.name, "stage": a.stage, "users": len(U), "instant": i, "curve": c, "go": res["go"]}))


if __name__ == "__main__":
    main()
