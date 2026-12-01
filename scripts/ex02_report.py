"""EX02 stage-1 report (artifacts/ex/ex02/design.md "Measurement"): each replay vs C0 on the same users, both heads.

Inputs: stage1/gpu{0,1}/rows-<replay>.jsonl (scorer rows) and the per-review dumps <dumps>/<replay>-gpu{0,1}/ (scorer --dump:
review_th, y, p_ahead, p_instant per benchmark review). Users are pooled over both GPUs; every user's replays ran on its GPU.
Per replay and head (curve = p_ahead, instant = p_instant), with per-review log loss on clip(p, 1e-15, 1 - 1e-15):
  delta% = 100 (sum_u L_u - sum_u L0_u) / sum_u L0_u, review-weighted; paired user bootstrap 2,000 resamples, seed 0, 95% CI;
  user-averaged delta%; within-user AUC change (mean over users with both classes, CI); share of users improved;
  slices: users by review-count tercile; reviews by the card's answer number (1-3, 4-16, 17-127, 128+), same-day
  re-reviews (elapsed days 0), reviews right after a lapse (the card's previous answer Again).
Descriptive: no go rule.
usage: ex02_report.py --stage1 artifacts/ex/ex02/stage1 --dumps /mnt/.../dumps/ex02/stage1 --data <dataset> --counts run.json --out-dir O
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

B, SEED = 2000, 0
LABEL = "sm118-e26-dec2ep32k-t91s2/w8+s8@e2s-query"
BINS = (("answer 1-3", 1, 3), ("answer 4-16", 4, 16), ("answer 17-128", 17, 128))   # the benchmark keeps answers up to a card's 128th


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
    df = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}", columns=["card_id", "day_offset", "rating", "elapsed_days"])
    ans = df.groupby("card_id").cumcount().to_numpy() + 1
    prev = df.groupby("card_id")["rating"].shift(1).to_numpy()
    i = th - 1
    total = df.groupby("card_id")["card_id"].transform("size").to_numpy()
    out = {name: (ans[i] >= lo) & (ans[i] <= hi) for name, lo, hi in BINS}
    out["cards with 128+ answers"] = total[i] >= 128
    out["same-day re-reviews"] = df["elapsed_days"].to_numpy()[i] == 0
    out["after a lapse"] = prev[i] == 1
    return out


def per_user(args):
    dumps, data, user, replays, gpu = args
    name = f"{user}_{LABEL.replace('/', '_')}.npz"
    z0 = np.load(Path(dumps) / f"c0-gpu{gpu}" / name)
    th, y = z0["review_th"], np.clip(z0["y"].astype(np.float64), 0, 1)
    m = masks(data, user, th)
    out = {"user_id": user, "n": int(len(th)), "replays": {}}
    for r in replays:
        z = np.load(Path(dumps) / f"{r}-gpu{gpu}" / name)
        if not np.array_equal(z["review_th"], th):
            raise ValueError(f"user {user} replay {r}: benchmark reviews differ from C0")
        rec = {}
        for head, key in (("curve", "p_ahead"), ("instant", "p_instant")):
            l = ll(z[key].astype(np.float64), y)
            rec[head] = {"loss": float(l.sum()), "auc": auc(y, z[key].astype(np.float64)),
                         "slices": {k: [int(v.sum()), float(l[v].sum())] for k, v in m.items()}}
        out["replays"][r] = rec
    return out


def pct_ci(num, den, idx):
    point = 100 * num.sum() / den.sum()
    bs = 100 * num[idx].sum(1) / den[idx].sum(1)
    return [round(float(point), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser()
    for k in ("stage1", "dumps", "data", "counts", "out_dir"):
        ap.add_argument(f"--{k.replace('_', '-')}", dest=k, required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    st = Path(a.stage1)
    replays = sorted({p.name[len("rows-"):-len(".jsonl")] for p in st.glob("gpu*/rows-*.jsonl")})
    assert "c0" in replays
    users = []
    for g in (0, 1):
        for line in open(st / f"gpu{g}" / "rows-c0.jsonl"):
            r = json.loads(line)
            if "curve_log_loss" in r:
                users.append((r["user_id"], g))
    with ProcessPoolExecutor(a.workers) as ex:
        U = list(ex.map(per_user, [(a.dumps, a.data, u, replays, g) for u, g in users]))
    U.sort(key=lambda r: r["user_id"])
    counts = json.loads(Path(a.counts).read_text())["review_counts"]
    rc = np.array([counts[str(r["user_id"])] for r in U])
    t1, t2 = np.percentile(rc, [100 / 3, 200 / 3])
    groups = {"light users": rc <= t1, "mid users": (rc > t1) & (rc <= t2), "heavy users": rc > t2}
    idx = np.random.default_rng(SEED).integers(0, len(U), size=(B, len(U)))
    res = {"users": len(U), "benchmark_reviews": int(sum(r["n"] for r in U)), "replays": {}}
    for r in replays:
        if r == "c0":
            continue
        res["replays"][r] = {}
        for head in ("curve", "instant"):
            L0 = np.array([u["replays"]["c0"][head]["loss"] for u in U]); L = np.array([u["replays"][r][head]["loss"] for u in U])
            n = np.array([u["n"] for u in U])
            ua, ua0 = L / n, L0 / n
            bs = 100 * (ua[idx].mean(1) - ua0[idx].mean(1)) / ua0[idx].mean(1)
            d_auc = np.array([(u["replays"][r][head]["auc"] - u["replays"]["c0"][head]["auc"]) if u["replays"][r][head]["auc"] is not None and u["replays"]["c0"][head]["auc"] is not None else np.nan for u in U])
            ok = ~np.isnan(d_auc); sidx = np.random.default_rng(SEED).integers(0, ok.sum(), size=(B, ok.sum()))
            dd = d_auc[ok]
            out = {"logloss_c0": round(float(L0.sum() / n.sum()), 6), "logloss": round(float(L.sum() / n.sum()), 6),
                   "delta_pct": pct_ci(L - L0, L0, idx),
                   "user_avg_delta_pct": [round(float(100 * (ua.mean() - ua0.mean()) / ua0.mean()), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                   "users_improved_share": round(float((L < L0).mean()), 4),
                   "within_user_auc_delta": [round(float(dd.mean()), 6)] + [round(float(x), 6) for x in np.percentile(dd[sidx].mean(1), [2.5, 97.5])],
                   "slices": {}}
            for g, mk in groups.items():
                gi = np.flatnonzero(mk); gidx = np.random.default_rng(SEED).integers(0, len(gi), size=(B, len(gi)))
                out["slices"][g] = {"users": int(len(gi)), "delta_pct": pct_ci((L - L0)[gi], L0[gi], gidx)}
            for k in U[0]["replays"]["c0"][head]["slices"]:
                s0 = np.array([u["replays"]["c0"][head]["slices"][k][1] for u in U]); s1 = np.array([u["replays"][r][head]["slices"][k][1] for u in U])
                cnt = int(sum(u["replays"]["c0"][head]["slices"][k][0] for u in U))
                out["slices"][k] = {"reviews": cnt, "delta_pct": pct_ci(s1 - s0, s0, idx) if s0.sum() > 0 else None}
            res["replays"][r][head] = out
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    (od / "ex02-stage1-result.json").write_text(json.dumps(res, indent=1) + "\n")
    with open(od / "ex02-stage1-users.jsonl", "w") as fh:   # per-user aggregates only
        for u in U:
            fh.write(json.dumps({"user_id": u["user_id"], "n": u["n"], **{r: {h: {"loss": v[h]["loss"], "auc": v[h]["auc"]} for h in v} for r, v in u["replays"].items()}}) + "\n")
    lines = [f"EX02 stage 1: {res['users']} users, {res['benchmark_reviews']:,} benchmark reviews (delta% vs C0, 95% CI)", "",
             "| replay | curve delta% | instant delta% | curve AUC delta | instant AUC delta |", "|---|---|---|---|---|"]
    for r, v in res["replays"].items():
        c, i = v["curve"], v["instant"]
        lines.append(f"| {r} | {c['delta_pct'][0]:+.3f}% [{c['delta_pct'][1]:+.3f}, {c['delta_pct'][2]:+.3f}] | {i['delta_pct'][0]:+.3f}% [{i['delta_pct'][1]:+.3f}, {i['delta_pct'][2]:+.3f}] | "
                     f"{c['within_user_auc_delta'][0]:+.5f} | {i['within_user_auc_delta'][0]:+.5f} |")
    (od / "ex02-stage1-result.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
