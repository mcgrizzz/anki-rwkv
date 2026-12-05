#!/usr/bin/env python
"""EX09 diagnostic (diagnostic.md): is the post-answer curve systematically off as a function of the pre-answer prediction?

For every review i of a card that has a curve prediction (p_before = the card's previous curve at i's show-time elapsed,
the scorer's `ahead_p` of i) and whose card has a next review j with a curve prediction (p_next = the curve issued after
answer i, at j's show-time elapsed, the scorer's `ahead_p` of j), one pair (grade_i, p_before, p_next, y_j). Delay bin =
j's show-time elapsed; maturity bin = the card's answers before j. Primary population: pairs with answers before j <= 127
(the curve benchmark's card range); the denominator for "% of curve LogLoss" is every curve row with answers <= 127.

Held-out recalibration by 2-fold user cross-fitting (logistic, IRLS):
  M0  p_next as is
  M1  cell intercepts (grade x delay x maturity, 80) + logit(p_next) slopes by grade and by delay
  M2  M1 + z by grade x delay (20) + z^2 by grade (4) + z by maturity (4); z = logit(p_before) - 2
  M2i M2 with z from the instant head's pre-answer prediction (instant_p of i), report only
Gain = (sum LL of M2 - sum LL of M1) / sum LL of all curve rows, %; paired user bootstrap 2,000 draws default_rng(0).

usage: ex09_diag.py --dumps DIR --tag c1 --fmt 'w8+s8hx8' --data REVLOG_DATA --out DIR [--workers 24]
"""
import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.special import expit

EPS = 1e-5
RIDGE = 1.0                                                  # L2 on all coefficients (negligible at millions of rows)
DELAY_EDGES = [3600, 86400, 7 * 86400, 30 * 86400]          # <1h, 1h-1d, 1-7d, 7-30d, >30d
DELAY_NAMES = ["<1h", "1h-1d", "1-7d", "7-30d", ">30d"]
MAT_EDGES = [4, 17, 128]                                     # answers before j: 1-3, 4-16, 17-127, 128+
MAT_NAMES = ["1-3", "4-16", "17-127", "128+"]
PB_EDGES = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98]
PB_NAMES = ["<.3", ".3-.5", ".5-.7", ".7-.8", ".8-.9", ".9-.95", ".95-.98", ">=.98"]
GRADES = ["Again", "Hard", "Good", "Easy"]


def logit(p):
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def ll(y, p):
    p = np.clip(p.astype(np.float64), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def one_user(args):
    dumps, tag, fmt, data, u = args
    import pandas as pd
    d = np.load(Path(dumps) / f"{u}_{tag}_{fmt}@e2s-query.npz")
    th, ap, ip = d["ahead_th"], d["ahead_p"], d["instant_p"]
    if not np.array_equal(th, d["instant_th"]):
        raise RuntimeError(f"{u}: ahead_th != instant_th")
    rev = pd.read_parquet(Path(data) / "revlogs" / f"user_id={u}", columns=["card_id", "rating", "duration",
                                                                            "elapsed_seconds"])
    cid = rev["card_id"].to_numpy()
    rat = rev["rating"].to_numpy().astype(np.int64)
    es = rev["elapsed_seconds"].to_numpy().astype(np.float64)
    dur = rev["duration"].to_numpy().astype(np.float64)
    n = len(rev)
    show = np.floor(np.maximum(es - dur / 1000.0, 0.0))
    show[es == -1] = -1
    k = pd.Series(np.zeros(n)).groupby(cid).cumcount().to_numpy()            # answers of the card before review i
    nxt = pd.Series(np.arange(n)).groupby(cid).shift(-1).to_numpy()            # the card's next review (NaN: none)
    pb = np.full(n, np.nan, np.float32); pi = np.full(n, np.nan, np.float32)
    pb[th - 1] = ap; pi[th - 1] = ip
    # alignment checks: a curve row is never a card's first review; ratings are 1..4
    if (k[th - 1] == 0).any() or not np.isin(rat[th - 1], [1, 2, 3, 4]).all():
        raise RuntimeError(f"{u}: alignment check failed")
    y_all = (rat > 1).astype(np.float64)
    curve_rows = th - 1
    bench = k[curve_rows] <= 127
    tot = {"curve_rows": int(len(th)), "curve_rows_le127": int(bench.sum()),
           "curve_ll_le127": float(ll(y_all[curve_rows][bench], ap[bench]).sum()),
           "curve_ll_all": float(ll(y_all[curve_rows], ap).sum())}
    has_next = ~np.isnan(nxt)
    i = np.where(has_next & ~np.isnan(pb))[0]
    j = nxt[i].astype(np.int64)
    keep = ~np.isnan(pb[j])
    i, j = i[keep], j[keep]
    # curve rows j whose previous review has no p_before (the card's second review): counted, not paired
    tot["curve_rows_le127_unpaired"] = int(tot["curve_rows_le127"] - (k[j] <= 127).sum())
    pairs = {"g": (rat[i] - 1).astype(np.int8), "pb": pb[i], "pi": pi[i], "pn": pb[j],
             "y": y_all[j].astype(np.int8), "D": np.digitize(show[j], DELAY_EDGES).astype(np.int8),
             "M": np.digitize(k[j], MAT_EDGES).astype(np.int8)}
    return u, tot, pairs


def design(P, which):
    g, D, M = P["g"].astype(np.int64), P["D"].astype(np.int64), P["M"].astype(np.int64)
    lp = logit(P["pn"])
    n = len(lp)
    cols = []
    cell = g * 15 + D * 3 + np.minimum(M, 2)                                    # M < 3 in the primary population
    X = np.zeros((n, 60), np.float64); X[np.arange(n), cell] = 1; cols.append(X)
    Xg = np.zeros((n, 4)); Xg[np.arange(n), g] = lp; cols.append(Xg)
    XD = np.zeros((n, 5)); XD[np.arange(n), D] = lp; cols.append(XD)
    if which in ("M2", "M2i"):
        z = logit(P["pb"] if which == "M2" else P["pi"]) - 2.0
        Z1 = np.zeros((n, 20)); Z1[np.arange(n), g * 5 + D] = z; cols.append(Z1)
        Z2 = np.zeros((n, 4)); Z2[np.arange(n), g] = z * z / 10.0; cols.append(Z2)
        Z3 = np.zeros((n, 3)); Z3[np.arange(n), np.minimum(M, 2)] = z; cols.append(Z3)
    return np.concatenate(cols, 1)


def fit(P, idx, which, chunk=2_000_000, iters=12):
    ncol = design({k: v[:1] for k, v in P.items()}, which).shape[1]
    beta = np.zeros(ncol); beta[60:64] = 1.0                                      # start at M0 (slope 1 on logit p_next)
    for _ in range(iters):
        H = np.eye(ncol) * RIDGE; grad = -RIDGE * beta
        for s in range(0, len(idx), chunk):
            sl = idx[s:s + chunk]
            X = design({k: v[sl] for k, v in P.items()}, which)
            eta = X @ beta
            q = expit(eta)
            w = q * (1 - q)
            grad += X.T @ (P["y"][sl] - q)
            H += (X * w[:, None]).T @ X
        step = np.linalg.solve(H, grad)
        beta += step
        if np.abs(step).max() < 1e-7:
            break
    return beta


def predict(P, idx, which, beta, chunk=2_000_000):
    out = np.empty(len(idx))
    for s in range(0, len(idx), chunk):
        sl = idx[s:s + chunk]
        out[s:s + len(sl)] = expit(design({k: v[sl] for k, v in P.items()}, which) @ beta)
    return out


def boot_ratio(num, den, draws=2000):
    num, den = np.asarray(num, float), np.asarray(den, float)
    point = 100 * num.sum() / den.sum()
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(num), size=(draws, len(num)))
    d = 100 * num[idx].sum(1) / den[idx].sum(1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                   round(float(np.percentile(d, 97.5)), 4)]}


def cell_table(uid_row, nusers, keys, nkeys, r, draws=2000):
    """mean of r per key with a user-cluster bootstrap CI: sums per (user, key)."""
    S = np.zeros((nusers, nkeys)); C = np.zeros((nusers, nkeys))
    np.add.at(S, (uid_row, keys), r); np.add.at(C, (uid_row, keys), 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, nusers, size=(draws, nusers))
    bs = S[idx].sum(1) / np.maximum(C[idx].sum(1), 1)
    out = []
    for c in range(nkeys):
        n = C[:, c].sum()
        if n == 0:
            out.append(None); continue
        out.append({"n": int(n), "users": int((C[:, c] > 0).sum()), "mean": round(float(S[:, c].sum() / n), 5),
                    "ci": [round(float(np.percentile(bs[:, c], 2.5)), 5), round(float(np.percentile(bs[:, c], 97.5)), 5)]})
    return out


def main():
    ap = argparse.ArgumentParser()
    for a in ("dumps", "tag", "fmt", "data", "out"):
        ap.add_argument(f"--{a}", required=True)
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    users = sorted(int(p.name.split("_")[0]) for p in Path(args.dumps).glob(f"*_{args.tag}_{args.fmt}@e2s-query.npz"))
    with Pool(args.workers) as pool:
        res = pool.map(one_user, [(args.dumps, args.tag, args.fmt, args.data, u) for u in users], chunksize=4)
    res.sort(key=lambda t: t[0])
    U = [r[0] for r in res]; nU = len(U)
    tots = [r[1] for r in res]
    P = {k: np.concatenate([r[2][k] for r in res]) for k in res[0][2]}
    uid = np.concatenate([np.full(len(r[2]["g"]), n, np.int64) for n, r in enumerate(res)])
    prim = P["M"] < 3
    P = {k: v[prim] for k, v in P.items()}; uid = uid[prim]
    y = P["y"].astype(np.float64)
    rng = np.random.default_rng(9)
    fold_of_user = np.zeros(nU, np.int64); fold_of_user[rng.permutation(nU)[nU // 2:]] = 1
    fold = fold_of_user[uid]
    q = {m: np.empty(len(y)) for m in ("M1", "M2", "M2i")}
    betas = {}
    for f in (0, 1):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        for m in q:
            b = fit(P, tr, m); betas[f"{m}_fit_on_fold{1 - f}"] = b.round(5).tolist()
            q[m][te] = predict(P, te, m, b)
    q["M0"] = np.clip(P["pn"].astype(np.float64), EPS, 1 - EPS)
    LL = {m: ll(y, v) for m, v in q.items()}
    per_user = {m: np.bincount(uid, LL[m], nU) for m in LL}
    den = np.array([t["curve_ll_le127"] for t in tots])
    pair_den = per_user["M0"]
    out = {"users": nU, "pairs_primary": int(len(y)),
           "curve_rows_le127": int(sum(t["curve_rows_le127"] for t in tots)),
           "curve_rows_le127_unpaired": int(sum(t["curve_rows_le127_unpaired"] for t in tots)),
           "curve_logloss_le127": round(float(den.sum() / sum(t["curve_rows_le127"] for t in tots)), 6),
           "pairs_logloss": {m: round(float(LL[m].mean()), 6) for m in ("M0", "M1", "M2", "M2i")},
           "gain_pct_of_curve_ll": {}, "gain_pct_of_pairs_ll": {}}
    for x, c in (("M1", "M0"), ("M2", "M1"), ("M2i", "M1"), ("M2", "M0")):
        out["gain_pct_of_curve_ll"][f"{x} vs {c}"] = boot_ratio(per_user[x] - per_user[c], den)
        out["gain_pct_of_pairs_ll"][f"{x} vs {c}"] = boot_ratio(per_user[x] - per_user[c], pair_den)
    # gain by grade (share of the M2 vs M1 difference)
    dg = np.bincount(P["g"].astype(np.int64), LL["M2"] - LL["M1"], 4)
    out["m2_vs_m1_by_grade_pct_of_curve_ll"] = {GRADES[g]: round(float(100 * dg[g] / den.sum()), 4) for g in range(4)}
    out["pairs_by_grade"] = {GRADES[g]: int((P["g"] == g).sum()) for g in range(4)}
    # pattern tables: within grade, by p_before bin; raw residual y - p_next and the M1-adjusted residual y - q_M1
    pbb = np.digitize(P["pb"], PB_EDGES).astype(np.int64); nb = len(PB_NAMES)
    g = P["g"].astype(np.int64); D = P["D"].astype(np.int64); M = P["M"].astype(np.int64)
    tabs = {}
    for name, r in (("raw y - p_next", y - q["M0"]), ("adjusted y - q_M1", y - q["M1"])):
        t = cell_table(uid, nU, g * nb + pbb, 4 * nb, r)
        tabs[name] = {GRADES[a]: {PB_NAMES[b]: t[a * nb + b] for b in range(nb)} for a in range(4)}
    t = cell_table(uid, nU, (g * 5 + D) * nb + pbb, 20 * nb, y - q["M1"])
    tabs["adjusted by delay"] = {GRADES[a]: {DELAY_NAMES[dd]: {PB_NAMES[b]: t[(a * 5 + dd) * nb + b] for b in range(nb)}
                                             for dd in range(5)} for a in range(4)}
    t = cell_table(uid, nU, (g * 3 + M) * nb + pbb, 12 * nb, y - q["M1"])
    tabs["adjusted by maturity"] = {GRADES[a]: {MAT_NAMES[mm]: {PB_NAMES[b]: t[(a * 3 + mm) * nb + b] for b in range(nb)}
                                                for mm in range(3)} for a in range(4)}
    # mean predictions per cell, for reading the tables
    t = cell_table(uid, nU, g * nb + pbb, 4 * nb, q["M0"])
    tabs["mean p_next"] = {GRADES[a]: {PB_NAMES[b]: (t[a * nb + b] or {}).get("mean") for b in range(nb)} for a in range(4)}
    out["tables"] = tabs
    # cross-user pattern: per user and grade, OLS slope of the M1-adjusted residual on z (users with >= 100 pairs)
    from scipy.stats import binomtest
    z = logit(P["pb"]) - 2.0
    r = y - q["M1"]
    cross = {}
    assert (np.diff(uid) >= 0).all()
    bounds = np.searchsorted(uid, np.arange(nU + 1))
    for a in range(4):
        sl = []
        for n in range(nU):
            s0, s1 = bounds[n], bounds[n + 1]
            m = g[s0:s1] == a
            if m.sum() >= 100 and z[s0:s1][m].std() > 0:
                zz = z[s0:s1][m] - z[s0:s1][m].mean()
                sl.append(float((zz * r[s0:s1][m]).sum() / (zz * zz).sum()))
        sl = np.array(sl)
        if len(sl):
            pos = int((sl > 0).sum())
            cross[GRADES[a]] = {"users": len(sl), "median_slope": round(float(np.median(sl)), 5),
                                "share_positive": round(pos / len(sl), 3),
                                "sign_test_p": float(binomtest(pos, len(sl), 0.5).pvalue)}
    out["cross_user_slopes_adjusted_residual_on_z"] = cross
    out["coefficients"] = betas
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "ex09-diagnostic.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("users", "pairs_primary", "curve_rows_le127", "curve_rows_le127_unpaired",
                                          "pairs_logloss", "gain_pct_of_curve_ll", "m2_vs_m1_by_grade_pct_of_curve_ll",
                                          "cross_user_slopes_adjusted_residual_on_z")}, indent=1))


if __name__ == "__main__":
    main()
