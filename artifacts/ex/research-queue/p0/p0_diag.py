#!/usr/bin/env python
"""Prompt 0 diagnostics A-D (p0/plan.md) on the 732 set: SM187 / SM188 dumps from p0-score.sh, revlogs, cards and the
show-time export. CPU only. Every feature is causal: review k uses its own show time and reviews j < k only.

usage: p0_diag.py --d187 DIR --d188 DIR --data DATA --time-data DATA_ID --out DIR [--workers 24]
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.special import expit

EPS = 1e-5
L187 = "sm187-big-ses_w8+s8hx8@e2s-query"
L188 = "sm188-big-ses_w8+s8hx8@e2s-query"
H = 3600.0
NOTE_BINS = [600, 6 * H, 7 * 24 * H]                # <10m, 10m-6h, 6h-7d, >7d (+ none)
DECK_BINS = [600, 6 * H, 7 * 24 * H]                # <10m, 10m-6h, 6h-7d, >7d (+ none)
OWN_BINS = [600, H, 24 * H, 7 * 24 * H, 30 * 24 * H, 90 * 24 * H]


def lg(p):
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def last_other(groups, card, t_show, t_ans):
    """seconds from the latest answer of ANOTHER card of the same group (j < k) to review k's show; nan if none."""
    out = np.full(len(groups), np.nan)
    best = {}   # group -> [(t_ans, card) of the latest answer, (t_ans, card) of the latest answer by a different card]
    for k in range(len(groups)):
        g, c = groups[k], card[k]
        b = best.get(g)
        if b is not None:
            t = b[0][0] if b[0][1] != c else (b[1][0] if b[1] is not None else None)
            if t is not None:
                out[k] = max(t_show[k] - t, 0.0) / 1000.0   # clamp: answer-time rounding can put t after the show
        cur = (t_ans[k], c)
        if b is None:
            best[g] = [cur, None]
        elif b[0][1] == c:
            best[g] = [cur, b[1]]
        else:
            best[g] = [cur, b[0]]
    return out


def one_user(args):
    d187, d188, data, user = args
    import pandas as pd
    from rwkv import extra_inputs as xi
    a = np.load(Path(d187) / f"{user}_{L187}.npz")
    b = np.load(Path(d188) / f"{user}_{L188}.npz")
    c = np.load(Path(d187) / f"{user}_{L187}_curve.npz")
    rev = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}",
                          columns=["card_id", "rating", "duration", "elapsed_seconds"])
    n = len(rev)
    cid = rev["card_id"].to_numpy(); rat = rev["rating"].to_numpy().astype(np.int64)
    cp = Path(data) / "cards" / f"user_id={user}"
    if cp.exists():
        m = pd.read_parquet(cp, columns=["card_id", "note_id", "deck_id"]).drop_duplicates("card_id").set_index("card_id").reindex(cid)
        note = np.where(m["note_id"].isna(), -1 - cid, m["note_id"].fillna(0)).astype(np.int64)
        deck = m["deck_id"].fillna(-1).to_numpy().astype(np.int64)
    else:
        note, deck = -1 - cid.astype(np.int64), np.full(n, -1, np.int64)
    es = rev["elapsed_seconds"].to_numpy().astype(np.float64); dur = rev["duration"].to_numpy().astype(np.float64)
    delay = np.floor(np.maximum(es - dur / 1000.0, 0.0)); delay[es == -1] = np.nan
    show, dms = xi._time_frame(data, user)
    show = show.astype(np.float64); ans = show + dms
    y = (rat > 1).astype(np.float64)
    P = {k: np.full(n, np.nan) for k in ("i188", "i187", "c187")}
    for key, dd, f in (("i188", b, "instant"), ("i187", a, "instant"), ("c187", a, "ahead")):
        P[key][dd[f"{f}_th"] - 1] = dd[f"{f}_p"]
    bench = np.zeros(n, bool); bench[c["review_th"] - 1] = True
    chk = float(np.nanmax(np.abs(P["i187"][c["review_th"] - 1] - c["p_instant"]))) if bench.any() else 0.0
    chk_c = float(np.nanmax(np.abs(P["c187"][c["review_th"] - 1] - c["p_ahead"]))) if bench.any() else 0.0
    # A: other-card recency within note and deck
    dt_note = last_other(note, cid, show, ans)
    dt_deck = last_other(deck, cid, show, ans)
    gap, n10, n60, minutes, position, first = xi.session_raw(show.astype(np.int64), dms)
    position = np.asarray(position, np.float64)
    # B: previous review of the card, its SM187 instant prediction, lapse count before k
    s = pd.Series
    prev_rat = s(rat.astype(float)).groupby(cid).shift(1).to_numpy()
    prev_p = s(P["i187"]).groupby(cid).shift(1).to_numpy()
    lapses_before = (s((rat == 1).astype(float)).groupby(cid).cumsum() - (rat == 1)).to_numpy()
    # C: circadian (UTC hour anchored to the user's modal hour; whole-history mode, as the brief specifies), rest, pacing
    hour = (show / 3.6e6) % 24
    mode = np.bincount(np.floor(hour).astype(int), minlength=24).argmax()
    ph = 2 * np.pi * (hour - mode) / 24
    prev_ans = np.concatenate([[np.nan], ans[:-1]])
    rest_start = (show - prev_ans) >= 4 * H * 1000      # review k is the first after a >= 4 h gap of the user
    rest_end = np.where(rest_start, show, np.nan)
    rest_end = s(rest_end).ffill().to_numpy()
    time_since_rest = np.log1p(np.where(np.isnan(rest_end), np.nan, (show - rest_end) / 3.6e6))
    card_last_ans = s(ans).groupby(cid).shift(1).to_numpy()
    crossed = (card_last_ans < rest_end).astype(float)
    crossed[np.isnan(card_last_ans) | np.isnan(rest_end)] = np.nan
    ld = np.log(10 + dms / 1000.0)
    ema = np.empty(n); e = ld[0] if n else 0.0
    for k in range(n):
        ema[k] = e
        e = 0.98 * e + 0.02 * ld[k]
    sess_med = np.zeros(n)
    for k in range(n):
        w = int(min(20, position[k]))
        if w > 0:
            sess_med[k] = np.median(ld[k - w:k]) - ema[k]
    keep = bench & ~np.isnan(P["i188"]) & ~np.isnan(P["i187"]) & ~np.isnan(P["c187"])
    i = np.where(keep)[0]
    out = {"y": y[i], "i188": P["i188"][i], "i187": P["i187"][i], "c187": P["c187"][i], "delay": delay[i],
           "dt_note": dt_note[i], "dt_deck": dt_deck[i], "sess_pos": position[i], "prev_rat": prev_rat[i],
           "prev_p": prev_p[i], "lapses": lapses_before[i], "c24s": np.sin(ph[i]), "c24c": np.cos(ph[i]),
           "c12s": np.sin(2 * ph[i]), "c12c": np.cos(2 * ph[i]), "tsr": time_since_rest[i], "crossed": crossed[i],
           "sdur": sess_med[i]}
    return int(user), out, {"bench": int(bench.sum()), "kept": int(len(i)), "chk_i": chk, "chk_c": chk_c}


def bspline(x, knots):
    """natural-ish piecewise-linear spline basis (hinges at knots) plus x; nan -> 0 with an indicator."""
    miss = np.isnan(x)
    x0 = np.where(miss, 0.0, x)
    cols = [x0] + [np.maximum(x0 - k, 0.0) * ~miss for k in knots] + [miss.astype(float)]
    return cols


def fit(X, y, iters=20, ridge=1.0):
    beta = np.zeros(X.shape[1]); beta[1] = 1.0
    for _ in range(iters):
        q = expit(X @ beta); w = q * (1 - q)
        Hm = (X * w[:, None]).T @ X + ridge * np.eye(len(beta))
        step = np.linalg.solve(Hm, X.T @ (y - q) - ridge * beta * 0)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def boot_ratio(a, c, draws=2000):
    a, c = np.asarray(a, float), np.asarray(c, float)
    rng = np.random.default_rng(0); idx = rng.integers(0, len(a), size=(draws, len(a)))
    d = 100 * (a[idx].sum(1) / c[idx].sum(1) - 1)
    return {"pct": round(float(100 * (a.sum() / c.sum() - 1)), 4),
            "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}


def boot_mean(uid, nU, v, m, draws=2000):
    S = np.bincount(uid[m], v[m], nU); N = np.bincount(uid[m], minlength=nU).astype(float)
    rng = np.random.default_rng(0); idx = rng.integers(0, nU, size=(draws, nU))
    bs = S[idx].sum(1) / np.maximum(N[idx].sum(1), 1)
    return {"n": int(m.sum()), "users": int((N > 0).sum()), "mean": round(float(S.sum() / max(N.sum(), 1)), 5),
            "ci": [round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)]}


def crossfit(cols_fn, P, uid, nU, fold, pkey, mask=None):
    """held-out (2-fold users) logistic on [1, logit p, extra cols]: per-user summed LL of Platt and of Platt + extras."""
    y = P["y"]; z = lg(P[pkey])
    base = np.stack([np.ones_like(z), z], 1)
    X = np.concatenate([base, np.stack(cols_fn(P), 1)], 1)
    qb, qx = np.empty(len(y)), np.empty(len(y))
    for f in (0, 1):
        tr, te = fold != f, fold == f
        qb[te] = expit(base[te] @ fit(base[tr], y[tr]))
        qx[te] = expit(X[te] @ fit(X[tr], y[tr]))
    m = np.ones(len(y), bool) if mask is None else mask
    lb = np.bincount(uid[m], ll(y[m], qb[m]), nU); lx = np.bincount(uid[m], ll(y[m], qx[m]), nU)
    lr = np.bincount(uid[m], ll(y[m], P[pkey][m]), nU)
    return {"platt_vs_raw": boot_ratio(lb, lr), "extras_vs_platt": boot_ratio(lx, lb), "rows": int(m.sum())}


def main():
    ap = argparse.ArgumentParser()
    for k in ("d187", "d188", "data", "time-data", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    os.environ["SM179_TIME_DATA"] = a.time_data
    users = sorted(int(p.name.split("_")[0]) for p in Path(a.d187).glob(f"*_{L187}_curve.npz"))
    users = [u for u in users if (Path(a.d188) / f"{u}_{L188}.npz").exists()]
    with Pool(a.workers) as pool:
        res = sorted(pool.map(one_user, [(a.d187, a.d188, a.data, u) for u in users], chunksize=1), key=lambda t: t[0])
    nU = len(res)
    P = {k: np.concatenate([r[1][k] for r in res]) for k in res[0][1]}
    uid = np.concatenate([np.full(len(r[1]["y"]), j) for j, r in enumerate(res)])
    y = P["y"]
    out = {"users": nU, "rows": int(len(y)), "checks": {
        "max_bench_instant_vs_allscope": max(r[2]["chk_i"] for r in res),
        "max_bench_curve_vs_allscope": max(r[2]["chk_c"] for r in res),
        "bench": sum(r[2]["bench"] for r in res), "kept": sum(r[2]["kept"] for r in res)}}
    rng = np.random.default_rng(12)
    fu = np.zeros(nU, int); fu[rng.permutation(nU)[nU // 2:]] = 1
    fold = fu[uid]

    # ---- A
    A = {}
    own = np.digitize(P["delay"], OWN_BINS)
    nb = np.where(np.isnan(P["dt_note"]), 4, np.digitize(P["dt_note"], NOTE_BINS))
    db = np.where(np.isnan(P["dt_deck"]), 4, np.digitize(P["dt_deck"], DECK_BINS))
    for model in ("i187", "i188"):
        r = y - P[model]
        tab = {}
        for o in range(len(OWN_BINS) + 1):
            for b in range(5):
                m = (own == o) & (nb == b)
                if m.sum() >= 1000:
                    tab[f"own{o} note{['<10m', '10m-6h', '6h-7d', '>7d', 'none'][b]}"] = boot_mean(uid, nU, r, m)
        A[f"{model} residual by own delay x dt_note"] = tab
        insess = P["sess_pos"] > 5
        A[f"{model} residual by dt_deck in session (pos>5)"] = {
            ["<10m", "10m-6h", "6h-7d", ">7d", "none"][b]: boot_mean(uid, nU, r, insess & (db == b)) for b in range(5)}
        A[f"{model} residual long gap >90d"] = boot_mean(uid, nU, r, P["delay"] > 90 * 24 * H)

        def colsA(Q, model=model):
            ln_n = np.log1p(Q["dt_note"]); ln_d = np.log1p(Q["dt_deck"])
            kn = [np.log1p(v) for v in (600, 6 * H, 24 * H, 7 * 24 * H)]
            cols = bspline(ln_n, kn) + bspline(ln_d, kn)
            both = ~np.isnan(ln_n) & ~np.isnan(ln_d)
            cols.append(np.where(both, np.nan_to_num(ln_n) * np.nan_to_num(ln_d) / 100.0, 0.0))
            z = lg(Q[model])
            cols += [z * np.nan_to_num(ln_n) / 10.0, z * np.nan_to_num(ln_d) / 10.0]
            return cols
        A[f"{model} OOF spline correction"] = crossfit(colsA, P, uid, nU, fold, model)
    out["A"] = A

    # ---- B
    B = {}
    sel = (P["delay"] >= 7 * 24 * H) & (P["prev_rat"] == 1) & ~np.isnan(P["prev_p"])
    expct, surpr = sel & (P["prev_p"] < 0.55), sel & (P["prev_p"] > 0.85)
    lapb = np.minimum(P["lapses"], 3).astype(int)
    eb = np.digitize(P["delay"], [14 * 24 * H, 30 * 24 * H, 90 * 24 * H])
    stratum = lapb * 4 + eb
    for head, pk in (("instant SM187", "i187"), ("instant SM188", "i188"), ("curve SM187", "c187")):
        r = y - P[pk]
        # matched: per stratum, difference of means weighted by min(n_expected, n_surprising); user bootstrap
        S = np.zeros((nU, 16, 2)); N = np.zeros((nU, 16, 2))
        for g, m in ((0, expct), (1, surpr)):
            np.add.at(S, (uid[m], stratum[m], g), r[m]); np.add.at(N, (uid[m], stratum[m], g), 1)

        def stat(Ss, Nn):
            mu = Ss / np.maximum(Nn, 1); w = np.minimum(Nn[..., 0], Nn[..., 1])
            ok = w > 0
            return (float(((mu[..., 1] - mu[..., 0]) * w)[ok].sum() / w[ok].sum()) if ok.any() else np.nan,
                    float((Ss[..., 0].sum() / max(Nn[..., 0].sum(), 1))), float(Ss[..., 1].sum() / max(Nn[..., 1].sum(), 1)))
        pt = stat(S.sum(0), N.sum(0))
        rng = np.random.default_rng(0); idx = rng.integers(0, nU, size=(2000, nU))
        bs = np.array([stat(S[ix].sum(0), N[ix].sum(0))[0] for ix in idx])
        B[head] = {"n_expected": int(expct.sum()), "n_surprising": int(surpr.sum()),
                   "mean_resid_expected": round(pt[1], 5), "mean_resid_surprising": round(pt[2], 5),
                   "matched_diff_surprising_minus_expected": round(pt[0], 5),
                   "ci": [round(float(np.nanpercentile(bs, 2.5)), 5), round(float(np.nanpercentile(bs, 97.5)), 5)]}
    out["B"] = B

    # ---- C
    C = {}

    def colsC(Q):
        cols = [Q["c24s"], Q["c24c"], Q["c12s"], Q["c12c"]]
        cols += bspline(Q["tsr"], [np.log1p(1), np.log1p(4), np.log1p(12)])
        cr = Q["crossed"]
        cols += [np.nan_to_num(cr), np.isnan(cr).astype(float), Q["sdur"]]
        return cols
    sleep = (P["delay"] >= 6 * H) & (P["delay"] < 36 * H)
    for head, pk in (("instant SM188", "i188"), ("instant SM187", "i187"), ("curve SM187", "c187")):
        C[head] = {"overall": crossfit(colsC, P, uid, nU, fold, pk),
                   "6h-36h": crossfit(colsC, P, uid, nU, fold, pk, mask=sleep),
                   "6h-36h crossed_rest": crossfit(colsC, P, uid, nU, fold, pk, mask=sleep & (P["crossed"] == 1))}
    out["C"] = C

    # ---- D (bias grid of SM188 instant vs real y over SM187 curve deciles x delay bins; variance ratio)
    D = {}
    dec = np.clip((np.argsort(np.argsort(P["c187"])) * 10) // len(y), 0, 9)
    eb = np.digitize(P["delay"], OWN_BINS)
    r = y - P["i188"]
    cells = {}
    worst = (0.0, None)
    for dd in range(10):
        for e in range(len(OWN_BINS) + 1):
            m = (dec == dd) & (eb == e)
            if m.sum() >= 1000:
                v = boot_mean(uid, nU, r, m)
                cells[f"dec{dd} delay{e}"] = v
                if abs(v["mean"]) > abs(worst[0]):
                    worst = (v["mean"], f"dec{dd} delay{e}")
    D["max_abs_bin_bias"] = {"cell": worst[1], "bias": worst[0], **cells.get(worst[1], {})}
    D["cells"] = cells
    D["variance_reduction_ratio"] = round(float(1 - np.var(P["i188"] - P["c187"]) / np.var(y - P["c187"])), 4)
    D["ll_curve_vs_y"] = round(float(ll(y, P["c187"]).mean()), 6)
    D["ll_i188_vs_y"] = round(float(ll(y, P["i188"]).mean()), 6)
    out["D"] = D
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "p0-diag.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"users": nU, "rows": out["rows"], "checks": out["checks"]}, indent=1))


if __name__ == "__main__":
    main()
