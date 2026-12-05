#!/usr/bin/env python
"""EX10 instant diagnostic (plan-instant-diag.md): where SM188 (the app's Big instant) and SM187 (Big two-head) lose
instant LogLoss on real outcomes, and which show-time information they leave unexploited. CPU only, developmental users.

Rows: the instant benchmark reviews (SM187's EX01 benchmark dump, review_th); features from the whole history, causal
(known when the card is shown). Readout: cross-fitted (2-fold users, default_rng(11)) logistic stacking on logit p of
the model, per feature block, Delta% of the summed benchmark instant LogLoss vs Platt (S1), paired user bootstrap.

usage: ex10_idiag.py --d187 DIR --d188 DIR --data DATA --time-data DATA_ID --out DIR [--workers 24]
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
DELAY = [60, 600, 3600, 86400, 7 * 86400, 30 * 86400]
DELAY_N = ["<1m", "1-10m", "10-60m", "1-24h", "1-7d", "7-30d", ">30d"]


def lg(p):
    p = np.clip(np.asarray(p, np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def running_mean_excl(x, window):
    """mean of the previous `window` values (exclusive), 0 and count 0 at the start."""
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    lo = np.maximum(i - window, 0)
    n = i - lo
    return np.where(n > 0, (c[i] - c[lo]) / np.maximum(n, 1), 0.0), n


def group_prev(keys, values):
    """value of the previous row with the same key (NaN if none), rows in time order."""
    import pandas as pd
    return pd.Series(values).groupby(keys).shift(1).to_numpy()


def one_user(args):
    d187, d188, data, user = args
    import pandas as pd
    from rwkv import extra_inputs as xi
    a = np.load(Path(d187) / f"{user}_{L187}.npz")
    b = np.load(Path(d188) / f"{user}_{L188}.npz")
    c = np.load(Path(d187) / f"{user}_{L187}_curve.npz")
    rev = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}",
                          columns=["card_id", "day_offset", "rating", "duration", "elapsed_days", "elapsed_seconds"])
    cp = Path(data) / "cards" / f"user_id={user}"
    cards = (pd.read_parquet(cp, columns=["card_id", "note_id", "deck_id"]) if cp.exists()
             else pd.DataFrame({"card_id": pd.Series(dtype="int64"), "note_id": pd.Series(dtype="float64"),
                                "deck_id": pd.Series(dtype="float64")}))   # no cards table: each card its own note
    n = len(rev)
    cid = rev["card_id"].to_numpy(); rat = rev["rating"].to_numpy().astype(np.int64)
    m = cards.drop_duplicates("card_id").set_index("card_id").reindex(cid)
    note = m["note_id"].fillna(-1 - pd.Series(cid)).to_numpy(); deck = m["deck_id"].fillna(-1).to_numpy()
    day = rev["day_offset"].to_numpy()
    es = rev["elapsed_seconds"].to_numpy().astype(np.float64); dur = rev["duration"].to_numpy().astype(np.float64)
    show_s = np.floor(np.maximum(es - dur / 1000.0, 0.0)); show_s[es == -1] = -1
    y = (rat > 1).astype(np.float64)
    pI = {k: np.full(n, np.nan) for k in ("188", "187", "c187")}
    for key, dd, f in (("188", b, "instant"), ("187", a, "instant"), ("c187", a, "ahead")):
        pI[key][dd[f"{f}_th"] - 1] = dd[f"{f}_p"]
    bench = np.zeros(n, bool); bench[c["review_th"] - 1] = True
    # check: the benchmark dump's p_instant is SM187's all-scope instant_p and its y the revlog's
    chk = float(np.nanmax(np.abs(pI["187"][c["review_th"] - 1] - c["p_instant"]))) if len(c["review_th"]) else 0.0
    chk_y = bool((y[c["review_th"] - 1] == c["y"]).all())
    k = pd.Series(np.zeros(n)).groupby(cid).cumcount().to_numpy()
    prev_rat = group_prev(cid, rat.astype(float))
    prev_surprise = group_prev(cid, y - np.nan_to_num(pI["188"], nan=0.5))
    prev_has_p = group_prev(cid, (~np.isnan(pI["188"])).astype(float))
    # user running: Again share of the previous 20 / 200 reviews, model residual over the previous 50 (SM188)
    ag20, _ = running_mean_excl(1 - y, 20); ag200, _ = running_mean_excl(1 - y, 200)
    res = np.where(np.isnan(pI["188"]), 0.0, y - np.nan_to_num(pI["188"], nan=0.0))
    res50, nres = running_mean_excl(res, 50)
    # same-note earlier the same day: count and Again share; deck running Again share (previous 20 of the deck)
    nd = pd.DataFrame({"note": note, "day": day, "again": 1 - y})
    g = nd.groupby(["note", "day"])
    note_n = g.cumcount().to_numpy().astype(float)
    note_ag = (g["again"].cumsum() - nd["again"]).to_numpy() / np.maximum(note_n, 1)
    dk = pd.DataFrame({"deck": deck, "again": 1 - y})
    deck_ag = dk.groupby("deck")["again"].transform(lambda s: s.shift(1).rolling(20, min_periods=1).mean()).fillna(0).to_numpy()
    show_ms, dms = xi._time_frame(data, user)
    sv = xi.session_values(show_ms, dms, rat)
    keep = bench & ~np.isnan(pI["188"]) & ~np.isnan(pI["187"])
    i = np.where(keep)[0]
    out = {"y": y[i], "p188": pI["188"][i], "p187": pI["187"][i], "pc187": pI["c187"][i],
           "ans": (k[i] + 1).astype(np.int32), "delay": show_s[i], "same_day": (rev["elapsed_days"].to_numpy()[i] == 0),
           "prev_rat": np.nan_to_num(prev_rat[i], nan=0).astype(np.int8),
           "surp": np.where(prev_has_p[i] == 1, prev_surprise[i], 0.0), "has_surp": (prev_has_p[i] == 1),
           "ag20": ag20[i], "ag200": ag200[i], "res50": res50[i], "nres": nres[i],
           "note_n": note_n[i], "note_ag": note_ag[i], "deck_ag": deck_ag[i],
           "sess_pos": np.asarray(sv["sm179_sess_pos"])[i], "sess_min": np.asarray(sv["sm179_sess_min"])[i],
           "sess_again": np.asarray(sv["sm179_sess_again"])[i], "gap": np.asarray(sv["sm179_gap"])[i]}
    return int(user), out, {"bench_rows": int(bench.sum()), "kept": int(len(i)), "check_p": chk, "check_y": chk_y}


BLOCKS = {
    "B1 card surprise (prev y - p, prev grade)": ["surp", "has_surp", "pr1", "pr2", "pr3", "pr4"],
    "B2 curve-head disagreement (SM187 curve at this delay)": ["dc", "has_c"],
    "B3 user recent outcomes and model residual": ["ag20", "ag200", "res50"],
    "B4 same-note earlier today, deck recent Again": ["note_n_l", "note_ag", "deck_ag"],
    "B5 session (already inputs)": ["sess_pos", "sess_min", "sess_again", "gap"],
    "B6 delay x review-kind cells": ["d0", "d1", "d2", "d3", "d4", "d5", "sd", "a1", "a2", "a3"],
}


def feats(P, z):
    f = {"z": z, "one": np.ones_like(z)}
    for r in (1, 2, 3, 4):
        f[f"pr{r}"] = (P["prev_rat"] == r).astype(float)
    f["surp"], f["has_surp"] = P["surp"], P["has_surp"].astype(float)
    hc = ~np.isnan(P["pc187"])
    f["dc"] = np.where(hc, lg(np.nan_to_num(P["pc187"], nan=0.5)) - z, 0.0); f["has_c"] = hc.astype(float)
    for c in ("ag20", "ag200", "res50", "note_ag", "deck_ag", "sess_pos", "sess_min", "sess_again", "gap"):
        f[c] = P[c].astype(float)
    f["note_n_l"] = np.log1p(P["note_n"])
    db = np.digitize(P["delay"], DELAY)
    for j in range(6):
        f[f"d{j}"] = (db == j).astype(float)
    f["sd"] = P["same_day"].astype(float)
    ab = np.digitize(P["ans"], [2, 4, 17, 128])
    for j in range(1, 4):
        f[f"a{j}"] = (ab == j).astype(float)
    return f


def design(P, sl, which, model):
    Q = {k: v[sl] for k, v in P.items()}
    z = lg(Q[f"p{model}"])
    f = feats(Q, z)
    cols = ["one", "z"]
    for b in which:
        cols += BLOCKS[b]
    return np.stack([f[c] for c in cols], 1)


def fit(P, idx, which, model, iters=15, ridge=1.0):
    X = design(P, idx, which, model); y = P["y"][idx]
    beta = np.zeros(X.shape[1]); beta[1] = 1.0
    for _ in range(iters):
        q = expit(X @ beta); w = q * (1 - q)
        H = (X * w[:, None]).T @ X + ridge * np.eye(len(beta)); g = X.T @ (y - q) - ridge * beta * 0
        step = np.linalg.solve(H, g); beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def boot(a, c, draws=2000):
    a, c = np.asarray(a, float), np.asarray(c, float)
    rng = np.random.default_rng(0); idx = rng.integers(0, len(a), size=(draws, len(a)))
    d = 100 * (a[idx].sum(1) / c[idx].sum(1) - 1)
    return {"pct": round(float(100 * (a.sum() / c.sum() - 1)), 4),
            "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}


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
        res = sorted(pool.map(one_user, [(a.d187, a.d188, a.data, u) for u in users], chunksize=2), key=lambda t: t[0])
    nU = len(res)
    P = {k: np.concatenate([r[1][k] for r in res]) for k in res[0][1]}
    uid = np.concatenate([np.full(len(r[1]["y"]), n) for n, r in enumerate(res)])
    checks = {"max_p_instant_mismatch": max(r[2]["check_p"] for r in res), "y_all_equal": all(r[2]["check_y"] for r in res),
              "bench_rows": sum(r[2]["bench_rows"] for r in res), "kept": sum(r[2]["kept"] for r in res)}
    y = P["y"]
    out = {"users": nU, "reviews": int(len(y)), "checks": checks}
    # slices: share of loss, mean LL, calibration-in-the-large, SM188 vs SM187
    ll188, ll187 = ll(y, P["p188"]), ll(y, P["p187"])
    db = np.digitize(P["delay"], DELAY); ab = np.digitize(P["ans"], [2, 4, 17, 128])
    sl = {"all": np.ones(len(y), bool)}
    for j, nm in enumerate(DELAY_N):
        sl[f"delay {nm}"] = db == j
    for j, nm in enumerate(["answer 1", "answers 2-3", "answers 4-16", "answers 17-127", "answers 128+"]):
        sl[nm] = ab == j
    sl["post-lapse"] = P["prev_rat"] == 1; sl["same day"] = P["same_day"]
    sl["session pos 1st"] = P["sess_pos"] == 0; sl["session pos 2-20"] = (P["sess_pos"] > 0) & (P["sess_pos"] <= np.log(21))
    sl["session pos >20"] = P["sess_pos"] > np.log(21)
    tot = ll188.sum()
    out["slices"] = {}
    for k, m in sl.items():
        S = np.bincount(uid[m], ll188[m], nU); C = np.bincount(uid[m], ll187[m], nU)
        Y = np.bincount(uid[m], y[m], nU); Pp = np.bincount(uid[m], P["p188"][m], nU); N = np.bincount(uid[m], minlength=nU)
        rng = np.random.default_rng(0); idx = rng.integers(0, nU, size=(2000, nU))
        cal = (Y[idx].sum(1) - Pp[idx].sum(1)) / np.maximum(N[idx].sum(1), 1)
        out["slices"][k] = {"reviews": int(m.sum()), "share_of_reviews": round(float(m.mean()), 4),
                            "share_of_sm188_loss": round(float(ll188[m].sum() / tot), 4),
                            "sm188_logloss": round(float(ll188[m].mean()), 5), "sm187_logloss": round(float(ll187[m].mean()), 5),
                            "sm188_vs_sm187": boot(S, C),
                            "sm188_mean_y_minus_p": round(float((y[m] - P["p188"][m]).mean()), 5),
                            "ci": [round(float(np.percentile(cal, 2.5)), 5), round(float(np.percentile(cal, 97.5)), 5)]}
    # stacking readout
    rng = np.random.default_rng(11)
    fold_u = np.zeros(nU, int); fold_u[rng.permutation(nU)[nU // 2:]] = 1
    fold = fold_u[uid]
    out["stacking"] = {}
    for model in ("188", "187"):
        specs = {"S1 Platt": []}
        for b in BLOCKS:
            specs[f"S1 + {b}"] = [b]
        specs["S1 + all blocks"] = list(BLOCKS)
        q = {s: np.empty(len(y)) for s in specs}
        coef = {}
        for f in (0, 1):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            for s, w in specs.items():
                beta = fit(P, tr, w, model)
                q[s][te] = expit(design(P, te, w, model) @ beta)
                coef[f"{s} | fit on fold {1 - f}"] = beta.round(4).tolist()
        base = np.bincount(uid, ll(y, P[f"p{model}"]), nU)
        pl = np.bincount(uid, ll(y, q["S1 Platt"]), nU)
        r = {"S1 Platt vs raw": boot(pl, base)}
        for s in specs:
            if s != "S1 Platt":
                r[f"{s} vs S1"] = boot(np.bincount(uid, ll(y, q[s]), nU), pl)
        out["stacking"][f"SM{model}"] = {"readout": r, "coefficients": coef}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "instant-diag.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"users": nU, "reviews": out["reviews"], "checks": checks,
                      "stacking": {k: v["readout"] for k, v in out["stacking"].items()}}, indent=1))


if __name__ == "__main__":
    main()
