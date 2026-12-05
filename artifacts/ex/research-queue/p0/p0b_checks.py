#!/usr/bin/env python
"""Prompt 0 follow-up checks (p0b, built by make_p0b.py from p0_diag.py); Prompt 0 diagnostics A-D (p0/plan.md) on the 732 set: SM187 / SM188 dumps from p0-score.sh, revlogs, cards and the
show-time export. CPU only. Every feature is causal: review k uses its own show time and reviews j < k only.

usage: p0b_checks.py --d187 DIR --d188 DIR --data DATA --time-data DATA_ID --out DIR [--workers 24]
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
    prev_c = s(P["c187"]).groupby(cid).shift(1).to_numpy()
    prev_p188 = s(P["i188"]).groupby(cid).shift(1).to_numpy()
    if cp.exists():
        cards_all = pd.read_parquet(cp, columns=["card_id", "note_id"]).drop_duplicates("card_id")
        size = cards_all.groupby("note_id")["card_id"].transform("size")
        nsz = s(size.to_numpy(), index=cards_all["card_id"].to_numpy()).reindex(cid).fillna(1).to_numpy()
    else:
        nsz = np.ones(n)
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
           "sdur": sess_med[i], "prev_c": prev_c[i], "prev_p188": prev_p188[i], "note_size": nsz[i]}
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


def per_user_circadian(P, uid, nU, pkey, ridge=10.0):
    """within-user, time-split: fit logit q = logit p + b0 + b.[c24s,c24c,c12s,c12c] on the user's first half of rows,
    evaluate on the second half; compared with an intercept-only per-user fit (isolates the circadian terms)."""
    bounds = np.searchsorted(uid, np.arange(nU + 1))
    lc, li, lr = np.zeros(nU), np.zeros(nU), np.zeros(nU)
    for u in range(nU):
        s0, s1 = bounds[u], bounds[u + 1]
        n = s1 - s0
        if n < 400:
            continue
        h = s0 + n // 2
        z = lg(P[pkey][s0:s1]); y = P["y"][s0:s1]
        F = np.stack([np.ones(n), P["c24s"][s0:s1], P["c24c"][s0:s1], P["c12s"][s0:s1], P["c12c"][s0:s1]], 1)
        for k, cols in ((0, 1), (1, 5)):
            X = F[:, :cols]; beta = np.zeros(cols)
            tr = slice(0, n // 2)
            for _ in range(15):
                q = expit(z[tr] + X[tr] @ beta); w = q * (1 - q)
                Hm = (X[tr] * w[:, None]).T @ X[tr] + ridge * np.eye(cols)
                step = np.linalg.solve(Hm, X[tr].T @ (y[tr] - q) - ridge * beta)
                beta += step
                if np.abs(step).max() < 1e-8:
                    break
            te = slice(n // 2, n)
            v = ll(y[te], expit(z[te] + X[te] @ beta)).sum()
            if k == 0:
                li[u] = v
            else:
                lc[u] = v
        lr[u] = ll(P["y"][h:s1], P[pkey][h:s1]).sum()
    used = lr > 0
    return {"users": int(used.sum()), "intercept_vs_raw": boot_ratio(li[used], lr[used]),
            "circadian_vs_intercept": boot_ratio(lc[used], li[used])}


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
    out = {"users": nU, "rows": int(len(y))}
    rng = np.random.default_rng(12)
    fu = np.zeros(nU, int); fu[rng.permutation(nU)[nU // 2:]] = 1
    fold = fu[uid]

    # (A) multi-card notes; the sibling cells for every head
    multi = P["note_size"] > 1
    out["A_share_rows_multi_card_note"] = round(float(multi.mean()), 4)
    out["A_share_rows_dt_note_defined"] = round(float((~np.isnan(P["dt_note"])).mean()), 4)
    own = np.digitize(P["delay"], OWN_BINS)
    nb = np.where(np.isnan(P["dt_note"]), 4, np.digitize(P["dt_note"], NOTE_BINS))
    names = ["<10m", "10m-6h", "6h-7d", ">7d", "none"]
    cells = {}
    for o in (5, 6):
        for b in range(5):
            m = (own == o) & (nb == b)
            if m.sum() >= 1000:
                cells[f"own{'30-90d' if o == 5 else '>90d'} note{names[b]}"] = {
                    h: boot_mean(uid, nU, y - P[k], m) for h, k in (("SM188 instant", "i188"), ("SM187 instant", "i187"),
                                                                     ("SM187 curve", "c187"))}
    out["A_long_gap_cells_by_dt_note"] = cells
    out["A_rows_own_gt30d"] = int((own >= 5).sum())

    # (B) contextual slump vs fresh, prev_p_imm - prev_p_curve, matched on lapses x delay x prev_p_curve quintile
    sel = (P["delay"] >= 7 * 24 * H) & (P["prev_rat"] == 1) & ~np.isnan(P["prev_p"]) & ~np.isnan(P["prev_c"])
    B = {}
    for teacher, pk in (("prev SM187 instant", "prev_p"), ("prev SM188 instant", "prev_p188")):
        dlt = P[pk] - P["prev_c"]
        slump, fresh = sel & (dlt < -0.15), sel & (dlt > 0.05)
        q = np.digitize(P["prev_c"], [0.6, 0.75, 0.85, 0.92])
        stratum = (np.minimum(P["lapses"], 3).astype(int) * 4 + np.digitize(P["delay"], [14 * 24 * H, 30 * 24 * H, 90 * 24 * H])) * 5 + q
        for head, hk in (("SM188 instant", "i188"), ("SM187 instant", "i187"), ("SM187 curve", "c187")):
            r = y - P[hk]
            S = np.zeros((nU, 80, 2)); N = np.zeros((nU, 80, 2))
            for g, m in ((0, fresh), (1, slump)):
                np.add.at(S, (uid[m], stratum[m], g), r[m]); np.add.at(N, (uid[m], stratum[m], g), 1)

            def stat(Ss, Nn):
                mu = Ss / np.maximum(Nn, 1); w = np.minimum(Nn[..., 0], Nn[..., 1]); ok = w > 0
                return float(((mu[..., 1] - mu[..., 0]) * w)[ok].sum() / w[ok].sum()) if ok.any() else np.nan
            pt = stat(S.sum(0), N.sum(0))
            idx = np.random.default_rng(0).integers(0, nU, size=(2000, nU))
            bs = np.array([stat(S[ix].sum(0), N[ix].sum(0)) for ix in idx])
            B[f"{teacher} | {head}"] = {"n_slump": int(slump.sum()), "n_fresh": int(fresh.sum()),
                                        "resid_slump": round(float(r[slump].mean()), 5), "resid_fresh": round(float(r[fresh].mean()), 5),
                                        "matched_diff_slump_minus_fresh": round(pt, 5),
                                        "ci": [round(float(np.nanpercentile(bs, 2.5)), 5), round(float(np.nanpercentile(bs, 97.5)), 5)]}
    out["B_slump_vs_fresh"] = B

    # (C) single features and per-user circadian, SM188 instant (and SM187 curve for reference)
    singles = {
        "circadian (4 cols)": lambda Q: [Q["c24s"], Q["c24c"], Q["c12s"], Q["c12c"]],
        "time_since_rest": lambda Q: bspline(Q["tsr"], [np.log1p(1), np.log1p(4), np.log1p(12)]),
        "crossed_rest": lambda Q: [np.nan_to_num(Q["crossed"]), np.isnan(Q["crossed"]).astype(float)],
        "sess_log_dur_z": lambda Q: [Q["sdur"]],
    }
    C = {}
    for head, pk in (("SM188 instant", "i188"), ("SM187 curve", "c187")):
        C[head] = {nm: crossfit(fn, P, uid, nU, fold, pk)["extras_vs_platt"] for nm, fn in singles.items()}
        C[head]["per-user circadian (time split within user)"] = per_user_circadian(P, uid, nU, pk)
    out["C_singles_and_per_user"] = C
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "p0b-checks.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
