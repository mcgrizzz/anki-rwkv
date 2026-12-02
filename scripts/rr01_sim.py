"""RR01 v2 simulation, pass 1: per user, the observation sets that early insertion (E1) and randomized interval
assignment (E2) would produce, using only information available at decision time.

Past-only eligibility (fixes v1, which defined the pool from each card's *next* review):
- The scheduled interval is not in anki-revlogs-10k. Proxy: I_hat = max(1, round(c_u(d) * S_after)), where S_after
  is the FSRS-6 stability after the card's last answer and c_u(d) is the median of elapsed/S_before over the user's
  graduated interday reviews *before* day d (the user's own scheduling policy so far). Validated against real
  ivl/lastIvl on a full collection by rr01_proxy_check.py.
- A card is E1-eligible on day d when its last answer before d was a pass in state 2/3/4 and last_day + I_hat > d.
  No future row is consulted for eligibility. Unknown later suspension/deletion is ignored (eligible as far as
  known at d).
- E2 opportunities: every passed graduated review (state 2, rating > 1). The baseline interval is I_hat from the
  same proxy; variants multiply it.
- RWKV Small curve parameters for a card's state after an answer are the curve dumped at the card's *next*
  benchmark row (the curve is a function of history up to that answer). Their availability depends on the future
  (a later benchmark review must exist), so RWKV metrics are reported on that subset, next to the FSRS metrics of
  the same subset.

With --schedule DIR (rr01_raw_schedule.py sidecars from anki-revlogs-10k-raw), the real scheduled interval replaces
the proxy: revlog.ivl of the card's last answer (days, > 0) defines E1 eligibility (last_day + ivl > d) and the
E2 base interval; the proxy is still stored (e1_ihat_proxy, e2_ihat_proxy) for comparison.

Writes OUT/<user>.npz. usage: nice -n 19 python -I rr01_sim.py --users U.json --out DIR --workers 8
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

W = Path("/mnt/bulk/ML/anki-rwkv-work")
DATA = W / "anki-rwkv/data/anki-revlogs-10k"
DUMP = W / "dumps/ex01/small-screen732"
LABEL = "sm118-e26-dec2ep32k-t91s2_w8+s8@e2s-query"
FSRS_PARAMS = W / "refs/srs-benchmark/result/FSRS-6-short.jsonl"
S_MIN, S_MAX = 0.001, 36500.0
N_DAYS = 24
PER_DAY_E1, MAX_E2, MAX_ORD = 300, 3000, 3000
N_GRID = 60             # days at which the causal c_u is evaluated
MIN_HISTORY = 50          # graduated reviews before d needed to estimate c_u(d)
SEED = 20261202


def load_params():
    out = {}
    with open(FSRS_PARAMS) as f:
        for line in f:
            r = json.loads(line)
            p = r.get("parameters", {})
            if p:
                out[int(r["user"])] = np.array(next(iter(p.values())), dtype=np.float64)
    return out


def fsrs6_replay(df, w):
    """FSRS-6 short-term replay (srs-benchmark rules). Per row: S_before, D_before, R (nan on first/same-day),
    S_after, D_after."""
    n = len(df)
    decay = -w[20]
    factor = 0.9 ** (1 / decay) - 1
    card = df["card_id"].to_numpy()
    order = np.lexsort((np.arange(n), card))
    c_sorted = card[order]
    starts = np.r_[0, np.flatnonzero(np.diff(c_sorted)) + 1]
    lens = np.diff(np.r_[starts, n])
    rating = df["rating"].to_numpy()[order].astype(np.float64)
    t = df["elapsed_days"].to_numpy()[order].astype(np.float64)
    S_b, D_b, R, S_a, D_a = (np.full(n, np.nan) for _ in range(5))
    S = np.zeros(len(starts)); D = np.zeros(len(starts))
    init_d = lambda g: w[4] - np.exp(w[5] * (g - 1)) + 1  # noqa: E731
    d0_easy = init_d(4.0)
    for k in range(lens.max()):
        alive = lens > k
        idx = starts[alive] + k
        g = rating[idx]
        if k == 0:
            S[alive] = np.clip(w[(g - 1).astype(int)], S_MIN, S_MAX); D[alive] = np.clip(init_d(g), 1, 10)
            S_a[idx] = S[alive]; D_a[idx] = D[alive]
            continue
        s = S[alive]; d = D[alive]
        S_b[idx] = s; D_b[idx] = d
        tt = np.maximum(t[idx], 0)
        r = (1 + factor * tt / s) ** decay
        R[idx] = np.where(tt > 0, r, np.nan)
        sinc = np.exp(w[17] * (g - 3 + w[18])) * s ** (-w[19])
        s_short = s * np.where(g >= 2, np.maximum(sinc, 1), sinc)
        hard = np.where(g == 2, w[15], 1.0); easy = np.where(g == 4, w[16], 1.0)
        s_succ = s * (1 + np.exp(w[8]) * (11 - d) * s ** (-w[9]) * (np.exp((1 - r) * w[10]) - 1) * hard * easy)
        s_fail = np.minimum(w[11] * d ** (-w[12]) * ((s + 1) ** w[13] - 1) * np.exp((1 - r) * w[14]),
                            s / np.exp(w[17] * w[18]))
        S[alive] = np.clip(np.where(tt < 1, s_short, np.where(g > 1, s_succ, s_fail)), S_MIN, S_MAX)
        dd = d + (-w[6] * (g - 3)) * (10 - d) / 9
        D[alive] = np.clip(w[7] * d0_easy + (1 - w[7]) * dd, 1, 10)
        S_a[idx] = S[alive]; D_a[idx] = D[alive]
    inv = np.empty(n, dtype=np.int64); inv[order] = np.arange(n)
    return S_b[inv], D_b[inv], R[inv], S_a[inv], D_a[inv]


SCHED = None


def one_user(args):
    user, w, out = args
    try:
        rng = np.random.default_rng(SEED + user)
        df = pd.read_parquet(DATA / "revlogs" / f"user_id={user}").reset_index(drop=True)
        n = len(df)
        th = np.arange(1, n + 1)
        S_b, D_b, Rf, S_a, D_a = fsrs6_replay(df, w)
        day = df["day_offset"].to_numpy().astype(np.int64)
        card = df["card_id"].to_numpy().astype(np.int64)
        rating = df["rating"].to_numpy().astype(np.int64)
        state = df["state"].to_numpy().astype(np.int64)
        ed = df["elapsed_days"].to_numpy().astype(np.int64)
        # next row of the same card (for the dumped curve only)
        nxt = pd.Series(np.arange(n)).groupby(card).shift(-1).fillna(-1).to_numpy().astype(np.int64)
        z = np.load(DUMP / f"{user}_{LABEL}_curve.npz")
        dth = z["review_th"].astype(np.int64)
        row_of_th = np.full(n + 2, -1, dtype=np.int64); row_of_th[dth] = np.arange(len(dth))
        cols = z["cols"].astype(np.float32)
        p_rwkv = np.full(n, np.nan, np.float32); p_rwkv[dth - 1] = z["p_ahead"]
        # curve after row i = dump row of the card's next review (if a benchmark row)
        curve_row = np.where(nxt >= 0, row_of_th[np.where(nxt >= 0, th[np.maximum(nxt, 0)], n + 1)], -1)

        ivl_real = None
        if SCHED is not None:
            sc = pd.read_parquet(Path(SCHED) / f"user_id={user}.parquet")
            assert len(sc) == n and (sc["review_th"].to_numpy() == th).all()
            iv = sc["ivl"].to_numpy().astype(np.float64)
            ivl_real = np.where(iv > 0, iv, np.nan)
        grad_iday = (state == 2) & (ed >= 1) & ~np.isnan(S_b)
        ratio = np.where(grad_iday, ed / np.where(np.isnan(S_b), 1, S_b), np.nan)
        # causal c_u(d): median ratio of graduated reviews before day d (prefix medians at sampled days)
        udays = np.unique(day)
        rows_per_day = pd.Series(np.ones(n)).groupby(day).sum()
        cand_days = udays[(udays > udays[0] + 30)]
        if len(cand_days) == 0:
            return user, 0, "short"
        days = np.sort(rng.choice(cand_days, size=min(N_DAYS, len(cand_days)), replace=False))

        # per-card chronological order for "last row before d" (vectorised searchsorted on (card, day) keys)
        order = np.lexsort((np.arange(n), card))
        c_sorted, d_sorted = card[order], day[order]
        starts = np.r_[0, np.flatnonzero(np.diff(c_sorted)) + 1]
        cidx = np.cumsum(np.r_[True, c_sorted[1:] != c_sorted[:-1]]) - 1
        key = cidx.astype(np.int64) * (1 << 32) + d_sorted
        passed = (rating > 1) & np.isin(state, [2, 3, 4]) & ~np.isnan(S_a)
        if ivl_real is not None:
            passed &= ~np.isnan(ivl_real)
        # causal c_u on a grid of days: median ratio of the user's graduated interday reviews strictly before
        gi = np.flatnonzero(grad_iday)
        gdays, gratio = day[gi], ratio[gi]
        grid = np.unique(np.quantile(udays, np.linspace(0, 1, N_GRID)).astype(np.int64))
        grid_cu = np.array([np.median(gratio[gdays < g]) if (gdays < g).sum() >= MIN_HISTORY else np.nan for g in grid])

        def c_u_at(dd):
            k = np.searchsorted(grid, dd, side="right") - 1
            return np.where(k >= 0, grid_cu[np.maximum(k, 0)], np.nan)

        e1 = []
        for d in days:
            c_u = float(c_u_at(np.array([d]))[0])
            if np.isnan(c_u):
                continue
            ks = np.arange(len(starts), dtype=np.int64)
            pos = np.searchsorted(key, ks * (1 << 32) + d, side="left") - 1
            has = pos >= starts
            i = order[pos[has]]
            ok = passed[i]
            i = i[ok]
            ihat_proxy = np.maximum(1, np.round(c_u * S_a[i]))
            ihat = ihat_proxy if ivl_real is None else ivl_real[i]
            due = day[i] + ihat
            elig = due > d
            t = (d - day[i]).astype(np.float64)
            n_rev_today = int(rows_per_day.get(d, 0))
            pool = int(elig.sum())
            n_due = int((~elig).sum())
            if pool == 0:
                continue
            j = i[elig]
            take = j if len(j) <= PER_DAY_E1 else rng.choice(j, size=PER_DAY_E1, replace=False)
            sel = np.isin(i, take) & elig
            e1.append(dict(d=np.full(sel.sum(), d), i=i[sel], t=t[sel], ihat=ihat[sel], ihat_proxy=ihat_proxy[sel],
                           c_u=np.full(sel.sum(), c_u),
                           pool=np.full(sel.sum(), pool), n_due=np.full(sel.sum(), n_due),
                           n_today=np.full(sel.sum(), n_rev_today)))
        if not e1:
            return user, 0, "no-e1"
        E1 = {k: np.concatenate([x[k] for x in e1]) for k in e1[0]}

        # E2 opportunities: passed graduated reviews with a c_u estimate at their day
        opp = np.flatnonzero(grad_iday & (rating > 1) & ~np.isnan(S_a)
                             & (True if ivl_real is None else ~np.isnan(ivl_real)))
        opp = opp[day[opp] > udays[0] + 30]
        if len(opp) > MAX_E2:
            opp = np.sort(rng.choice(opp, size=MAX_E2, replace=False))
        cu_opp = c_u_at(day[opp])
        ok = ~np.isnan(cu_opp)
        opp, cu_opp = opp[ok], cu_opp[ok]
        ihat_opp_proxy = np.maximum(1, np.round(cu_opp * S_a[opp]))
        ihat_opp = ihat_opp_proxy if ivl_real is None else ivl_real[opp]

        # ordinary reference sample: graduated interday reviews as observed
        ordi = np.flatnonzero(grad_iday & (day > udays[0] + 30))
        if len(ordi) > MAX_ORD:
            ordi = np.sort(rng.choice(ordi, size=MAX_ORD, replace=False))

        def curve(ix):
            r = curve_row[ix]
            out = np.full((len(ix), cols.shape[1]), np.nan, np.float32)
            have = r >= 0
            out[have] = cols[r[have]]
            return out

        np.savez_compressed(
            Path(out) / f"{user}.npz", w=w,
            e1_t=E1["t"].astype(np.float32), e1_S=S_a[E1["i"]].astype(np.float32), e1_D=D_a[E1["i"]].astype(np.float32),
            e1_ihat=E1["ihat"].astype(np.float32), e1_ihat_proxy=E1["ihat_proxy"].astype(np.float32), e1_d=E1["d"].astype(np.int32), e1_pool=E1["pool"].astype(np.int32),
            e1_ndue=E1["n_due"].astype(np.int32), e1_ntoday=E1["n_today"].astype(np.int32),
            e1_curve=curve(E1["i"]),
            e2_S=S_a[opp].astype(np.float32), e2_D=D_a[opp].astype(np.float32), e2_ihat=ihat_opp.astype(np.float32),
            e2_ihat_proxy=ihat_opp_proxy.astype(np.float32),
            e2_actual=np.where(nxt[opp] >= 0, day[np.maximum(nxt[opp], 0)] - day[opp], -1).astype(np.int32),
            e2_curve=curve(opp),
            o_t=ed[ordi].astype(np.float32), o_S=S_b[ordi].astype(np.float32), o_D=D_b[ordi].astype(np.float32),
            o_y=(rating[ordi] > 1).astype(np.int8), o_prwkv=p_rwkv[ordi],
            o_cu=c_u_at(day[ordi]).astype(np.float32), o_Sa_prev=np.full(len(ordi), np.nan, np.float32),
        )
        return user, n, int(len(E1["t"]))
    except Exception as e:  # noqa: BLE001
        return user, -1, repr(e)[:300]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--schedule", default="", help="rr01_raw_schedule.py sidecar dir: use the real scheduled interval")
    a = ap.parse_args()
    users = json.load(open(a.users))
    users = [int(u) for u in (users.get("users", users) if isinstance(users, dict) else users)]
    if a.limit:
        users = users[: a.limit]
    global SCHED
    SCHED = a.schedule or None
    params = load_params()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    jobs = [(u, params[u], a.out) for u in users if u in params and (DUMP / f"{u}_{LABEL}_curve.npz").exists()]
    print(f"{len(jobs)} users", flush=True)
    with Pool(a.workers) as pool:
        for k, res in enumerate(pool.imap_unordered(one_user, jobs)):
            print(k, *res, flush=True)


if __name__ == "__main__":
    main()
