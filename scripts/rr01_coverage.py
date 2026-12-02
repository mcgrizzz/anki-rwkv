"""RR01 coverage analysis: where do scheduler-generated reviews sit, how well calibrated are FSRS-6 and RWKV Small there,
and what would uniform random insertion of not-yet-reviewed graduated cards observe?

Read-only on the dataset and the EX01 Small dumps. Per user writes one npz of per-review rows to OUT/rows/ and
per-user candidate rows to OUT/cand/. Aggregation is a separate step (rr01_report.py).

usage: nice -n 19 python -I scripts/rr01_coverage.py --users artifacts/ex/ex01/eval-users-732-fit.json --out <local dir> --workers 8
(per-review outputs stay on local disk; only aggregates from rr01_report.py are committed)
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
sys.path.insert(0, str(W / "wt/ex01/scripts"))
from ex01_curve import curve_logit  # noqa: E402

S_MIN, S_MAX = 0.001, 36500.0
N_DAYS_SAMPLED = 24
SEED = 20261201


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
    """FSRS-6 (srs-benchmark 'short': elapsed_days, same-day short-term) replay per card, vectorised over cards.
    Returns per row: S_before, D_before, R_pred (nan on first review), S_after."""
    n = len(df)
    decay = -w[20]
    factor = 0.9 ** (1 / decay) - 1
    card = df["card_id"].to_numpy()
    order = np.lexsort((np.arange(n), card))  # by card, then chronological
    c_sorted = card[order]
    starts = np.r_[0, np.flatnonzero(np.diff(c_sorted)) + 1]
    lens = np.diff(np.r_[starts, n])
    pos = np.arange(n) - np.repeat(starts, lens)  # index within card
    rating = df["rating"].to_numpy()[order].astype(np.float64)
    t = df["elapsed_days"].to_numpy()[order].astype(np.float64)
    S_b = np.full(n, np.nan); D_b = np.full(n, np.nan); R = np.full(n, np.nan); S_a = np.full(n, np.nan)
    S = np.zeros(len(starts)); D = np.zeros(len(starts))
    init_d = lambda g: w[4] - np.exp(w[5] * (g - 1)) + 1
    d0_easy = init_d(4.0)
    for k in range(lens.max()):
        alive = lens > k
        idx = starts[alive] + k
        g = rating[idx]; tt = t[idx]
        if k == 0:
            s_new = w[(g - 1).astype(int)]
            d_new = np.clip(init_d(g), 1, 10)
            S_a[idx] = np.clip(s_new, S_MIN, S_MAX)
            S[alive] = S_a[idx]; D[alive] = d_new
            continue
        s = S[alive]; d = D[alive]
        S_b[idx] = s; D_b[idx] = d
        tt = np.maximum(tt, 0)
        r = (1 + factor * tt / s) ** decay
        R[idx] = np.where(tt > 0, r, np.nan)
        short = tt < 1
        sinc_short = np.exp(w[17] * (g - 3 + w[18])) * s ** (-w[19])
        s_short = s * np.where(g >= 2, np.maximum(sinc_short, 1), sinc_short)
        hard = np.where(g == 2, w[15], 1.0); easy = np.where(g == 4, w[16], 1.0)
        s_succ = s * (1 + np.exp(w[8]) * (11 - d) * s ** (-w[9]) * (np.exp((1 - r) * w[10]) - 1) * hard * easy)
        s_fail = w[11] * d ** (-w[12]) * ((s + 1) ** w[13] - 1) * np.exp((1 - r) * w[14])
        s_fail = np.minimum(s_fail, s / np.exp(w[17] * w[18]))
        s_new = np.where(short, s_short, np.where(g > 1, s_succ, s_fail))
        dd = d + (-w[6] * (g - 3)) * (10 - d) / 9
        dd = w[7] * d0_easy + (1 - w[7]) * dd
        S[alive] = np.clip(s_new, S_MIN, S_MAX); D[alive] = np.clip(dd, 1, 10)
        S_a[idx] = S[alive]
    inv = np.empty(n, dtype=np.int64); inv[order] = np.arange(n)
    return S_b[inv], D_b[inv], R[inv], S_a[inv], pos[inv], factor, decay


def fisher_lnS(R, factor, decay):
    """Fisher information about ln S from one Bernoulli outcome with p = R(t; S) = (1 + f t/S)^decay."""
    R = np.clip(R, 1e-6, 1 - 1e-6)
    x = (R ** (1 / decay) - 1)  # = f t / S
    dR_dlnS = -decay * R * x / (1 + x)
    return dR_dlnS ** 2 / (R * (1 - R))


def one_user(args):
    user, w, out = args
    try:
        df = pd.read_parquet(DATA / "revlogs" / f"user_id={user}")
        df = df.reset_index(drop=True)
        n = len(df)
        th = np.arange(1, n + 1)
        S_b, D_b, Rf, S_a, pos, factor, decay = fsrs6_replay(df, w)
        day = df["day_offset"].to_numpy().astype(np.int64)
        card = df["card_id"].to_numpy()
        rating = df["rating"].to_numpy()
        state = df["state"].to_numpy()
        ed = df["elapsed_days"].to_numpy()
        # previous rating of the same card
        prev_rating = pd.Series(rating).groupby(card).shift(1).fillna(0).to_numpy().astype(np.int8)
        prev_state = pd.Series(state).groupby(card).shift(1).fillna(-1).to_numpy().astype(np.int8)
        n_card_reviews = pos  # answers before this one
        # user-level gap: days since the user's previous active day
        udays = np.unique(day)
        gap_by_day = dict(zip(udays, np.r_[0, np.diff(udays)]))
        user_gap = np.array([gap_by_day[x] for x in day], dtype=np.int32)
        first_of_day = np.r_[True, day[1:] != day[:-1]]
        first_today_card = ~pd.Series(day).groupby(card).shift(1).eq(pd.Series(day)).to_numpy()

        # RWKV Small curve (benchmark rows only)
        z = np.load(DUMP / f"{user}_{LABEL}_curve.npz")
        dth = z["review_th"].astype(np.int64)
        p_rwkv = np.full(n, np.nan); p_inst = np.full(n, np.nan)
        p_rwkv[dth - 1] = z["p_ahead"]; p_inst[dth - 1] = z["p_instant"]
        cols = z["cols"].astype(np.float64)
        row_of_th = np.full(n + 1, -1, dtype=np.int64); row_of_th[dth] = np.arange(len(dth))

        rows = dict(
            th=th.astype(np.int32), day=day.astype(np.int32), rating=rating.astype(np.int8), state=state.astype(np.int8),
            ed=ed.astype(np.int32), es=df["elapsed_seconds"].to_numpy().astype(np.int64),
            S=S_b.astype(np.float32), D=D_b.astype(np.float32), Rf=Rf.astype(np.float32),
            p_rwkv=p_rwkv.astype(np.float32), p_inst=p_inst.astype(np.float32),
            prev_rating=prev_rating, prev_state=prev_state, ncr=n_card_reviews.astype(np.int32),
            user_gap=user_gap, first_today_card=first_today_card, dur=df["duration"].to_numpy().astype(np.int32),
        )
        np.savez_compressed(Path(out) / "rows" / f"{user}.npz", **rows, factor=factor, decay=decay)

        # ---- candidate simulation: on sampled active days, graduated cards not reviewed that day
        rng = np.random.default_rng(SEED + user)
        # per card chronological review rows
        dfc = pd.DataFrame({"card": card, "day": day, "i": np.arange(n)})
        nxt_i = dfc.groupby("card")["i"].shift(-1).fillna(-1).to_numpy().astype(np.int64)
        # interday reviews in state 2 (review): the "next" event of an eligible card must be such a row
        sample_days = udays[udays > udays[0] + 30]
        if len(sample_days) == 0:
            return user, n, 0
        sample_days = rng.choice(sample_days, size=min(N_DAYS_SAMPLED, len(sample_days)), replace=False)
        cand = []
        # last row of each card before day d: rows i with day[i] < d and (nxt_i == -1 or day[nxt_i] >= d)
        has_next = nxt_i >= 0
        nday = np.where(has_next, day[np.maximum(nxt_i, 0)], np.iinfo(np.int64).max)
        for d in sample_days:
            m = (day < d) & (nday > d) & has_next  # card reviewed before d, next review strictly after d
            i = np.flatnonzero(m)
            j = nxt_i[i]
            ok = (state[j] == 2) & (rating[i] > 1) & ~np.isnan(S_a[i])  # next answer is a review-state answer; last was a pass
            i, j = i[ok], j[ok]
            if len(i) == 0:
                continue
            tcand = (d - day[i]).astype(np.float64)
            s = S_a[i]
            Rc = (1 + factor * tcand / s) ** decay
            frac = tcand / (day[j] - day[i])
            # RWKV curve at the candidate time, from the curve dumped at the next review (history up to the last review)
            rr = row_of_th[th[j]]
            have = rr >= 0
            pr = np.full(len(i), np.nan)
            if have.any():
                c = cols[rr[have]].copy()
                c[:, 0] = tcand[have] * 86400.0
                lg, _ = curve_logit(c, "power")
                pr[have] = 1 / (1 + np.exp(-lg))
            n_reviews_today = int((day == d).sum())
            cand.append(np.rec.fromarrays([
                np.full(len(i), d, np.int32), tcand.astype(np.float32), s.astype(np.float32), Rc.astype(np.float32),
                pr.astype(np.float32), frac.astype(np.float32), (day[j] - day[i]).astype(np.int32),
                Rf[j].astype(np.float32), p_rwkv[j].astype(np.float32), (rating[j] > 1).astype(np.int8),
                np.full(len(i), n_reviews_today, np.int32), pos[j].astype(np.int32),
            ], names="d,t,S,Rf,Rr,frac,actual_ivl,Rf_actual,Rr_actual,y_actual,n_today,ncr"))
        if cand:
            np.save(Path(out) / "cand" / f"{user}.npy", np.concatenate(cand))
        return user, n, sum(len(c) for c in cand)
    except Exception as e:  # report, don't hide
        return user, -1, repr(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    users = json.load(open(a.users))
    if isinstance(users, dict):
        users = users.get("users", list(users))
    users = [int(u) for u in users]
    if a.limit:
        users = users[: a.limit]
    params = load_params()
    out = Path(a.out); (out / "rows").mkdir(parents=True, exist_ok=True); (out / "cand").mkdir(exist_ok=True)
    jobs = [(u, params[u], str(out)) for u in users if u in params and (DUMP / f"{u}_{LABEL}_curve.npz").exists()]
    print(f"{len(jobs)} users with FSRS-6 params and Small dumps", flush=True)
    with Pool(a.workers) as pool:
        for k, (u, n, c) in enumerate(pool.imap_unordered(one_user, jobs)):
            print(k, u, n, c, flush=True)


if __name__ == "__main__":
    main()
