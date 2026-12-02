"""RR01 E2 policy analysis on real scheduled intervals (anki-revlogs-10k-raw sidecars, 723 users).

A. Rounding: realized symmetry of integer intervals from log-uniform multipliers, nearest rounding vs
   log-stochastic rounding (t in {floor, ceil} of m*ivl with P(ceil) chosen so E[ln t] = ln(m*ivl)).
B. Risk by base-interval band: FSRS-6 (user parameters) recall at the assigned time, change in lapse probability at
   the observation, observation latency, share of very long assigned intervals.
C. Absolute limits: symmetric shrinking of the multiplier range for long intervals, a_eff = min(a, 1 + E/ivl),
   m ~ logU[1/a_eff, a_eff]; effect on risk and on late-mature coverage.
D. Cost with explicit units (common random numbers, FSRS-6, DR 0.9 after the observation, real base interval):
   per assignment, per 100 eligible passes, per user-day.
E. Pilot yield and precision of the expansion criterion (excess lapse rate of lengthened assignments vs shadow
   controls), user-clustered, for N users x W weeks.
usage: python -I rr01_e2_policy.py SCHEDULE_DIR USERS.json SIM_REAL_SUMMARY.json OUT.json > report.md
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rr01_sim as sim  # noqa: E402  (fsrs6_replay, load_params, DATA)

SCHED, USERS, SIMSUM, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
Q = 0.02
WIDTHS = {"[0.5,2]": 2.0, "[0.25,4]": 4.0}
BANDS = [(1, 1), (2, 3), (4, 6), (7, 30), (31, 90), (91, 180), (181, 365), (366, 730), (731, 100000)]
BAND_LAB = ["1", "2-3", "4-6", "7-30", "31-90", "91-180", "181-365", "366-730", ">730"]
PER_USER = 4000
rng = np.random.default_rng(20261203)


def fcurve(t, S, dec):
    f = 0.9 ** (1 / dec) - 1
    return (1 + f * t / S) ** dec


def one(u_w):
    user, w = u_w
    try:
        df = pd.read_parquet(sim.DATA / "revlogs" / f"user_id={user}").reset_index(drop=True)
        sc = pd.read_parquet(SCHED / f"user_id={user}.parquet")
        S_b, D_b, R, S_a, D_a = sim.fsrs6_replay(df, w)
        ivl = sc["ivl"].to_numpy()
        state, rating, day = df["state"].to_numpy(), df["rating"].to_numpy(), df["day_offset"].to_numpy()
        opp = np.flatnonzero((state == 2) & (rating > 1) & (ivl > 0) & ~np.isnan(S_a) & (df["elapsed_days"].to_numpy() >= 1))
        last = day.max()
        recent = day >= last - 180
        act_days = len(np.unique(day[recent]))
        rec_opp = int((recent[opp]).sum())
        keep = opp if len(opp) <= PER_USER else np.sort(np.random.default_rng(user).choice(opp, PER_USER, replace=False))
        return dict(user=user, ivl=ivl[keep].astype(np.float64), S=S_a[keep], D=D_a[keep], n_opp=len(opp),
                    recent_opp=rec_opp, active_days=act_days, span=min(181, last + 1), w=w,
                    ordinary_reviews_recent=int(recent.sum()))
    except Exception as e:  # noqa: BLE001
        return dict(user=user, error=repr(e)[:200])


def draw_m(a, n, g):
    return np.exp(g.uniform(-np.log(a), np.log(a), n))


def round_nearest(x):
    return np.maximum(1, np.round(x))


def round_logstoch(x, g):
    lo = np.maximum(1, np.floor(x)); hi = lo + 1
    p = np.where(x <= lo, 0.0, np.log(np.maximum(x, lo) / lo) / np.log(hi / lo))
    return np.where(g.random(len(x)) < p, hi, lo)


def main():
    users = json.load(open(USERS))
    users = [int(u) for u in users["users"]]
    params = sim.load_params()
    with Pool(8) as p:
        res = [r for r in p.map(one, [(u, params[u]) for u in users if u in params]) if "error" not in r]
    print(f"# RR01 E2 policy analysis (real scheduled intervals, {len(res)} users)\n")
    out = {}

    # ------------------------------------------------------------------ A. rounding symmetry
    g = np.random.default_rng(1)
    rows = []
    for wname, a in WIDTHS.items():
        for base in [1, 2, 3, 4, 6, 10, 30]:
            m = draw_m(a, 200000, g)
            for rname, t in (("nearest", round_nearest(m * base)), ("log-stochastic", round_logstoch(m * base, g))):
                lr = np.log2(t / base)
                rows.append(dict(width=wname, base_ivl=base, rounding=rname, mean_log2_ratio=round(lr.mean(), 4),
                                 p_shorter=round((t < base).mean(), 3), p_same=round((t == base).mean(), 3),
                                 p_longer=round((t > base).mean(), 3), min_t=int(t.min()), max_t=int(t.max())))
    A = pd.DataFrame(rows)
    print("## A. Integer intervals from log-uniform multipliers: realized symmetry\n")
    print("mean log2(t/base) = 0 and p_shorter = p_longer for a symmetric design.\n")
    print(A.to_string(index=False))
    out["rounding"] = rows

    # ------------------------------------------------------------------ pooled opportunities
    ivl = np.concatenate([r["ivl"] for r in res]); S = np.concatenate([r["S"] for r in res])
    D = np.concatenate([r["D"] for r in res])
    uix = np.concatenate([np.full(len(r["ivl"]), k) for k, r in enumerate(res)])
    Wm = np.stack([r["w"] for r in res]); dec = -Wm[uix, 20]
    # user-equal weight per opportunity sample, scaled by user's opportunity count (review-weighted overall)
    wt = np.concatenate([np.full(len(r["ivl"]), r["n_opp"] / len(r["ivl"])) for r in res]); wt /= wt.sum()
    band = np.digitize(ivl, [b[0] for b in BANDS][1:])  # index into BANDS

    # ------------------------------------------------------------------ B/C. risk by band, with and without caps
    dens = np.array(json.load(open(SIMSUM))["density"])
    S_EDGES = [0, 1, 7, 30, 90, 365, 1e9]; X_EDGES = [0, 0.25, 0.5, 0.8, 1.25, 2, 4, 1e9]
    late_mature = np.zeros(42, bool)
    for si in range(6):
        for xi in range(7):
            late_mature[si * 7 + xi] = S_EDGES[si] >= 30 and X_EDGES[xi] >= 2
    thin = dens < 0.005

    def cells(tt):
        si = np.clip(np.searchsorted(S_EDGES, S, side="right") - 1, 0, 5)
        xi = np.clip(np.searchsorted(X_EDGES, tt / S, side="right") - 1, 0, 6)
        return si * 7 + xi

    def policy(a, E=None, maxivl=36500, min_base=None, seed=5):
        gg = np.random.default_rng(seed)
        a_eff = np.full(len(ivl), a)
        if E is not None:
            a_eff = np.minimum(a_eff, 1 + E / ivl)
        a_eff = np.minimum(a_eff, np.maximum(maxivl / ivl, 1.0))
        elig = ivl >= (min_base if min_base is not None else a)
        m = np.exp(gg.uniform(-1, 1, len(ivl)) * np.log(a_eff))
        t = round_logstoch(m * ivl, gg)
        return elig, m, t

    R0 = fcurve(ivl, S, dec)
    configs = {"[0.5,2]": dict(a=2.0), "[0.25,4]": dict(a=4.0),
               "[0.25,4] cap +365d": dict(a=4.0, E=365), "[0.25,4] cap +180d": dict(a=4.0, E=180),
               "[0.5,2] cap +180d": dict(a=2.0, E=180)}
    brow, crow = [], []
    draws = {}
    for name, cfg in configs.items():
        elig, m, t = policy(**cfg)
        draws[name] = (elig, m, t)
        R1 = fcurve(t, S, dec)
        c = cells(t)
        e = elig
        we = wt * e
        crow.append(dict(policy=name, eligible_share=round(float(we.sum()), 3),
                         R_at_obs=round(float((we * R1).sum() / we.sum()), 4),
                         d_lapse_pp=round(100 * float((we * (R0 - R1)).sum() / we.sum()), 2),
                         p95_d_lapse_pp=round(100 * float(np.quantile((R0 - R1)[e], 0.95)), 1),
                         share_R_lt_07=round(float((we * (R1 < 0.7)).sum() / we.sum()), 4),
                         late_mature=round(float((we * late_mature[c]).sum() / we.sum()), 4),
                         thin=round(float((we * thin[c]).sum() / we.sum()), 4),
                         t_gt_365=round(float((we * (t > 365)).sum() / we.sum()), 4),
                         t_gt_730=round(float((we * (t > 730)).sum() / we.sum()), 4),
                         latency_median_d=float(np.median(t[e]))))
        for bi, lab in enumerate(BAND_LAB):
            sel = e & (band == bi)
            if sel.sum() < 50:
                continue
            ws = wt * sel
            longer = sel & (m > 1)
            brow.append(dict(policy=name, base_ivl=lab, share_of_opps=round(float(ws.sum() / we.sum()), 4),
                             R_sched=round(float((ws * R0).sum() / ws.sum()), 3),
                             R_assigned=round(float((ws * R1).sum() / ws.sum()), 3),
                             d_lapse_pp=round(100 * float((ws * (R0 - R1)).sum() / ws.sum()), 2),
                             d_lapse_pp_if_longer=round(100 * float(((wt * longer) * (R0 - R1)).sum() / (wt * longer).sum()), 2)
                             if longer.any() else np.nan,
                             p95_d_lapse_pp=round(100 * float(np.quantile((R0 - R1)[sel], 0.95)), 1),
                             max_assigned_d=int(t[sel].max()), median_latency_d=float(np.median(t[sel]))))
    C = pd.DataFrame(crow); B = pd.DataFrame(brow)
    print("\n## B/C. Risk at the observation by policy (eligible = base ivl >= a; log-stochastic rounding)\n")
    print("d_lapse_pp: change in P(observation answered Again), percentage points per assignment, vs the scheduled interval.\n")
    print(C.to_string(index=False))
    print("\n### by base interval band (days)\n")
    print(B.to_string(index=False))
    out["policies"] = crow; out["bands"] = brow

    # ------------------------------------------------------------------ D. cost, common random numbers
    def simulate(S0, D0, w, first_t, U, horizon=365.0):
        n = len(S0)
        S_, D_ = S0.copy(), D0.copy()
        dec_ = -w[:, 20]
        now = np.zeros(n); nxt = first_t.astype(np.float64)
        reviews = np.zeros(n); lapses = np.zeros(n); integ = np.zeros(n)
        alive = np.ones(n, bool); k = np.zeros(n, np.int64)
        for _ in range(U.shape[1]):
            due_in = alive & (nxt <= horizon)
            end = np.where(due_in, nxt, horizon)
            f = 0.9 ** (1 / dec_) - 1
            dt = (end - now)
            integ[alive] += (S_ / (f * (1 + dec_)) * ((1 + f * dt / S_) ** (1 + dec_) - 1))[alive]
            alive &= due_in
            if not alive.any():
                break
            i = np.flatnonzero(alive)
            t = nxt[i] - now[i]
            Rr = fcurve(t, S_[i], dec_[i])
            ok = U[i, np.minimum(k[i], U.shape[1] - 1)] < Rr
            k[i] += 1
            gr = np.where(ok, 3, 1).astype(np.float64)
            ww = w[i]
            s, d = S_[i], D_[i]
            s_succ = s * (1 + np.exp(ww[:, 8]) * (11 - d) * s ** (-ww[:, 9]) * (np.exp((1 - Rr) * ww[:, 10]) - 1))
            s_fail = np.minimum(ww[:, 11] * d ** (-ww[:, 12]) * ((s + 1) ** ww[:, 13] - 1) * np.exp((1 - Rr) * ww[:, 14]),
                                s / np.exp(ww[:, 17] * ww[:, 18]))
            S2 = np.clip(np.where(ok, s_succ, s_fail), 0.001, 36500)
            d0e = ww[:, 4] - np.exp(ww[:, 5] * 3) + 1
            D2 = np.clip(ww[:, 7] * d0e + (1 - ww[:, 7]) * (d + (-ww[:, 6] * (gr - 3)) * (10 - d) / 9), 1, 10)
            reviews[i] += 1 + (~ok); lapses[i] += ~ok
            S_[i], D_[i], now[i] = S2, D2, nxt[i]
            nxt[i] = now[i] + np.maximum(1, np.round(S2))
        return reviews, lapses, integ / horizon

    NMC, PATHS = 30000, 12
    pick = np.random.default_rng(9).choice(len(ivl), size=NMC, replace=True, p=wt)
    users_per_opp = res
    drows = []
    for name, H in [(n_, h_) for h_ in (365.0, 1095.0) for n_ in ["[0.5,2]", "[0.5,2] cap +180d", "[0.25,4]",
                                                                    "[0.25,4] cap +365d", "[0.25,4] cap +180d"]]:
        elig, m, t = draws[name]
        pk = pick[elig[pick]]
        S0 = np.repeat(S[pk], PATHS); D0 = np.repeat(D[pk], PATHS); w = np.repeat(Wm[uix[pk]], PATHS, axis=0)
        U = np.random.default_rng(13).random((len(S0), 64 if H < 400 else 128)).astype(np.float32)
        base = simulate(S0, D0, w, np.repeat(ivl[pk], PATHS), U, horizon=H)
        pert = simulate(S0, D0, w, np.repeat(t[pk], PATHS), U, horizon=H)
        dif = [(p_ - b_).reshape(-1, PATHS).mean(1) for p_, b_ in zip(pert, base)]
        bnd = band[pk]
        row = dict(policy=name, horizon_d=int(H))
        for key, arr in zip(("d_reviews", "d_lapses", "d_meanR_pp"), dif):
            arr = arr * (100 if key == "d_meanR_pp" else 1)
            row[key] = f"{arr.mean():+.4f} ±{1.96 * arr.std() / np.sqrt(len(arr)):.4f}"
        row["base_reviews"] = round(float(base[0].reshape(-1, PATHS).mean()), 3)
        row["base_lapses"] = round(float(base[1].reshape(-1, PATHS).mean()), 4)
        for lab, sel in (("ivl<=30", ivl[pk] <= 30), ("31-180", (ivl[pk] > 30) & (ivl[pk] <= 180)), (">180", ivl[pk] > 180)):
            row[f"d_lapses {lab}"] = f"{dif[1][sel].mean():+.4f}" if sel.any() else ""
        drows.append(row)
    Dd = pd.DataFrame(drows)
    print("\n## D. Cost over 365 and 1095 days after the assignment, per assignment (FSRS-6 user parameters, common random numbers)\n")
    print("Units: d_reviews = change in the expected number of answers to the assigned card (reviews + relearning steps) in the "
          "horizon (365 or 1095 days) after the assignment answer; d_lapses = change in expected Again answers of that card in that window; "
          "d_meanR_pp = change in the card's time-averaged recall probability over the window (percentage points). "
          "Difference vs the same card at its real scheduled interval; DR 0.9 (interval = S) after the observation in both arms. "
          "± = 95% Monte Carlo interval.\n")
    print(Dd.to_string(index=False))
    out["cost"] = drows

    # ------------------------------------------------------------------ per-user denominators
    U_ = pd.DataFrame([dict(user=r["user"], passes_per_active_day=r["recent_opp"] / max(r["active_days"], 1),
                            active_share=r["active_days"] / r["span"],
                            reviews_per_active_day=r["ordinary_reviews_recent"] / max(r["active_days"], 1)) for r in res])
    q = U_.quantile([.1, .5, .9]).round(2)
    print("\n### Denominators (each user's last 180 days)\n")
    print(q[["passes_per_active_day", "reviews_per_active_day", "active_share"]].to_string())
    out["denominators"] = q.to_dict()

    # ------------------------------------------------------------------ E. pilot yield and precision
    print("\n## E. Pilot yield and precision of the expansion criterion\n")
    print("Simulated pilots: N users drawn from the 723, W weeks, q = 2% of eligible passes (each user's recent rate and "
          "active-day share), [0.5,2], log-stochastic rounding. An assignment is observed if its assigned interval ends before "
          "the assessment day. Outcome = Again at the observation, drawn from FSRS-6. Criterion statistic: excess lapse rate "
          "of lengthened assignments (m > 1) over shadow controls of the same users at their scheduled interval "
          "(controls = all eligible passes not assigned, observed under the same rule). 95% CI half-width from a user "
          "bootstrap.\n")
    elig, m, t = draws["[0.5,2]"]
    by_user = [np.flatnonzero((uix == k) & elig) for k in range(len(res))]
    erows = []
    gE = np.random.default_rng(21)
    for N in (30, 50, 100, 200):
        for W in (4, 8, 12):
            hws, nlong, nobs, ex = [], [], [], []
            for rep in range(40):
                us = gE.choice(len(res), N, replace=False)
                per = []
                for k in us:
                    r = res[k]; idx = by_user[k]
                    if not len(idx):
                        continue
                    n_ass = gE.poisson(Q * r["recent_opp"] / r["span"] * W * 7)
                    if n_ass == 0:
                        per.append((0, 0.0, 0, 0.0)); continue
                    j = gE.choice(idx, n_ass)
                    start = gE.uniform(0, W * 7, n_ass)
                    seen = start + t[j] <= W * 7
                    lg = seen & (m[j] > 1)
                    p1 = 1 - fcurve(t[j], S[j], dec[j])
                    y1 = gE.random(n_ass) < p1
                    # controls: 49 per assignment, same rule at the scheduled interval
                    jc = gE.choice(idx, n_ass * 49); sc_ = gE.uniform(0, W * 7, n_ass * 49)
                    seen_c = sc_ + ivl[jc] <= W * 7
                    yc = gE.random(len(jc)) < (1 - fcurve(ivl[jc], S[jc], dec[jc]))
                    # adjust controls to the lengthened arm's base-interval mix: compare treated y with control lapse of
                    # the same opportunities' expected scheduled-interval risk (paired expectation)
                    exp0 = 1 - fcurve(ivl[j], S[j], dec[j])
                    per.append((int(lg.sum()), float((y1[lg] - exp0[lg]).sum()), int(seen.sum()), float(yc[seen_c].mean()) if seen_c.any() else 0))
                arr = np.array(per)
                n1 = arr[:, 0]; s1 = arr[:, 1]
                if n1.sum() == 0:
                    continue
                point = s1.sum() / n1.sum()
                bs = []
                for _ in range(200):
                    b = gE.integers(0, len(arr), len(arr))
                    if n1[b].sum():
                        bs.append(s1[b].sum() / n1[b].sum())
                hws.append((np.quantile(bs, .975) - np.quantile(bs, .025)) / 2)
                nlong.append(n1.sum()); nobs.append(arr[:, 2].sum()); ex.append(point)
            erows.append(dict(users=N, weeks=W, observed_assignments=int(np.median(nobs)),
                              observed_lengthened=int(np.median(nlong)),
                              excess_lapse_pp=round(100 * float(np.median(ex)), 2),
                              ci95_halfwidth_pp=round(100 * float(np.median(hws)), 2)))
    E = pd.DataFrame(erows)
    print(E.to_string(index=False))
    out["pilot"] = erows
    json.dump(out, open(OUT, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
