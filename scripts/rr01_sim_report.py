"""RR01 v2 simulation, pass 2: compare early insertion (E1) with randomized interval assignment (E2 variants).

Per policy, per observation (policy-weighted across the 723 users):
  coverage   share in thin cells of the existing data (maturity x t/S cell share < 0.5%), share in the late-mature
             cells where RWKV over-predicts (S > 30 d, t/S > 2), mean surprisal -log2 p_ordinary(cell)
  info       Fisher information on ln S and on the curve decay under the user's FSRS-6 curve (proxies only), outcome
             entropy (bits) under FSRS-6 and under RWKV Small (subset with a dumped curve)
  models     |logit R_RWKV - logit R_FSRS| on the subset; FSRS mean R on the same subset (subset bias check)
  risk       P(lapse) at the observation; for E2 the change vs the unperturbed interval
  cost       Monte Carlo FSRS-6 (user parameters, desired retention 0.9 after the observation, Good on success, one
             relearning step per lapse), 365-day horizon: extra reviews, extra lapses, change in mean retrievability,
             perturbed minus unperturbed, per observation.
usage: python -I rr01_sim_report.py SIMDIR V1ROWSDIR OUT.json > report.md
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/mnt/bulk/ML/anki-rwkv-work/wt/ex01/scripts")
from ex01_curve import curve_logit  # noqa: E402

SIM, V1, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
P_INSERT, CAP = 0.02, 10
Q_E2 = 0.02
H = 365.0
N_MC_OBS, N_PATHS = 20000, 24
rng = np.random.default_rng(7)
EPS = 1e-6

S_EDGES = [0, 1, 7, 30, 90, 365, 1e9]
S_LAB = ["S<1d", "1-7d", "7-30d", "30-90d", "90-365d", ">365d"]
X_EDGES = [0, 0.25, 0.5, 0.8, 1.25, 2, 4, 1e9]
X_LAB = ["<0.25", "0.25-0.5", "0.5-0.8", "0.8-1.25", "1.25-2", "2-4", ">4"]


def fcurve(t, S, dec):
    f = 0.9 ** (1 / dec) - 1
    return (1 + f * t / S) ** dec


def fisher_lnS(R, dec):
    R = np.clip(R, 1e-6, 1 - 1e-6)
    x = R ** (1 / dec) - 1
    return (dec * R * x / (1 + x)) ** 2 / (R * (1 - R))


def fisher_decay(t, S, dec):
    h = 1e-4
    R = np.clip(fcurve(t, S, dec), 1e-6, 1 - 1e-6)
    dR = (fcurve(t, S, dec + h) - fcurve(t, S, dec - h)) / (2 * h)
    return dR ** 2 / (R * (1 - R))


def entropy_bits(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def rwkv_at(curve, t_days):
    """RWKV Small curve-head p at t days from dumped curve params (nan rows stay nan)."""
    out = np.full(len(t_days), np.nan)
    ok = ~np.isnan(curve[:, 0])
    if ok.any():
        c = curve[ok].astype(np.float64).copy()
        c[:, 0] = t_days[ok] * 86400.0
        lg, _ = curve_logit(c, "power")
        out[ok] = 1 / (1 + np.exp(-lg))
    return out


# ---------------------------------------------------------------- per-user graduated counts (for weights/density)
counts = {}
for f in glob.glob(str(V1 / "*.npz")):
    z = np.load(f)
    g = (z["state"] == 2) & (z["ed"] >= 1) & ~np.isnan(z["Rf"])
    counts[int(Path(f).stem)] = (int(g.sum()), float((z["rating"][g] > 1).mean()) if g.any() else 0.0)

# ---------------------------------------------------------------- load
E1, E2, O = [], [], []
for f in sorted(glob.glob(str(SIM / "*.npz"))):
    u = int(Path(f).stem)
    z = np.load(f)
    w = z["w"]
    dec = -w[20]
    ng, pass_share = counts.get(u, (0, 0))
    # E1: weight = inserts that day / stored candidates of that day
    d = z["e1_d"]
    if len(d):
        days, inv, ncand = np.unique(d, return_inverse=True, return_counts=True)
        ntoday = pd.Series(z["e1_ntoday"]).groupby(d).first().reindex(days).to_numpy()
        ins = np.minimum(CAP, P_INSERT * ntoday)
        E1.append(pd.DataFrame(dict(user=u, dec=dec, t=z["e1_t"], S=z["e1_S"], D=z["e1_D"], ihat=z["e1_ihat"],
                                    wt=(ins / ncand)[inv], pool=z["e1_pool"], ndue=z["e1_ndue"], ntoday=z["e1_ntoday"],
                                    **{f"c{k}": z["e1_curve"][:, k] for k in range(z["e1_curve"].shape[1])})))
    n2 = len(z["e2_S"])
    if n2:
        E2.append(pd.DataFrame(dict(user=u, dec=dec, S=z["e2_S"], D=z["e2_D"], ihat=z["e2_ihat"], actual=z["e2_actual"],
                                    wt=Q_E2 * ng * pass_share / n2,
                                    **{f"c{k}": z["e2_curve"][:, k] for k in range(z["e2_curve"].shape[1])})))
    no = len(z["o_t"])
    if no:
        O.append(pd.DataFrame(dict(user=u, dec=dec, t=z["o_t"], S=z["o_S"], D=z["o_D"], y=z["o_y"], prwkv=z["o_prwkv"],
                                   wt=ng / no)))
E1, E2, O = (pd.concat(x, ignore_index=True) for x in (E1, E2, O))
W_ALL = {u: np.load(f)["w"] for f in glob.glob(str(SIM / "*.npz")) for u in [int(Path(f).stem)]}
CURVE_COLS = [f"c{k}" for k in range(10)]


def cell_index(S, x):
    si = np.clip(np.searchsorted(S_EDGES, S, side="right") - 1, 0, len(S_LAB) - 1)
    xi = np.clip(np.searchsorted(X_EDGES, x, side="right") - 1, 0, len(X_LAB) - 1)
    return si * len(X_LAB) + xi


# ordinary density per cell (review-weighted)
oc = cell_index(O["S"].to_numpy(), (O["t"] / O["S"]).to_numpy())
dens = np.bincount(oc, weights=O["wt"].to_numpy(), minlength=len(S_LAB) * len(X_LAB))
dens = dens / dens.sum()
thin = dens < 0.005
late_mature = np.zeros_like(thin)
for si in range(len(S_LAB)):
    for xi in range(len(X_LAB)):
        if S_EDGES[si] >= 30 and X_EDGES[xi] >= 2:
            late_mature[si * len(X_LAB) + xi] = True


def describe(name, t, S, dec, wt, curve=None, R0=None, user=None):
    t = np.asarray(t, np.float64); S = np.asarray(S, np.float64); dec = np.asarray(dec, np.float64)
    wt = np.asarray(wt, np.float64); wt = wt / wt.sum()
    R = fcurve(t, S, dec)
    c = cell_index(S, t / S)
    r = dict(policy=name, obs=len(t), R_fsrs=float((wt * R).sum()), lapse=float((wt * (1 - R)).sum()),
             share_R_gt_095=float((wt * (R > 0.95)).sum()), share_R_lt_07=float((wt * (R < 0.7)).sum()),
             thin_cells=float((wt * thin[c]).sum()), late_mature=float((wt * late_mature[c]).sum()),
             surprisal_bits=float((wt * -np.log2(np.maximum(dens[c], 1e-6))).sum()),
             fisher_lnS=float((wt * fisher_lnS(R, dec)).sum()), fisher_decay=float((wt * fisher_decay(t, S, dec)).sum()),
             entropy_fsrs=float((wt * entropy_bits(R)).sum()))
    if R0 is not None:
        r["d_lapse_vs_sched"] = float((wt * (R0 - R)).sum())
    if curve is not None:
        pr = rwkv_at(curve, t)
        ok = ~np.isnan(pr)
        if ok.any():
            ws = wt[ok] / wt[ok].sum()
            r.update(rwkv_subset=float(wt[ok].sum()), R_rwkv_sub=float((ws * pr[ok]).sum()),
                     R_fsrs_sub=float((ws * R[ok]).sum()), entropy_rwkv_sub=float((ws * entropy_bits(pr[ok])).sum()),
                     disagree_sub=float((ws * np.abs(logit(pr[ok]) - logit(R[ok]))).sum()))
    if user is not None:
        r["users"] = int(pd.Series(user).nunique())
    return r


rows = []
rows.append(describe("ordinary (as scheduled)", O["t"], O["S"], O["dec"], O["wt"]))
rows.append(describe("E1 uniform early insertion", E1["t"], E1["S"], E1["dec"], E1["wt"], E1[CURVE_COLS].to_numpy(),
                     user=E1["user"]))
E2_VARIANTS = {"E2 m~logU[0.5,2]": (0.5, 2.0), "E2 m~logU[0.25,4]": (0.25, 4.0), "E2 late m~logU[1,3]": (1.0, 3.0),
               "E2 early m~logU[1/3,1]": (1 / 3, 1.0)}
e2_draw = {}
for name, (lo, hi) in E2_VARIANTS.items():
    m = np.exp(rng.uniform(np.log(lo), np.log(hi), len(E2)))
    t = np.maximum(1.0, np.round(m * E2["ihat"].to_numpy()))
    e2_draw[name] = (m, t)
    R0 = fcurve(E2["ihat"].to_numpy(), E2["S"].to_numpy(), E2["dec"].to_numpy())
    rows.append(describe(name, t, E2["S"], E2["dec"], E2["wt"], E2[CURVE_COLS].to_numpy(), R0=R0, user=E2["user"]))
# E2 with an FSRS retrievability floor at the assigned time (model-dependent truncation, logged)
m, t = e2_draw["E2 m~logU[0.25,4]"]
Rt = fcurve(t, E2["S"].to_numpy(), E2["dec"].to_numpy())
floor = 0.6
t_fl = t.copy()
bad = Rt < floor
# largest t with R >= floor
f_ = 0.9 ** (1 / E2["dec"].to_numpy()) - 1
t_max = E2["S"].to_numpy() / f_ * (floor ** (1 / E2["dec"].to_numpy()) - 1)
t_fl[bad] = np.maximum(1, np.floor(t_max[bad]))
R0 = fcurve(E2["ihat"].to_numpy(), E2["S"].to_numpy(), E2["dec"].to_numpy())
r = describe("E2 m~logU[0.25,4], FSRS R floor 0.6", t_fl, E2["S"], E2["dec"], E2["wt"], E2[CURVE_COLS].to_numpy(), R0=R0,
             user=E2["user"])
r["floor_binds"] = float((E2["wt"] * bad).sum() / E2["wt"].sum())
rows.append(r)


# ---------------------------------------------------------------- Monte Carlo cost (FSRS-6, DR 0.9 after the observation)
def fsrs_step(S, D, t, g, w):
    """One answer with rating g after t days, vectorised, per-row parameters w (n, 21)."""
    dec = -w[:, 20]
    R = fcurve(t, S, dec)
    hard = np.where(g == 2, w[:, 15], 1.0); easy = np.where(g == 4, w[:, 16], 1.0)
    s_succ = S * (1 + np.exp(w[:, 8]) * (11 - D) * S ** (-w[:, 9]) * (np.exp((1 - R) * w[:, 10]) - 1) * hard * easy)
    s_fail = np.minimum(w[:, 11] * D ** (-w[:, 12]) * ((S + 1) ** w[:, 13] - 1) * np.exp((1 - R) * w[:, 14]),
                        S / np.exp(w[:, 17] * w[:, 18]))
    S2 = np.clip(np.where(g > 1, s_succ, s_fail), 0.001, 36500)
    d0e = w[:, 4] - np.exp(w[:, 5] * 3) + 1
    D2 = np.clip(w[:, 7] * d0e + (1 - w[:, 7]) * (D + (-w[:, 6] * (g - 3)) * (10 - D) / 9), 1, 10)
    return S2, D2, R


def r_integral(S, T, dec):
    f = 0.9 ** (1 / dec) - 1
    e = dec
    return S / (f * (1 + e)) * ((1 + f * T / S) ** (1 + e) - 1)


def simulate(S0, D0, w, first_t, extra_at=None, horizon=H, paths=N_PATHS, seed=0):
    """Expected reviews, lapses and mean R over [0, horizon] from a card's last answer (state S0, D0).
    first_t: time of the first scheduled review. extra_at: optional time of an extra (inserted) review before it;
    after an inserted review the next interval is recomputed (DR 0.9 => interval = S)."""
    g = np.random.default_rng(seed)
    n = len(S0)
    S = np.repeat(S0, paths); D = np.repeat(D0, paths); W_ = np.repeat(w, paths, axis=0)
    dec = -W_[:, 20]
    now = np.zeros(n * paths); nxt = np.repeat(first_t, paths).astype(np.float64)
    if extra_at is not None:
        nxt = np.minimum(nxt, np.repeat(extra_at, paths))
    reviews = np.zeros(n * paths); lapses = np.zeros(n * paths); integ = np.zeros(n * paths)
    alive = np.ones(n * paths, bool)
    for _ in range(200):
        due_in = alive & (nxt <= horizon)
        # integrate R until min(nxt, horizon)
        end = np.where(due_in, nxt, horizon)
        integ[alive] += r_integral(S[alive], (end - now)[alive], dec[alive])
        done = alive & ~due_in
        alive &= due_in
        if not alive.any():
            break
        idx = np.flatnonzero(alive)
        t = nxt[idx] - now[idx]
        R = fcurve(t, S[idx], dec[idx])
        ok = g.random(len(idx)) < R
        gr = np.where(ok, 3, 1)
        S2, D2, _ = fsrs_step(S[idx], D[idx], t, gr, W_[idx])
        reviews[idx] += 1 + (~ok)          # one relearning step per lapse
        lapses[idx] += ~ok
        S[idx], D[idx], now[idx] = S2, D2, nxt[idx]
        nxt[idx] = now[idx] + np.maximum(1, np.round(S2))
    return (reviews.reshape(n, paths).mean(1), lapses.reshape(n, paths).mean(1), integ.reshape(n, paths).mean(1) / horizon)


def cost(df, kind, m=None):
    k = min(N_MC_OBS, len(df))
    p = df["wt"].to_numpy() / df["wt"].sum()
    pick = rng.choice(len(df), size=k, replace=True, p=p)
    sub = df.iloc[pick]
    S0, D0 = sub["S"].to_numpy(np.float64), sub["D"].to_numpy(np.float64)
    w = np.stack([W_ALL[u] for u in sub["user"].to_numpy()])
    I0 = np.maximum(1, np.round(S0))  # DR 0.9 policy
    base = simulate(S0, D0, w, I0, seed=1)
    if kind == "E1":
        frac = np.clip(sub["t"].to_numpy() / sub["ihat"].to_numpy(), 0, 0.999)
        at = np.maximum(1, np.floor(frac * I0))
        at = np.where(at >= I0, np.nan, at)
        ok = ~np.isnan(at)
        pert = simulate(S0[ok], D0[ok], w[ok], I0[ok], extra_at=at[ok], seed=2)
        base = tuple(b[ok] for b in base)
    else:
        mm = m[pick]
        pert = simulate(S0, D0, w, np.maximum(1, np.round(mm * I0)), seed=2)
    return dict(d_reviews=float(np.mean(pert[0] - base[0])), d_lapses=float(np.mean(pert[1] - base[1])),
                d_meanR=float(np.mean(pert[2] - base[2])), base_reviews=float(np.mean(base[0])),
                base_lapses=float(np.mean(base[1])))


costs = {"E1 uniform early insertion": cost(E1, "E1")}
for name in E2_VARIANTS:
    costs[name] = cost(E2, "E2", e2_draw[name][0])
for r in rows:
    r.update(costs.get(r["policy"], {}))

# ---------------------------------------------------------------- user-clustered bootstrap CIs (users resampled)
B = 400
CI_ROWS = []


def ci_policy(name, t, S, dec, wt, user):
    t, S, dec, wt = (np.asarray(a, np.float64) for a in (t, S, dec, wt))
    uid, ui = np.unique(np.asarray(user), return_inverse=True)
    R = fcurve(t, S, dec)
    c = cell_index(S, t / S)
    mets = {"R_fsrs": R, "thin_cells": thin[c].astype(float), "late_mature": late_mature[c].astype(float),
            "fisher_lnS": fisher_lnS(R, dec), "fisher_decay": fisher_decay(t, S, dec)}
    den = np.bincount(ui, weights=wt, minlength=len(uid))
    num = {k: np.bincount(ui, weights=wt * v, minlength=len(uid)) for k, v in mets.items()}
    g = np.random.default_rng(11)
    draws = g.integers(0, len(uid), size=(B, len(uid)))
    cnt = np.stack([np.bincount(d, minlength=len(uid)) for d in draws])  # (B, users) multiplicities
    out = {"policy": name, "users": int(len(uid))}
    for k in mets:
        boot = (cnt @ num[k]) / (cnt @ den)
        out[k] = f"{num[k].sum() / den.sum():.4f} [{np.quantile(boot, .025):.4f}, {np.quantile(boot, .975):.4f}]"
    CI_ROWS.append(out)


ci_policy("ordinary (as scheduled)", O["t"], O["S"], O["dec"], O["wt"], O["user"])
ci_policy("E1 uniform early insertion", E1["t"], E1["S"], E1["dec"], E1["wt"], E1["user"])
for name in E2_VARIANTS:
    ci_policy(name, e2_draw[name][1], E2["S"], E2["dec"], E2["wt"], E2["user"])

table = pd.DataFrame(rows)
cols = ["policy", "R_fsrs", "lapse", "d_lapse_vs_sched", "share_R_gt_095", "share_R_lt_07", "thin_cells", "late_mature",
        "surprisal_bits", "fisher_lnS", "fisher_decay", "entropy_fsrs", "rwkv_subset", "R_fsrs_sub", "R_rwkv_sub",
        "entropy_rwkv_sub", "disagree_sub", "d_reviews", "d_lapses", "d_meanR", "floor_binds"]
print("# RR01 v2: early insertion vs randomized interval assignment (723 users, past-only eligibility)\n")
print(f"E1: p={P_INSERT} per review answered, cap {CAP}/day; E2: q={Q_E2} of passed graduated reviews randomized.\n")
pd.set_option("display.width", 250)
print(table[[c for c in cols if c in table.columns]].round(4).to_string(index=False))
# workload per day and E1 pool/day
e1_day = E1.groupby(["user", "ntoday"]).agg(pool=("pool", "first"), ndue=("ndue", "first")).reset_index()
ins = np.minimum(CAP, P_INSERT * e1_day["ntoday"])
print(f"\nE1 pool per user-day (past-only proxy) q10/50/90: {e1_day['pool'].quantile([.1,.5,.9]).round(0).tolist()}; "
      f"inserts/day q10/50/90: {np.quantile(ins, [.1,.5,.9]).round(2).tolist()}, mean {ins.mean():.2f}; cap binds {(P_INSERT*e1_day['ntoday']>CAP).mean():.1%}")
print(f"E2: proxy interval / actual next interval (where the card was reviewed again), median "
      f"{np.median((E2['actual']/E2['ihat'])[E2['actual']>0]):.2f}, q10/q90 "
      f"{np.quantile((E2['actual']/E2['ihat'])[E2['actual']>0], [.1,.9]).round(2).tolist()}")
_px = [np.load(f) for f in glob.glob(str(SIM / "*.npz"))]
if "e2_ihat_proxy" in _px[0].files:
    r2 = np.concatenate([z["e2_ihat_proxy"] / z["e2_ihat"] for z in _px])
    r1 = np.concatenate([z["e1_ihat_proxy"] / z["e1_ihat"] for z in _px])
    print(f"real scheduled interval mode. proxy / real interval, E2 opportunities q10/50/90: "
          f"{np.quantile(r2, [.1, .5, .9]).round(2).tolist()}; E1 candidates: {np.quantile(r1, [.1, .5, .9]).round(2).tolist()}")
print("\nordinary cell density (%), maturity x t/S:")
print(pd.DataFrame((100 * dens).reshape(len(S_LAB), len(X_LAB)), index=S_LAB, columns=X_LAB).round(2).to_string())
print("\nuser-clustered bootstrap (400 resamples of users), point [95% CI], policy-weighted per observation:")
print(pd.DataFrame(CI_ROWS).to_string(index=False))
json.dump(dict(table=rows, density=dens.tolist(), ci=CI_ROWS), open(OUT, "w"), indent=1)
