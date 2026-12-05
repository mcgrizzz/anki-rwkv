#!/usr/bin/env python
"""Prompt 2 Step 1 (p2/step1-plan.md): SM188 fp32 teacher calibration, 200 Big training users vs the 732 set.

Rows: every labelled instant query row with an SM187 curve prediction at the same review (cards with an earlier
answer), from p2_teacher.py outputs. y = rating > 1, p = 1 - p4[Again].
Metrics per set: 4-way NLL, binary LogLoss, calibration slope a and intercept (logistic y ~ b + a logit p), mean bias
(y - p), classwise 4-way ECE (15 equal-mass bins per class, averaged), 70-cell bias grid (SM187 curve decile, edges
from the 732 set, x 7 show-time delay bins; cells >= 1,000 rows), max |bias|. Temperature: T = argmin 4-way NLL on the
200 training users over 0.80..1.50 step 0.005 (logits = log p4), and the T that makes a = 1; both reported, with the
metrics after softening. Decision per the brief (step1-plan.md).
usage: p2_step1.py --t188 DIR_TRAIN DIR_732 --t187 DIR_TRAIN DIR_732 --data DATA --out JSON
"""
import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.special import expit, log_softmax, softmax

H = 3600.0
OWN_BINS = [600, H, 24 * H, 7 * 24 * H, 30 * 24 * H, 90 * 24 * H]
EPS = 1e-5


def load_user(args):
    d188, d187, data, u = args
    import pandas as pd
    a = np.load(Path(d188) / f"{u}.npz"); c = np.load(Path(d187) / f"{u}.npz")
    rev = pd.read_parquet(Path(data) / "revlogs" / f"user_id={u}", columns=["elapsed_seconds", "duration", "rating"])
    es = rev["elapsed_seconds"].to_numpy().astype(float); dur = rev["duration"].to_numpy().astype(float)
    delay = np.floor(np.maximum(es - dur / 1000.0, 0.0))
    th = a["q_th"]
    pos = np.searchsorted(c["c_th"], th); pos = np.minimum(pos, max(len(c["c_th"]) - 1, 0))
    ok = (len(c["c_th"]) > 0) & (c["c_th"][pos] == th) if len(c["c_th"]) else np.zeros(len(th), bool)
    rating_rev = rev["rating"].to_numpy()[th - 1]
    return {"p4": a["q_p4"][ok].astype(np.float64), "r": a["q_rating"][ok].astype(np.int64), "pc": c["c_p"][pos][ok].astype(np.float64),
            "delay": delay[th - 1][ok], "u": np.full(int(ok.sum()), u), "rating_check": bool((rating_rev[ok] == a["q_rating"][ok]).all())}


def load_set(d188, d187, data, workers=24):
    users = sorted(int(p.stem) for p in Path(d188).glob("*.npz") if (Path(d187) / p.name).exists())
    with Pool(workers) as pool:
        parts = pool.map(load_user, [(d188, d187, data, u) for u in users])
    S = {k: np.concatenate([p[k] for p in parts]) for k in ("p4", "r", "pc", "delay", "u")}
    S["uid"] = np.searchsorted(np.array(users), S["u"])
    S["n_users"] = len(users); S["rating_check"] = all(p["rating_check"] for p in parts)
    return S


def slope(y, z, w=None, iters=25):
    w = np.ones_like(y) if w is None else w
    X = np.stack([np.ones_like(z), z], 1); b = np.array([0.0, 1.0])
    for _ in range(iters):
        q = expit(X @ b); g = X.T @ (w * (y - q)); Hm = (X * (w * q * (1 - q))[:, None]).T @ X
        step = np.linalg.solve(Hm, g); b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def metrics(S, p4, edges, boot=0):
    y = (S["r"] > 1).astype(float); p = np.clip(1 - p4[:, 0], EPS, 1 - EPS); z = np.log(p) - np.log1p(-p)
    nll4 = -np.log(np.clip(p4[np.arange(len(y)), S["r"] - 1], 1e-12, 1)).mean()
    llb = -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()
    b0, a = slope(y, z)
    ece = []
    for k in range(4):
        pk = p4[:, k]; yk = (S["r"] - 1 == k).astype(float)
        order = np.argsort(pk); bins = np.array_split(order, 15)
        ece.append(sum(len(b) * abs(yk[b].mean() - pk[b].mean()) for b in bins) / len(yk))
    dec = np.clip(np.searchsorted(edges, S["pc"], side="right"), 0, 9); eb = np.digitize(S["delay"], OWN_BINS)
    cell = dec * 7 + eb
    n = np.bincount(cell, minlength=70); sb = np.bincount(cell, y - p, 70)
    bias = np.where(n >= 1000, sb / np.maximum(n, 1), np.nan)
    j = int(np.nanargmax(np.abs(bias)))
    out = {"rows": int(len(y)), "users": int(S["n_users"]), "nll4": round(float(nll4), 6), "binary_logloss": round(float(llb), 6),
           "slope_a": round(float(a), 4), "intercept_b": round(float(b0), 4), "mean_bias_y_minus_p": round(float((y - p).mean()), 5),
           "ece4_classwise": round(float(np.mean(ece)), 5), "cells_ge_1000": int((n >= 1000).sum()),
           "max_abs_cell_bias": round(float(abs(bias[j])), 5), "max_cell": {"decile": j // 7, "delay_bin": j % 7, "n": int(n[j]), "bias": round(float(bias[j]), 5)}}
    if boot:
        rng = np.random.default_rng(0); nu = S["n_users"]; draws = []
        for _ in range(boot):
            w = np.bincount(rng.integers(0, nu, nu), minlength=nu)[S["uid"]].astype(float)
            draws.append(slope(y, z, w)[1])
        out["slope_a_ci"] = [round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]
    return out


def soften(p4, T):
    return softmax(np.log(np.clip(p4, 1e-12, 1)) / T, axis=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t188", nargs=2, required=True); ap.add_argument("--t187", nargs=2, required=True)
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    TR = load_set(a.t188[0], a.t187[0], a.data); EV = load_set(a.t188[1], a.t187[1], a.data)
    edges = np.quantile(EV["pc"], np.linspace(0.1, 0.9, 9))
    res = {"checks": {"rating_equal_revlog_train": TR["rating_check"], "rating_equal_revlog_732": EV["rating_check"]},
           "decile_edges_from_732": [round(float(e), 5) for e in edges],
           "raw": {"train200": metrics(TR, TR["p4"], edges, boot=200), "set732": metrics(EV, EV["p4"], edges, boot=50)}}
    lp = np.log(np.clip(TR["p4"], 1e-12, 1)); r = TR["r"] - 1
    grid = np.round(np.arange(0.80, 1.5001, 0.005), 3)
    nll = [float(-log_softmax(lp / T, axis=1)[np.arange(len(r)), r].mean()) for T in grid]
    T_nll = float(grid[int(np.argmin(nll))])
    y = (TR["r"] > 1).astype(float)
    def a_of(T):
        p = np.clip(1 - soften(TR["p4"], T)[:, 0], EPS, 1 - EPS); return slope(y, np.log(p) - np.log1p(-p))[1]
    T_a = float(min(grid, key=lambda T: abs(a_of(T) - 1.0)))
    res["temperature"] = {"T_nll": T_nll, "T_slope1": T_a,
                          "train200_at_T_nll": metrics(TR, soften(TR["p4"], T_nll), edges),
                          "set732_at_T_nll": metrics(EV, soften(EV["p4"], T_nll), edges)}
    ra = res["raw"]["train200"]
    if 0.97 <= ra["slope_a"] <= 1.03 and ra["max_abs_cell_bias"] <= 0.008:
        dec = {"call": "RAW", "T": 1.0, "lam0": 0.5}
    elif ra["slope_a"] < 0.97:
        s = res["temperature"]["train200_at_T_nll"]
        if s["max_abs_cell_bias"] <= 0.008 and 0.97 <= s["slope_a"] <= 1.03:
            dec = {"call": "SOFTENED", "T": T_nll, "lam0": 0.35 if T_nll > 1.08 else 0.5}
        elif s["max_abs_cell_bias"] > 0.015 or not (0.9 <= s["slope_a"] <= 1.1):
            dec = {"call": "STOP", "reason": "memorization not fixed by a scalar temperature"}
        else:
            dec = {"call": "ASK", "reason": "softened but outside the brief's bands"}
    else:
        dec = {"call": "ASK", "reason": "not covered by the brief (underconfident a > 1.03 or bias > 0.008 with a in band)"}
    res["decision"] = dec
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
