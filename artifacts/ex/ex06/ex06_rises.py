#!/usr/bin/env python
"""EX06 follow-up, descriptive (rises-plan.md): where residual-inclusive Big curves rise, and where EX06's projection P
changes predictions at the benchmark delays. CPU only, EX01's Big held-out benchmark dump.

  scan    per user: rises of p_full on G257 (EX06's G129 + ln-midpoints), by start-time bin x post-lapse x card answer
          bin; per-curve largest rise; at the benchmark delays, |P - p_full| histograms and the loss differences
          L(P)-L(REF), L(P)-L(C0), L(REF)-L(C0) by delay bin x post-lapse
  report  aggregates
usage: ex06_rises.py scan --dump B --label L --users F --data DATA --out side.jsonl [--workers 16]
       ex06_rises.py report --side side.jsonl --out-dir O
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ex06_phase_d import G, S_SPACE, TAU, eval_table, pava_dec, sample_grid, lib   # noqa: E402
from ex01_fit import logit, losses, slice_masks   # noqa: E402
from ex01_integration import fork_basis_logit   # noqa: E402

DAY = 86400.0
G257 = np.sort(np.concatenate([G, np.exp((np.log(G[:-1]) + np.log(G[1:])) / 2)]))
assert len(G257) == 257
TB = np.array([0, 60, 600, 3600, 6 * 3600, DAY, 7 * DAY, 30 * DAY, 365 * DAY, np.inf])
TN = ["<1 min", "1-10 min", "10-60 min", "1-6 h", "6-24 h", "1-7 d", "7-30 d", "30-365 d", ">=1 y"]
AB = np.array([1, 4, 17]); AN = ["answer<=3", "answer 4-16", "answer 17+"]
MAGB = np.array([0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 1.0 + 1e-9])
DPB = np.concatenate([[0.0], np.logspace(-8, 0, 81)])
B257 = 0.9 ** (np.maximum(G257, 1.0)[:, None] / S_SPACE[None, :])
_r = np.minimum(np.searchsorted(TAU, np.maximum(G257, 1.0), side="left"), len(TAU) - 1)
_l = np.maximum(_r - 1, 0)
_f = np.where(TAU[_r] > TAU[_l], (np.minimum(np.maximum(G257, 1.0), TAU[_r]) - TAU[_l]) / np.where(TAU[_r] > TAU[_l], TAU[_r] - TAU[_l], 1.0), 0.0)


def full257(cols):
    w = cols[:, 1:129].astype(np.float64); a = cols[:, 129:257].astype(np.float64)
    m = 1e-5 + (1 - 2e-5) * (w @ B257.T)
    lam = a[:, _l] + (a[:, _r] - a[:, _l]) * _f          # ex01_curve's interp at the grid times
    z = np.log(m / (1 - m)) + 1e-5 + (1 - 2e-5) * lam
    return 1.0 / (1.0 + np.exp(-z))


def user_job(args):
    import pandas as pd
    dump, label, user, data = args
    z = np.load(Path(dump) / f"{user}_{label.replace('/', '_')}_curve.npz")
    th = z["review_th"].astype(np.int64); y = z["y"].astype(np.float64); cols = z["cols"]
    t = cols[:, 0].astype(np.float64)
    masks = slice_masks(data, user, th)
    lapse = masks["after_lapse"].astype(int)
    cid = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}", columns=["card_id"])["card_id"].to_numpy()
    ans = (pd.Series(cid).groupby(cid).cumcount().to_numpy() + 1)[th - 1]
    ab = np.searchsorted(AB, ans, side="right") - 1
    rise_cnt = np.zeros((9, 2, 3)); rise_mag = np.zeros((9, 2, 3))
    curves_with_rise = np.zeros((2, 3)); curves = np.zeros((2, 3))
    big_mag_hist = np.zeros((len(MAGB) - 1, 9)); dur_hist = np.zeros(12)
    pP = np.empty(len(y))
    for s in range(0, len(y), 50000):
        e = min(s + 50000, len(y))
        p = full257(cols[s:e])
        d = np.diff(p, axis=1) > 1e-9
        pad = np.zeros((len(d), 1), dtype=bool)
        st = d & ~np.concatenate([pad, d[:, :-1]], axis=1)
        en = d & ~np.concatenate([d[:, 1:], pad], axis=1)
        rs, cs = np.nonzero(st); re_, ce = np.nonzero(en)
        assert np.array_equal(rs, re_)
        mag = p[rs, ce + 1] - p[rs, cs]
        tb = np.searchsorted(TB, G257[cs], side="right") - 1
        lp, ak = lapse[s:e][rs], ab[s:e][rs]
        np.add.at(rise_cnt, (tb, lp, ak), 1); np.add.at(rise_mag, (tb, lp, ak), mag)
        has = np.zeros(e - s, dtype=bool); has[rs] = True
        np.add.at(curves_with_rise, (lapse[s:e][has], ab[s:e][has]), 1)
        np.add.at(curves, (lapse[s:e], ab[s:e]), 1)
        best = np.full(e - s, -1.0); bidx = np.full(e - s, -1)
        order = np.argsort(mag)            # largest rise per curve: later (larger) writes win
        best[rs[order]] = mag[order]; bidx[rs[order]] = tb[order]
        hit = best > 0
        np.add.at(big_mag_hist, (np.clip(np.searchsorted(MAGB, best[hit], side="right") - 1, 0, len(MAGB) - 2), bidx[hit]), 1)
        dur = np.log2(G257[ce + 1] / G257[cs])
        np.add.at(dur_hist, np.clip(dur.astype(int), 0, 11), 1)
        pg, _ = sample_grid(cols[s:e])
        pP[s:e] = eval_table(pava_dec(pg), t[s:e])
    uP, uR, uC = logit(pP), logit(z["p_ahead"]), fork_basis_logit(cols, 1.0)
    lP, lR, lC = losses(uP, y), losses(uR, y), losses(uC, y)
    pR = 1 / (1 + np.exp(-uR))
    db = np.searchsorted(TB, t, side="right") - 1
    cell = np.zeros((9, 2, 5))   # n, L(C0), L(P)-L(REF), L(P)-L(C0), L(REF)-L(C0)
    for k, v in enumerate((np.ones(len(y)), lC, lP - lR, lP - lC, lR - lC)):
        np.add.at(cell[..., k], (db, lapse), v)
    dp_hist = np.zeros((9, 2, len(DPB) - 1))
    np.add.at(dp_hist, (db, lapse, np.clip(np.searchsorted(DPB, np.abs(pP - pR), side="right") - 1, 0, len(DPB) - 2)), 1)
    return {"user_id": int(user), "n": int(len(y)), "rise_cnt": rise_cnt.tolist(), "rise_mag": rise_mag.tolist(),
            "curves_with_rise": curves_with_rise.tolist(), "curves": curves.tolist(), "largest_rise_hist": big_mag_hist.tolist(),
            "rise_duration_log2_hist": dur_hist.tolist(), "cell": cell.tolist(), "dp_hist": dp_hist.tolist()}


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def cmd_scan(a):
    users = json.loads(Path(a.users).read_text())["users"]
    name = lambda u: Path(a.dump) / f"{u}_{a.label.replace('/', '_')}_curve.npz"
    present = sorted([u for u in users if name(u).exists()], key=lambda u: -name(u).stat().st_size)
    lib()
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool, open(a.out, "w") as fs:
        for i, side in enumerate(pool.imap_unordered(user_job, [(a.dump, a.label, u, a.data) for u in present]), 1):
            fs.write(json.dumps(side) + "\n")
            if i % 50 == 0 or i == len(present):
                print(f"[rises] {i}/{len(present)} users, {time.time() - t0:.0f}s", flush=True)


def cmd_report(a):
    S = [json.loads(l) for l in open(a.side)]
    sm = lambda k: np.sum([np.array(s[k]) for s in S], axis=0)
    rc, rm, cw, cu = sm("rise_cnt"), sm("rise_mag"), sm("curves_with_rise"), sm("curves")
    cell, dph = sm("cell"), sm("dp_hist")
    out = {"note": "descriptive, post-hoc (rises-plan.md); EX01 Big held-out, previously examined; does not establish that monotonicity prevents retaining the residual's benefit",
           "curves": int(cu.sum()), "curves_with_any_rise_share": round(float(cw.sum() / cu.sum()), 4),
           "curves_with_rise_share_by_lapse_and_answer": {f"{'post-lapse' if l else 'other'} | {AN[k]}": round(float(cw[l, k] / max(cu[l, k], 1)), 4) for l in (0, 1) for k in range(3)},
           "rises_by_start_time": {TN[b]: {"count": int(rc[b].sum()), "count_share": round(float(rc[b].sum() / rc.sum()), 4),
                                           "magnitude_share": round(float(rm[b].sum() / rm.sum()), 4),
                                           "post_lapse_count_share": round(float(rc[b, 1].sum() / max(rc[b].sum(), 1)), 4),
                                           "mean_magnitude": round(float(rm[b].sum() / max(rc[b].sum(), 1)), 6)} for b in range(9)},
           "largest_rise_per_curve": {"magnitude_bins": MAGB.tolist(), "by_start_bin": {TN[b]: sm("largest_rise_hist")[:, b].astype(int).tolist() for b in range(9)}},
           "rise_duration_log2_ratio_hist": sm("rise_duration_log2_hist").astype(int).tolist()}
    tot_PR = cell[..., 2].sum(); tot_C0 = cell[..., 1].sum()
    at = {}
    for b in range(9):
        for l in (0, 1):
            c = cell[b, l]
            if c[0] == 0:
                continue
            h = dph[b, l]; cum = np.cumsum(h) / h.sum()
            at[f"{TN[b]} | {'post-lapse' if l else 'other'}"] = {
                "reviews": int(c[0]), "share_of_reviews": round(float(c[0] / cell[..., 0].sum()), 4),
                "L(P)-L(REF) share_of_total": round(float(c[2] / tot_PR), 4),
                "L(P)-L(REF) pct_of_cell_C0": round(float(100 * c[2] / c[1]), 4),
                "L(P)-L(C0) pct_of_cell_C0": round(float(100 * c[3] / c[1]), 4),
                "L(REF)-L(C0) pct_of_cell_C0": round(float(100 * c[4] / c[1]), 4),
                "abs_dP_median_upper_edge": float(DPB[1:][np.searchsorted(cum, 0.5)]),
                "abs_dP_p99_upper_edge": float(DPB[1:][np.searchsorted(cum, 0.99)])}
    out["at_benchmark_delays"] = at
    out["totals_pct_of_C0"] = {"L(P)-L(REF)": round(float(100 * tot_PR / tot_C0), 4), "L(P)-L(C0)": round(float(100 * cell[..., 3].sum() / tot_C0), 4),
                               "L(REF)-L(C0)": round(float(100 * cell[..., 4].sum() / tot_C0), 4)}
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(a.out_dir) / "rises.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["totals_pct_of_C0"]))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("scan")
    for k in ("dump", "label", "users", "data", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("report"); p.add_argument("--side", required=True); p.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    {"scan": cmd_scan, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
