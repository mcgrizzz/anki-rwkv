#!/usr/bin/env python
"""EX10 stage 0 (plan-stage0.md): how much of the residual-inclusive Big curve's (REF) gain over the shipped mixture (C0)
can ANY monotone curve keep, when monotonicity is fitted where reviews actually happen? CPU only, EX01's Big held-out
benchmark dump (developmental), EX06's grid, curve reconstruction and evaluation reused unchanged.

Variants (all evaluated at each review's actual delay, linear in ln t on EX06's 129-point grid):
  C0   the fork's mixture (shipped)            REF  scorer curve with the residual (not deployable, non-monotone)
  P    EX06's unit-weight isotonic projection (reproduces EX06 phase D)
  WPs  weighted isotonic projection of REF, weights = the delay density of the curve's stratum, pooled over the OTHER
       fold of users (2-fold, default_rng(10)); strata known at assignment: after-lapse x answer bin x learning flag
  WPu  report only: the same with the user's own stratum density (>= 200 reviews, else WPs's), includes the review
  WPx  amendment A1, report only: the user's own stratum density from the OTHER card half (card_id parity), so the
       review's own card never weights its projection (>= 200 reviews, else WPs's)
Weighted isotonic regression minimises expected Bernoulli log loss under its weights, so WPs is the best monotone curve
for the delays this stratum is reviewed at, if REF were the true conditional recall: a proxy for what a head trained
under the monotonicity constraint could reach (not a bound: training also moves the representation).

usage: ex10_wp.py run --dump D --label L --users F --data DATA --out-dir O [--workers 16]
       ex10_wp.py report --out-dir O --ex06-rows ROWS
"""
import argparse
import ctypes
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EX06 = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex06/artifacts/ex/ex06")
sys.path.insert(0, str(EX06))
import ex06_phase_d as e6   # noqa: E402  (also puts EX01's scripts on the path)
from ex01_fit import logit, losses, slice_masks   # noqa: E402
from ex01_integration import fork_basis_logit   # noqa: E402

NG = 129
NS = 12
MIN_USER = 200
FLOOR = 1e-6
DELAYS = [("<1m", 0, 60), ("1-10m", 60, 600), ("10-60m", 600, 3600), ("1-24h", 3600, 86400),
          ("1-7d", 86400, 7 * 86400), ("7-30d", 7 * 86400, 30 * 86400), (">30d", 30 * 86400, np.inf)]
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        so = Path(os.environ.get("EX10_BUILD", "/tmp")) / f"libwpava-ex10-{os.getpid()}.so"
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(so), str(HERE / "wpava.c")], check=True)
        _LIB = ctypes.CDLL(str(so))
        P = ctypes.POINTER(ctypes.c_double)
        _LIB.wpava_dec_f64.argtypes = [P, P, P, ctypes.c_long, ctypes.c_int]; _LIB.wpava_dec_f64.restype = None
    return _LIB


def wpava_dec(p, w):
    p = np.ascontiguousarray(p, np.float64); w = np.ascontiguousarray(w, np.float64)
    out = np.empty_like(p)
    P = ctypes.POINTER(ctypes.c_double)
    lib().wpava_dec_f64(p.ctypes.data_as(P), w.ctypes.data_as(P), out.ctypes.data_as(P), p.shape[0], p.shape[1])
    return out


def interp_weights(t):
    """each delay split onto its two neighbouring grid points with eval_table's ln-t interpolation weights."""
    lt = np.log(np.clip(t, 1.0, e6.H))
    j = np.clip(np.searchsorted(e6.LNG, lt, side="right") - 1, 0, NG - 2)
    frac = np.clip((lt - e6.LNG[j]) / (e6.LNG[j + 1] - e6.LNG[j]), 0.0, 1.0)
    return j, frac


def strata(data, user, th):
    """stratum per review, known when the curve is issued (at the card's previous answer)."""
    import pandas as pd
    df = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}", columns=["card_id", "rating", "elapsed_days"])
    g = df.groupby("card_id")
    ans = g.cumcount().to_numpy() + 1
    prev_rating = g["rating"].shift(1).to_numpy()
    prev_el = g["elapsed_days"].shift(1).to_numpy()             # elapsed days at the issuing answer (-1 = new card)
    i = th - 1
    lapse = (prev_rating[i] == 1).astype(np.int64)
    abin = np.digitize(ans[i], [4, 17])                          # predicted answer number 1-3, 4-16, 17+
    learn = (prev_el[i] <= 0).astype(np.int64)                   # issuing answer was a same-day / first step
    return lapse * 6 + abin * 2 + learn


def card_half(data, user, th):
    """amendment A1 (report only): the review's card half (card_id parity), for a per-user density that excludes the
    review's own card."""
    import pandas as pd
    cid = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}", columns=["card_id"])["card_id"].to_numpy()
    return (cid[th - 1] % 2).astype(np.int64)


def load(dump, label, user):
    z = np.load(Path(dump) / f"{user}_{label.replace('/', '_')}_curve.npz")
    return z["review_th"].astype(np.int64), z["y"].astype(np.float64), z["cols"], z["p_ahead"]


def hist_job(args):
    dump, label, user, data = args
    th, y, cols, _ = load(dump, label, user)
    s = strata(data, user, th)
    j, frac = interp_weights(cols[:, 0].astype(np.float64))
    h = np.zeros((NS, NG))
    np.add.at(h, (s, j), 1 - frac); np.add.at(h, (s, j + 1), frac)
    half = card_half(data, user, th)
    hh = np.zeros((2, NS, NG))
    np.add.at(hh, (half, s, j), 1 - frac); np.add.at(hh, (half, s, j + 1), frac)
    return int(user), (h, hh)


def norm_w(h):
    tot = h.sum(-1, keepdims=True)
    return h / np.maximum(tot, 1e-300) + FLOOR


def replay_job(args):
    dump, label, user, data, w_pool, h_user, h_half = args
    th, y, cols, p_ahead = load(dump, label, user)
    t = cols[:, 0].astype(np.float64)
    s = strata(data, user, th)
    cnt = h_user.sum(-1)
    w_u = np.where((cnt >= MIN_USER)[:, None], norm_w(h_user), w_pool)
    half = card_half(data, user, th)
    w_x = [np.where((h_half[1 - k].sum(-1) >= MIN_USER)[:, None], norm_w(h_half[1 - k]), w_pool) for k in (0, 1)]
    w_x = np.stack(w_x)                                       # w_x[k] = density of the other card half
    out = {k: np.empty(len(y)) for k in ("P", "WPs", "WPu", "WPu1", "WPx")}
    viol = -np.inf
    for a in range(0, len(y), 50000):
        b = min(a + 50000, len(y))
        p, _ = e6.sample_grid(cols[a:b])
        out["P"][a:b] = e6.eval_table(e6.pava_dec(p), t[a:b])
        qs = wpava_dec(p, w_pool[s[a:b]])
        viol = max(viol, float(np.diff(qs, axis=1).max()))
        out["WPs"][a:b] = e6.eval_table(qs, t[a:b])
        out["WPu"][a:b] = e6.eval_table(wpava_dec(p, w_u[s[a:b]]), t[a:b])
        out["WPx"][a:b] = e6.eval_table(wpava_dec(p, w_x[half[a:b], s[a:b]]), t[a:b])
        if a == 0:   # check: unit weights through the weighted solver = EX06's PAVA
            out["WPu1"][a:b] = e6.eval_table(wpava_dec(p, np.ones_like(p)), t[a:b])
    u = {"C0": fork_basis_logit(cols, 1.0), "REF": logit(p_ahead), "P": logit(out["P"]), "WPs": logit(out["WPs"]),
         "WPu": logit(out["WPu"]), "WPx": logit(out["WPx"])}
    n0 = min(50000, len(y))
    check_unit = float(np.abs(out["WPu1"][:n0] - out["P"][:n0]).max())
    masks = slice_masks(data, user, th)
    masks["lt1h"] = t < 3600.0
    lapse = s >= 6
    for name, lo, hi in DELAYS:
        d = (t >= lo) & (t < hi)
        masks[f"lapse {name}"] = lapse & d
        masks[f"other {name}"] = ~lapse & d
    base = losses(u["C0"], y)
    rows = []
    for var, uu in u.items():
        ell = losses(uu, y)
        rows.append({"user_id": int(user), "variant": var, "n": int(len(y)), "loss": float(ell.sum()),
                     "loss_c0": float(base.sum()),
                     "slices": {k: [int(m.sum()), float(base[m].sum()), float(ell[m].sum())] for k, m in masks.items()}})
    return rows, {"user_id": int(user), "check_unit_max": check_unit,
                  "wps_max_rise": viol}


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def cmd_run(a):
    users = json.loads(Path(a.users).read_text())["users"]
    name = lambda u: Path(a.dump) / f"{u}_{a.label.replace('/', '_')}_curve.npz"
    present = sorted([u for u in users if name(u).exists()], key=lambda u: -name(u).stat().st_size)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    lib()
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool:
        H = dict(pool.map(hist_job, [(a.dump, a.label, u, a.data) for u in present]))
    print(f"[ex10 0] histograms {len(H)} users {time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(10)
    ordered = sorted(H)
    perm = rng.permutation(len(ordered))
    fold = {ordered[k]: int(perm[k] >= len(ordered) // 2) for k in range(len(ordered))}
    pooled = [sum(H[u][0] for u in ordered if fold[u] == f) for f in (0, 1)]
    np.savez(out / "densities.npz", pooled_fold0=pooled[0], pooled_fold1=pooled[1], grid=e6.G)
    (out / "folds.json").write_text(json.dumps({str(u): fold[u] for u in ordered}) + "\n")
    HH = {u: H[u][1] for u in H}
    H = {u: H[u][0] for u in H}
    pooled = [sum(H[u] for u in ordered if fold[u] == f) for f in (0, 1)]
    jobs = [(a.dump, a.label, u, a.data, norm_w(pooled[1 - fold[u]]), H[u], HH[u]) for u in present]
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool, open(out / "rows.jsonl", "w") as fh, \
            open(out / "side.jsonl", "w") as fs:
        for i, (rows, side) in enumerate(pool.imap_unordered(replay_job, jobs), 1):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fs.write(json.dumps(side) + "\n")
            if i % 50 == 0 or i == len(jobs):
                print(f"[ex10 0] {i}/{len(jobs)} users, {time.time() - t0:.0f}s", flush=True)


def boot(a_sum, c_sum, draws=2000):
    a_sum, c_sum = np.asarray(a_sum, float), np.asarray(c_sum, float)
    point = 100 * (a_sum.sum() / c_sum.sum() - 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a_sum), size=(draws, len(a_sum)))
    d = 100 * (a_sum[idx].sum(1) / c_sum[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}


def cmd_report(a):
    out = Path(a.out_dir)
    rows = [json.loads(l) for l in (out / "rows.jsonl").read_text().splitlines()]
    side = [json.loads(l) for l in (out / "side.jsonl").read_text().splitlines()]
    by = {}
    for r in rows:
        by.setdefault(r["variant"], {})[r["user_id"]] = r
    users = sorted(by["C0"])
    res = {"users": len(users), "reviews": int(sum(by["C0"][u]["n"] for u in users)), "vs_C0": {}, "pairs": {}, "slices": {},
           "checks": {"unit_weight_solver_eq_ex06_pava_max": max(s["check_unit_max"] for s in side),
                      "wps_max_rise_on_grid": max(s["wps_max_rise"] for s in side)}}
    # E1-like: P and C0 / REF reproduce EX06 phase D rows
    e6rows = {}
    for l in (Path(a.ex06_rows).read_text().splitlines() if a.ex06_rows != "none" else []):
        r = json.loads(l)
        e6rows[(r["variant"], r["user_id"])] = r["loss"]
    if e6rows:
      res["checks"]["reproduces_ex06_rows_max_rel"] = max(abs(by[v][u]["loss"] / e6rows[(v, u)] - 1)
                                                        for v in ("C0", "REF", "P") for u in users)
    for v in ("REF", "P", "WPs", "WPu", "WPx"):
        res["vs_C0"][v] = boot([by[v][u]["loss"] for u in users], [by["C0"][u]["loss"] for u in users])
    for x, c in (("WPs", "P"), ("WPs", "REF"), ("WPu", "WPs"), ("WPx", "WPs"), ("WPx", "REF")):
        res["pairs"][f"{x} vs {c}"] = boot([by[x][u]["loss"] for u in users], [by[c][u]["loss"] for u in users])
    g_ref = res["vs_C0"]["REF"]["pct"]
    res["share_of_REF_gain_kept"] = {v: round(res["vs_C0"][v]["pct"] / g_ref, 3) for v in ("P", "WPs", "WPu", "WPx")}
    for k in by["C0"][users[0]]["slices"]:
        n = sum(by["C0"][u]["slices"][k][0] for u in users)
        tot_c0 = sum(by["C0"][u]["loss"] for u in users)
        sl = {"reviews": int(n)}
        for v in ("REF", "P", "WPs", "WPu", "WPx"):
            sl[v] = boot([by[v][u]["slices"][k][2] for u in users], [by[v][u]["slices"][k][1] for u in users])
            # contribution of this slice to the overall difference vs C0, % of total C0 loss
            sl[f"{v}_contrib_pct_total"] = round(100 * sum(by[v][u]["slices"][k][2] - by[v][u]["slices"][k][1]
                                                           for u in users) / tot_c0, 4)
        res["slices"][k] = sl
    (out / "stage0.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("users", "reviews", "vs_C0", "pairs", "share_of_REF_gain_kept", "checks")}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    for k in ("dump", "label", "users", "data", "out-dir"):
        r.add_argument(f"--{k}", required=True)
    r.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("report")
    p.add_argument("--out-dir", required=True); p.add_argument("--ex06-rows", required=True)
    a = ap.parse_args()
    {"run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
