#!/usr/bin/env python
"""EX06 phase D (artifacts/ex/ex06/design.md): the projected Big curve P, its diagnostics and the integrity checks, on
EX01's Big held-out benchmark dump. CPU only.

  replay  per user: curve LogLoss rows for C0 (fork mixture), REF (scorer p_ahead), P (isotonic projection), RM (running
          minimum, diagnostic), INT (interpolation without projection, diagnostic), with EX01's slices plus "lt1h";
          side output: projection and interval diagnostics (aggregates and a seeded subsample)
  checks  E1 (C0/REF rows vs recorded R3 C0 rows) and E2-E6 on a seeded sample of 10,000 curves
usage: ex06_phase_d.py replay --dump B --label L --users F --data DATA --out rows.jsonl [--workers 16]
       ex06_phase_d.py checks --dump B --label L --users F --rows rows.jsonl --r3-dir R --out J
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
EX01 = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex01/scripts")
sys.path.insert(0, str(EX01))
from ex01_curve import basis_grids, curve_logit   # noqa: E402
from ex01_fit import auc, logit, losses, slice_masks   # noqa: E402
from ex01_integration import fork_basis_logit   # noqa: E402

DAY = 86400.0
H = 36500 * DAY
S_SPACE, TAU = basis_grids(128, 128)
G = np.concatenate([[1.0], TAU[1:], [H]])          # 129 points: 1 s, the 127 knots above 1 s, 36,500 days
LNG = np.log(G)
assert len(G) == 129 and np.all(np.diff(G) > 0) and TAU[1] > 1.0 and TAU[-1] < H
B = 0.9 ** (G[:, None] / S_SPACE[None, :])        # 129 x 128 basis table (float64)
RHOS = (0.80, 0.90, 0.95)
SUB_DAY = np.array([1.0 / DAY, 1 / 1440, 5 / 1440, 10 / 1440, 20 / 1440, 30 / 1440, 1 / 24, 2 / 24, 3 / 24, 4 / 24,
                    6 / 24, 8 / 24, 12 / 24, 16 / 24, 20 / 24], dtype=np.float32).astype(np.float64)
_LIB = None


def lib():
    global _LIB
    if _LIB is None:
        so = Path(os.environ.get("EX06_BUILD", "/tmp")) / f"libpava-ex06-{os.getpid()}.so"
        subprocess.run(["gcc", "-O2", "-shared", "-fPIC", "-o", str(so), str(HERE / "pava.c")], check=True)
        _LIB = ctypes.CDLL(str(so))
        for name, ct in (("pava_dec_f64", ctypes.c_double), ("pava_dec_f32", ctypes.c_float)):
            f = getattr(_LIB, name)
            f.argtypes = [ctypes.POINTER(ct), ctypes.POINTER(ct), ctypes.c_long, ctypes.c_int]; f.restype = None
    return _LIB


def pava_dec(p):
    p = np.ascontiguousarray(p)
    out = np.empty_like(p)
    if p.dtype == np.float64:
        lib().pava_dec_f64(p.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), p.shape[0], p.shape[1])
    else:
        lib().pava_dec_f32(p.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), p.shape[0], p.shape[1])
    return out


def sample_grid(cols):
    """p_full and the fork mixture m at the 129 grid points, per curve (rows of cols = [t, w(128), a(128)])."""
    w = cols[:, 1:129].astype(np.float64); a = cols[:, 129:257].astype(np.float64)
    m = 1e-5 + (1 - 2e-5) * (w @ B.T)                                            # N x 129
    lam = np.empty_like(m)                                                       # residual logit at the grid points
    f0 = (1.0 - TAU[0]) / (TAU[1] - TAU[0])
    lam[:, 0] = a[:, 0] + (a[:, 1] - a[:, 0]) * f0                               # 1 s: between τ0 and τ1
    lam[:, 1:128] = a[:, 0:127] + (a[:, 1:128] - a[:, 0:127]) * 1.0             # knots τ1..τ127 (as ex01_curve's interp)
    lam[:, 128] = a[:, 126] + (a[:, 127] - a[:, 126]) * 1.0                       # H: held at the last knot
    z = np.log(m / (1 - m)) + 1e-5 + (1 - 2e-5) * lam
    return 1.0 / (1.0 + np.exp(-z)), m


def eval_table(q, t):
    """P(t) for each row's table q (N x 129) at its own time t (N,): linear in ln t between grid points, flat outside."""
    lt = np.log(np.maximum(t, 1.0))
    j = np.clip(np.searchsorted(LNG, lt, side="right") - 1, 0, 127)
    frac = np.clip((lt - LNG[j]) / (LNG[j + 1] - LNG[j]), 0.0, 1.0)
    r = np.arange(len(t))
    return q[r, j] + (q[r, j + 1] - q[r, j]) * frac


def invert_exact(q, rho, dmax):
    """Design §2 inversion: integer interval days and the unrounded crossing t* (seconds; nan when an endpoint rule applies)."""
    T = dmax * DAY
    pT = eval_table(q, np.full(len(q), T))
    early = q[:, 0] <= rho
    late = (~early) & (pT > rho)
    mid = ~(early | late)
    days = np.where(early, 1, dmax).astype(np.int64)
    tstar = np.full(len(q), np.nan)
    if mid.any():
        qm = q[mid]
        j = np.argmax(qm[:, 1:] <= rho, axis=1)
        qa, qb = qm[np.arange(len(j)), j], qm[np.arange(len(j)), j + 1]
        lt = LNG[j] + (qa - rho) / (qa - qb) * (LNG[j + 1] - LNG[j])
        ts = np.exp(lt)
        tstar[mid] = ts
        days[mid] = np.clip(np.ceil(ts / DAY), 1, dmax).astype(np.int64)
    return days, tstar


def search_days(dmax):
    if dmax <= 30:
        return np.arange(1, dmax + 1, dtype=np.float64)
    d, day = list(range(1, 31)), 45
    while day < dmax:
        d.append(day); day = int(day * 1.5)
    d.append(dmax)
    return np.array(d, dtype=np.float64)


def fork_search(predict, n, rho, dmax):
    """Vectorised port of the release fork's crossings_on_grid + crossing_between + clamped_interval_days.
    predict(days (n,)) -> probability per curve. Returns integer days per curve."""
    m1 = predict(np.ones(n)) - rho
    pts = np.concatenate([SUB_DAY, search_days(dmax)])
    allowed = np.ones((n, len(pts)), dtype=bool)
    allowed[:, :len(SUB_DAY)] = (m1 <= 0)[:, None]
    M = np.stack([predict(np.full(n, p)) - rho for p in pts], axis=1)
    hit = (M <= 0) & allowed
    first = np.where(hit.any(1), np.argmax(hit, axis=1), -1)
    res = np.full(n, float(dmax))
    rows = np.flatnonzero(first >= 0)
    if len(rows):
        fi = first[rows]
        prev_idx = np.full(len(rows), -1)
        for k in range(len(pts)):      # previous allowed point before the first hit
            ok = allowed[rows, k] & (k < fi)
            prev_idx = np.where(ok, k, prev_idx)
        low = np.where(prev_idx >= 0, pts[np.maximum(prev_idx, 0)], 0.0)
        lowm = np.where(prev_idx >= 0, M[rows, np.maximum(prev_idx, 0)], predict_rows(predict, n, rows, np.zeros(len(rows))) - rho)
        high = pts[fi]; highm = M[rows, fi]
        cross = high.copy()
        need = lowm > 0
        if need.any():
            rn = rows[need]   # curve index of each Illinois slot
            cross[need] = illinois(lambda r, d: predict_rows(predict, n, rn[r], d) - rho, rn, low[need], lowm[need], high[need], highm[need])
        res[rows] = np.minimum(cross, dmax)
    return np.clip(np.ceil(res), 1, dmax).astype(np.int64)


def predict_rows(predict, n, rows, days):
    full = np.ones(n)
    full[rows] = days
    return predict(full)[rows]


def illinois(margin, idx, low, lowm, high, highm):
    low, lowm, high, highm = low.astype(np.float64), lowm.astype(np.float64), high.astype(np.float64), highm.astype(np.float64)
    last = np.zeros(len(idx), dtype=np.int64)
    active = np.ones(len(idx), dtype=bool)
    for _ in range(64):
        tol = np.maximum(1.0 / DAY, high * 1e-6)
        active &= ~((high - low <= tol) | (lowm <= highm))
        if not active.any():
            break
        a = np.flatnonzero(active)
        day = (low[a] * highm[a] - high[a] * lowm[a]) / (highm[a] - lowm[a])
        bad = ~((day > low[a]) & (day < high[a]))
        day[bad] = 0.5 * (low[a][bad] + high[a][bad])
        dm = margin(a, day)
        up = dm > 0
        ia, ib = a[up], a[~up]
        highm[ia] = np.where(last[ia] == -1, highm[ia] * 0.5, highm[ia]); low[ia] = day[up]; lowm[ia] = dm[up]; last[ia] = -1
        lowm[ib] = np.where(last[ib] == 1, lowm[ib] * 0.5, lowm[ib]); high[ib] = day[~up]; highm[ib] = dm[~up]; last[ib] = 1
    return high


def curve_prob_fn(cols, kind):
    """predict(days) for the C0 (fork) or REF (full) curve of each row of cols."""
    def f(days):
        c = cols.copy(); c[:, 0] = (days * DAY).astype(np.float64)
        if kind == "fork":
            z = fork_basis_logit(c, 1.0)
        else:
            z, _ = curve_logit(c, "basis", 1.0)
        return 1.0 / (1.0 + np.exp(-z))
    return f


# ------------------------------------------------------------------ replay
def user_job(args):
    dump, label, user, data = args
    z = np.load(Path(dump) / f"{user}_{label.replace('/', '_')}_curve.npz")
    th = z["review_th"].astype(np.int64); y = z["y"].astype(np.float64); cols = z["cols"]
    t = cols[:, 0].astype(np.float64)
    u = {"C0": fork_basis_logit(cols, 1.0), "REF": logit(z["p_ahead"])}
    pP, pRM, pINT = np.empty(len(y)), np.empty(len(y)), np.empty(len(y))
    changed, dev_full, dev_fork = np.zeros(len(y), bool), np.empty(len(y)), np.empty(len(y))
    rng = np.random.default_rng(user)
    samp = np.sort(rng.choice(len(y), size=min(100, len(y)), replace=False))
    q_s = None
    for s in range(0, len(y), 50000):
        e = min(s + 50000, len(y))
        p, m = sample_grid(cols[s:e])
        q = pava_dec(p)
        rm = np.minimum.accumulate(p, axis=1)
        pP[s:e] = eval_table(q, t[s:e]); pRM[s:e] = eval_table(rm, t[s:e]); pINT[s:e] = eval_table(p, t[s:e])
        changed[s:e] = np.any(q != p, axis=1)
        dev_full[s:e] = np.abs(q - p).max(1); dev_fork[s:e] = np.abs(q - m).max(1)
        inside = samp[(samp >= s) & (samp < e)] - s
        q_s = q[inside] if q_s is None else np.vstack([q_s, q[inside]])
    u["P"], u["RM"], u["INT"] = logit(pP), logit(pRM), logit(pINT)
    masks = slice_masks(data, user, th)
    masks["lt1h"] = t < 3600.0
    base = losses(u["C0"], y)
    rows = []
    for var, uu in u.items():
        ell = losses(uu, y)
        rows.append({"user_id": int(user), "head": "curve", "variant": var, "n": int(len(y)), "loss": float(ell.sum()),
                     "loss_c0": float(base.sum()), "auc": auc(y, uu), "auc_c0": auc(y, u["C0"]),
                     "slices": {k: [int(mk.sum()), float(base[mk].sum()), float(ell[mk].sum())] for k, mk in masks.items()}})
    # interval diagnostics on the seeded subsample of curves
    cs = cols[samp]
    iv = {}
    for rho in RHOS:
        dP, _ = invert_exact(q_s, rho, 36500)
        dC0 = fork_search(curve_prob_fn(cs, "fork"), len(samp), rho, 36500)
        dREF = fork_search(curve_prob_fn(cs, "full"), len(samp), rho, 36500)
        iv[str(rho)] = {"P": dP.tolist(), "C0": dC0.tolist(), "REF": dREF.tolist()}
    side = {"user_id": int(user), "n": int(len(y)), "changed": int(changed.sum()),
            "dev_full_sample": dev_full[samp].round(7).tolist(), "dev_fork_sample": dev_fork[samp].round(7).tolist(),
            "dev_full_max": float(dev_full.max()), "intervals": iv}
    return rows, side


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def cmd_replay(a):
    users = json.loads(Path(a.users).read_text())["users"]
    name = lambda u: Path(a.dump) / f"{u}_{a.label.replace('/', '_')}_curve.npz"
    present = sorted([u for u in users if name(u).exists()], key=lambda u: -name(u).stat().st_size)
    lib()
    side_path = Path(str(a.out).replace(".jsonl", "") + "-side.jsonl")
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool, open(a.out, "w") as fh, open(side_path, "w") as fs:
        for i, (rows, side) in enumerate(pool.imap_unordered(user_job, [(a.dump, a.label, u, a.data) for u in present]), 1):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fs.write(json.dumps(side) + "\n")
            if i % 50 == 0 or i == len(present):
                print(f"[ex06 D] {i}/{len(present)} users, {time.time() - t0:.0f}s", flush=True)
    print(json.dumps({"users": len(present), "of": len(users), "out": a.out}))


# ------------------------------------------------------------------ checks E1-E6
def iso_dec_minmax(p):
    """Independent O(n^2) isotonic (non-increasing) regression by the min-max formula: q_j = min_{i<=j} max_{k>=j} mean(p[i..k])."""
    n = p.shape[1]
    c = np.concatenate([np.zeros((len(p), 1)), np.cumsum(p, axis=1)], axis=1)
    out = np.empty_like(p)
    for j in range(n):
        i = np.arange(j + 1); k = np.arange(j, n)
        A = (c[:, k + 1][:, None, :] - c[:, i][:, :, None]) / (k[None, :] - i[:, None] + 1)[None]   # rows x i x k
        out[:, j] = A.max(axis=2).min(axis=1)
    return out


def cmd_checks(a):
    res = {"check": "EX06 integrity checks E1-E6 (design §6)"}
    # E1
    mine = {(r["user_id"], r["variant"]): r["loss"] for r in map(json.loads, open(a.rows))}
    for var, f in (("C0", "ex01-r3-rows-big-fork.jsonl"), ("REF", "ex01-r3-rows-big-scorer.jsonl")):
        rec = [r for r in map(json.loads, open(Path(a.r3_dir) / f)) if r["variant"] == "C0" and r["head"] == "curve"]
        worst, miss = 0.0, 0
        for r in rec:
            k = (r["user_id"], var)
            if k not in mine:
                miss += 1; continue
            worst = max(worst, abs(mine[k] - r["loss"]) / max(1.0, abs(r["loss"])))
        res[f"E1_{var}"] = {"compared": len(rec) - miss, "missing": miss, "max_rel_diff": worst, "pass": miss == 0 and worst <= 1e-9}
    # sample 10,000 curves (seeded) across users
    users = json.loads(Path(a.users).read_text())["users"]
    rng = np.random.default_rng(6)
    pick = rng.choice(users, size=100, replace=False)
    C = []
    for u in pick:
        f = Path(a.dump) / f"{u}_{a.label.replace('/', '_')}_curve.npz"
        if f.exists():
            cols = np.load(f)["cols"]
            C.append(cols[rng.choice(len(cols), size=min(100, len(cols)), replace=False)])
    cols = np.vstack(C)
    n = len(cols)
    p, m = sample_grid(cols)
    # E2: grid sampling = ex01_curve at the grid times; projection properties; PAVA = min-max solver
    worst = 0.0
    for j in range(129):
        c = cols.copy(); c[:, 0] = G[j]
        zz, _ = curve_logit(c, "basis", 1.0)
        worst = max(worst, float(np.abs(1 / (1 + np.exp(-zz)) - p[:, j]).max()))
    q = pava_dec(p)
    mono_p = np.all(np.diff(p, axis=1) <= 0, axis=1)
    e2 = {"sample_curves": n, "grid_vs_ex01_curve_max_abs": worst, "q_nonincreasing": bool(np.all(np.diff(q, axis=1) <= 0)),
          "q_within_range": bool(np.all((q >= p.min(1, keepdims=True) - 1e-15) & (q <= p.max(1, keepdims=True) + 1e-15))),
          "q_equals_p_where_monotone": bool(np.array_equal(q[mono_p], p[mono_p])), "already_monotone_share": float(mono_p.mean())}
    mm = np.vstack([iso_dec_minmax(p[s:s + 200]) for s in range(0, n, 200)])
    e2["pava_vs_minmax_max_abs"] = float(np.abs(mm - q).max())
    e2["pass"] = (worst <= 1e-12 and e2["q_nonincreasing"] and e2["q_within_range"] and e2["q_equals_p_where_monotone"]
                  and e2["pava_vs_minmax_max_abs"] <= 1e-12)
    res["E2"] = e2
    # E3: dense monotonicity of P
    fr = np.linspace(0, 1, 17)
    tt = np.unique(np.concatenate([np.exp(LNG[j] + fr * (LNG[j + 1] - LNG[j])) for j in range(128)] + [[0.5, 1.0, H, 2 * H]]))
    Pd = np.stack([eval_table(q, np.full(n, x)) for x in tt], axis=1)
    res["E3"] = {"points": int(len(tt)), "max_increase": float(np.diff(Pd, axis=1).max()), "pass": bool(np.all(np.diff(Pd, axis=1) <= 0))}
    # E4: exact inverse vs bisection on P; E5: fork search on P vs exact inverse
    e4, e5 = {"pass": True}, {"pass": True}
    for rho in (0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99):
        days, ts = invert_exact(q, rho, 36500)
        mid = ~np.isnan(ts)
        lo, hi = np.full(mid.sum(), 1.0), np.full(mid.sum(), 36500 * DAY)
        qm = q[mid]
        for _ in range(200):
            md = np.sqrt(lo * hi)
            le = eval_table(qm, md) <= rho
            hi = np.where(le, md, hi); lo = np.where(le, lo, md)
        dd = float(np.abs(hi - ts[mid]).max() / DAY) if mid.any() else 0.0
        early, late = q[:, 0] <= rho, eval_table(q, np.full(n, 36500 * DAY)) > rho
        e4[str(rho)] = {"interior": int(mid.sum()), "early_1d": int(early.sum()), "late_max": int(late.sum()), "max_abs_days": dd,
                        "endpoint_ok": bool(np.all(days[early] == 1) and np.all(days[late & ~early] == 36500))}
        e4["pass"] &= dd <= 1e-6 and e4[str(rho)]["endpoint_ok"]
        fd = fork_search(lambda dys: eval_table(q, dys * DAY), n, rho, 36500)
        agree = float((fd == days).mean())
        diffs = np.flatnonzero(fd != days)
        expl = all(abs(ts[i] / DAY - round(ts[i] / DAY)) * DAY <= max(1.0, ts[i] * 1e-6) * 2 for i in diffs if not np.isnan(ts[i]))
        e5[str(rho)] = {"agree_share": agree, "differences": int(len(diffs)), "all_at_day_boundary_within_tolerance": bool(expl)}
        e5["pass"] &= agree >= 0.999 and expl
    res["E4"], res["E5"] = e4, e5
    # E6: float32 implementation vs float64
    w32 = cols[:, 1:129].astype(np.float32); a32 = cols[:, 129:257].astype(np.float32)
    B32 = B.astype(np.float32)
    m32 = np.float32(1e-5) + np.float32(1 - 2e-5) * (w32 @ B32.T)
    lam32 = np.empty_like(m32)
    T32 = TAU.astype(np.float32)
    lam32[:, 0] = a32[:, 0] + (a32[:, 1] - a32[:, 0]) * ((np.float32(1.0) - T32[0]) / (T32[1] - T32[0]))
    lam32[:, 1:128] = a32[:, 1:128]; lam32[:, 128] = a32[:, 127]
    z32 = np.log(m32 / (np.float32(1) - m32)) + np.float32(1e-5) + np.float32(1 - 2e-5) * lam32
    p32 = (np.float32(1) / (np.float32(1) + np.exp(-z32))).astype(np.float32)
    q32 = pava_dec(p32)
    tr = cols[:, 0].astype(np.float64)
    d = float(np.abs(eval_table(q32.astype(np.float64), tr) - eval_table(q, tr)).max())
    res["E6"] = {"max_abs_dp_at_review_times": d, "max_abs_dq_grid": float(np.abs(q32 - q).max()), "pass": d <= 1e-5}
    res["pass"] = all(v["pass"] for k, v in res.items() if isinstance(v, dict) and "pass" in v)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: (v["pass"] if isinstance(v, dict) else v) for k, v in res.items()}))
    raise SystemExit(0 if res["pass"] else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("replay")
    for k in ("dump", "label", "users", "data", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("checks")
    for k in ("dump", "label", "users", "rows", "r3-dir", "out"):
        p.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    {"replay": cmd_replay, "checks": cmd_checks}[a.cmd](a)


if __name__ == "__main__":
    main()
