"""EX01: the release curve heads in numpy, with the per-user whole-curve time scale θ (artifacts/ex/ex01/design.md).

A dump row (scorer option EX01_DUMP_CURVE=1, `<user>_<label>_curve.npz`) holds `cols` = [t, w..., params...]:
  3-term power-law heads (Small SM118, Tiny SM130): w (3, softmax), s_raw (3), d_raw (3); residual logit = 1e-5 constant
      R(t) = sum_i w_i (1 + t / (1e-7 + S_i))^(-d_i), S = exp(clip(s_raw, ±25)), d = exp(clip(d_raw, ±25))   (variant_model.py)
  basis heads (Big SM91s2): w (128, softmax), interpolation logits (128)
      R(t) = sum_i w_i 0.9^(t / s_space_i);  residual = linear interpolation of the logits on point_space   (rwkv/model/srs_model.py)
  raw = 1e-5 + (1 - 2e-5) R(t);  p = sigmoid(logit(raw) + residual),  t clamped to >= 1 as in the model.
Whole-curve time scaling: every time constant times θ (S_i, s_space and point_space), the clamp stays on the real t.
θ = 1 reproduces the model. For θ < 1 the scaled point_space of Big may end before t: the residual is then held at the
last point (the model has no rule there; the count of such reviews is reported).

usage: python scripts/ex01_curve.py check3 --dump <dir> --label <label> [--kind power|basis] [--tol 1e-6]
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

S_POINT_SPREAD, S_MAX, POINT_SPREAD, MAX_E = 18.5, 22.0, 18.5, 21.0


def _grid(spread, n):
    return np.exp(np.linspace(0, spread, n, dtype=np.float32)).astype(np.float32)   # torch.exp(torch.linspace) in float32


def basis_grids(n_curves=128, n_points=128):
    s_space = (np.float32(0.1) + (_grid(S_POINT_SPREAD, n_curves) - 1) * np.float32(np.e ** (S_MAX - S_POINT_SPREAD))).astype(np.float64)
    point_space = (np.float32(0.5) + (_grid(POINT_SPREAD, n_points) - 1) * np.float32(np.e ** (MAX_E - POINT_SPREAD))).astype(np.float64)
    return s_space, point_space


def split(cols, kind):
    t = cols[:, 0].astype(np.float64)
    if kind == "power":
        return t, cols[:, 1:4].astype(np.float64), cols[:, 4:7].astype(np.float64), cols[:, 7:10].astype(np.float64)
    n = (cols.shape[1] - 1) // 2
    return t, cols[:, 1:1 + n].astype(np.float64), cols[:, 1 + n:1 + 2 * n].astype(np.float64), None


def curve_logit(cols, kind, theta=1.0):
    """Curve logit per review (float64) at time scale theta (scalar or per-review array); also the count of reviews
    whose t falls beyond the scaled point grid (Big, θ < 1)."""
    theta = np.asarray(theta, dtype=np.float64)
    if kind == "power":
        t, w, s_raw, d_raw = split(cols, kind)
        t = np.maximum(1.0, t)
        s = np.exp(np.clip(s_raw, -25, 25)) * (theta[..., None] if theta.ndim else theta)
        d = np.exp(np.clip(d_raw, -25, 25))
        r = np.sum(w * np.exp(-d * np.log1p(t[:, None] / (1e-7 + s))), axis=-1)
        raw = 1e-5 + (1 - 2e-5) * r
        return np.log(raw / (1 - raw)) + 1e-5, 0
    t, w, logits, _ = split(cols, kind)
    s_space, point_space = basis_grids(w.shape[1], logits.shape[1])
    th = theta[..., None] if theta.ndim else theta
    tc = np.maximum(1.0, t)
    r = np.sum(w * 0.9 ** (tc[:, None] / (s_space * th)), axis=-1)
    raw = 1e-5 + (1 - 2e-5) * r
    ps = point_space * th if theta.ndim == 0 else None
    beyond = 0
    res = np.empty(len(t))
    rows = np.arange(len(t))
    if ps is not None:
        right = np.searchsorted(ps, tc, side="left")
        beyond = int((right >= len(ps)).sum())
        right = np.minimum(right, len(ps) - 1)
        left = np.maximum(right - 1, 0)
        xl, xr = ps[left], ps[right]
        yl, yr = logits[rows, left], logits[rows, right]
        frac = np.where(xr > xl, (np.minimum(tc, xr) - xl) / np.where(xr > xl, xr - xl, 1.0), 0.0)
        res = 1e-5 + (1 - 2e-5) * (yl + (yr - yl) * frac)
    else:
        for i in rows:   # per-review θ (only used outside the fits)
            ps_i = point_space * theta[i]
            right = min(int(np.searchsorted(ps_i, tc[i], side="left")), len(ps_i) - 1)
            beyond += int(tc[i] > ps_i[-1])
            left = max(right - 1, 0)
            xl, xr = ps_i[left], ps_i[right]
            frac = (min(tc[i], xr) - xl) / (xr - xl) if xr > xl else 0.0
            res[i] = 1e-5 + (1 - 2e-5) * (logits[i, left] + (logits[i, right] - logits[i, left]) * frac)
    return np.log(raw / (1 - raw)) + res, beyond


def check3(args):
    files = sorted(glob.glob(os.path.join(args.dump, f"*_{args.label.replace('/', '_')}_curve.npz")))
    worst, n, beyond, users = 0.0, 0, 0, []
    for f in files:
        z = np.load(f)
        cols = z["cols"]
        kind = args.kind or ("power" if cols.shape[1] == 10 else "basis")
        u, b = curve_logit(cols, kind)
        p = 1 / (1 + np.exp(-u))
        d = float(np.max(np.abs(p - z["p_ahead"].astype(np.float64)))) if len(p) else 0.0
        worst, n, beyond = max(worst, d), n + len(p), beyond + b
        users.append({"file": os.path.basename(f), "reviews": int(len(p)), "max_abs_dp": d})
    ok = bool(files) and worst <= args.tol
    out = {"check": "EX01 check 3: p recomputed from the dumped curve inputs at θ = 1 vs the scorer's p_ahead",
           "label": args.label, "users": len(files), "reviews": n, "max_abs_dp": worst, "tol": args.tol,
           "beyond_point_grid": beyond, "pass": ok, "per_user": users}
    print(json.dumps({k: v for k, v in out.items() if k != "per_user"}))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check3"); c.add_argument("--dump", required=True); c.add_argument("--label", required=True)
    c.add_argument("--kind", choices=("power", "basis")); c.add_argument("--tol", type=float, default=1e-6); c.add_argument("--out")
    a = ap.parse_args()
    {"check3": check3}[a.cmd](a)
