"""Big-model residual report: the scorer's curve (128-basis mixture + interpolated residual) vs the release fork's
`predict_curve` (basis mixture only), on the release SM91s2 dumps of EX01 (held-out users, every curve-labelled review).
Prints JSON: per-review |dp| quantiles, monotonicity of the residual-inclusive curve on a time grid, the interval at
target retention 0.9 with and without the residual (first crossing on a fine log grid), and one worked example.
usage: big_residual_numbers.py --dump DIR --label L --users F --sample N --out J
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/bulk/ML/anki-rwkv-work/wt/ex01/scripts")
from ex01_curve import basis_grids  # noqa: E402

ap = argparse.ArgumentParser()
for k in ("dump", "label", "users", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--sample", type=int, default=20000)
a = ap.parse_args()
users = json.loads(Path(a.users).read_text())["users"]
rng = np.random.default_rng(0)
rows = []
for u in rng.choice(users, size=40, replace=False):
    f = Path(a.dump) / f"{u}_{a.label.replace('/', '_')}_curve_all.npz"
    if not f.exists():
        continue
    z = np.load(f)
    take = rng.choice(len(z["y"]), size=min(len(z["y"]), a.sample // 40), replace=False)
    rows.append(z["cols"][take].astype(np.float64))
cols = np.concatenate(rows)
nb = (cols.shape[1] - 1) // 2
t, w, logits = cols[:, 0], cols[:, 1:1 + nb], cols[:, 1 + nb:]
s_space, point_space = basis_grids(nb, logits.shape[1])


def curves(tt):
    """(scorer p, fork p) at times tt [n, m] (seconds) for every sampled curve."""
    tc = np.maximum(1.0, tt)
    r = np.einsum("nk,nmk->nm", w, 0.9 ** (tc[..., None] / s_space))
    raw = 1e-5 + (1 - 2e-5) * r
    right = np.minimum(np.searchsorted(point_space, tc, side="left"), len(point_space) - 1)
    left = np.maximum(right - 1, 0)
    xl, xr = point_space[left], point_space[right]
    yl = np.take_along_axis(logits, left, axis=1); yr = np.take_along_axis(logits, right, axis=1)
    frac = np.where(xr > xl, (np.minimum(tc, xr) - xl) / np.where(xr > xl, xr - xl, 1.0), 0.0)
    res = 1e-5 + (1 - 2e-5) * (yl + (yr - yl) * frac)
    fork = raw
    scorer = 1 / (1 + np.exp(-(np.log(raw / (1 - raw)) + res)))
    return scorer, fork


ps, pf = curves(t[:, None])
dp = (ps - pf)[:, 0]
grid = np.geomspace(60.0, 36500 * 86400.0, 200)          # 1 minute .. 100 years
G = np.broadcast_to(grid, (len(t), len(grid)))
gs, gf = curves(G)
non_mono_s = (np.diff(gs, axis=1) > 1e-7).any(axis=1)
non_mono_f = (np.diff(gf, axis=1) > 1e-7).any(axis=1)


def first_crossing(p, target=0.9):
    below = p <= target
    idx = np.where(below.any(axis=1), below.argmax(axis=1), -1)
    return np.where(idx >= 0, grid[np.maximum(idx, 0)] / 86400.0, np.inf)


i_s, i_f = first_crossing(gs), first_crossing(gf)
ok = np.isfinite(i_s) & np.isfinite(i_f)
ratio = i_s[ok] / i_f[ok]
q = lambda x, p: [round(float(v), 6) for v in np.percentile(x, p)]
# worked example: the sampled curve closest to the median |log interval ratio| among the top decile
mid = np.flatnonzero(ok & (i_f >= 5) & (i_f <= 60))
r_mid = i_s[mid] / i_f[mid]
k = int(mid[np.argsort(np.abs(np.log(r_mid)))[int(0.9 * len(mid))]])   # a 90th-percentile difference among 5-60 day intervals
times_days = [1, 3, 7, 30, 90, 365]
es, ef = [], []
for d in times_days:
    s_, f_ = curves(np.full((len(t), 1), d * 86400.0))
    es.append(float(s_[k, 0])); ef.append(float(f_[k, 0]))
out = {
    "sampled_reviews": int(len(t)),
    "dp_at_observed_time (scorer - fork)": {"quantiles_1_5_25_50_75_95_99": q(dp, [1, 5, 25, 50, 75, 95, 99]),
                                            "mean_abs": round(float(np.abs(dp).mean()), 6), "max_abs": round(float(np.abs(dp).max()), 6)},
    "non_monotone_on_grid_share": {"scorer_curve": round(float(non_mono_s.mean()), 4), "fork_curve": round(float(non_mono_f.mean()), 4),
                                   "largest_rise_quantiles_50_90_99_scorer": q(np.diff(gs, axis=1).max(axis=1)[non_mono_s], [50, 90, 99]),
                                   "grid": "200 log-spaced points, 1 minute to 100 years, rise > 1e-7"},
    "interval_at_0.9_ratio scorer/fork (first crossing on the grid)": {
        "curves_with_both": int(ok.sum()), "quantiles_5_25_50_75_95": q(ratio, [5, 25, 50, 75, 95]),
        "share_differing_by_more_than_10pct": round(float((np.abs(np.log(ratio)) > np.log(1.1)).mean()), 4)},
    "worked_example": {"elapsed_days": times_days, "p_scorer": [round(x, 4) for x in es], "p_fork": [round(x, 4) for x in ef],
                       "interval_days_at_0.9": {"scorer": round(float(i_s[k]), 2), "fork": round(float(i_f[k]), 2)}},
}
Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
