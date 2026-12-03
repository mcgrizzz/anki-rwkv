#!/usr/bin/env python
"""EX07 phase D (artifacts/ex/ex07/design.md §4): non-inferiority of the table T0 vs the shipped Big curve C0, on EX01's
Big held-out benchmark dump. CPU only. Run after C1-C4 pass (checks/checks-c1-c4.json).

Table: v_j = m(g_j) on the grid exported by the Rust checks (grid-g129.json or, for the registered fallback, grid-g257.json), evaluated linear in
ln t, flat outside [1 s, 36,500 d]. Computed here in float64; `tablecheck` compares it with the Rust f32 tables.
  replay      per user: rows for C0 and T0 (EX01 slices + lt1h); side: |Δp| histograms (overall, by delay bin) and the
              max; intervals at every ρ in the set for D_max 36,500 and 365 on 100 seeded curves (fork search on C0 and
              on T0)
  tablecheck  python float64 table vs the Rust f32 tables for the first 1,000 check curves
usage: ex07_phase_d.py replay --dump B --label L --users F --data DATA --grid G --out rows.jsonl [--workers 16]
       ex07_phase_d.py tablecheck --grid G --curves C --n N --rust-tables T --out J
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

EX01 = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex01/scripts")
EX06 = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex06/artifacts/ex/ex06")
sys.path.insert(0, str(EX01)); sys.path.insert(0, str(EX06))
from ex01_curve import basis_grids   # noqa: E402
from ex01_fit import auc, logit, losses, slice_masks   # noqa: E402
from ex01_integration import fork_basis_logit   # noqa: E402
from ex06_phase_d import fork_search, curve_prob_fn   # noqa: E402

DAY = 86400.0
S_SPACE = basis_grids(128, 128)[0]
RHOS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99)
DMAX = (36500, 365)
HBINS = np.concatenate([[0.0], np.logspace(-10, 0, 201)])      # |Δp| histogram edges
DBINS = np.array([0, 60, 600, 3600, 6 * 3600, DAY, 7 * DAY, 30 * DAY, 365 * DAY, np.inf])
DNAMES = ["<1 min", "1-10 min", "10-60 min", "1-6 h", "6-24 h", "1-7 d", "7-30 d", "30-365 d", ">=1 y"]


def load_grid(path):
    g = np.array(json.loads(Path(path).read_text()), dtype=np.float64)
    assert len(g) in (129, 257) and np.all(np.diff(g) > 0)
    return g, np.log(g), 0.9 ** (np.maximum(g, 1.0)[:, None] / S_SPACE[None, :])


def table(w, B):
    return 1e-5 + (1 - 2e-5) * (w.astype(np.float64) @ B.T)


def eval_t(v, lng, t):
    lt = np.log(np.maximum(t, 1.0))
    j = np.clip(np.searchsorted(lng, lt, side="right") - 1, 0, len(lng) - 2)
    f = np.clip((lt - lng[j]) / (lng[j + 1] - lng[j]), 0.0, 1.0)
    r = np.arange(len(t))
    return v[r, j] + (v[r, j + 1] - v[r, j]) * f


def user_job(args):
    dump, label, user, data, grid = args
    g, lng, B = load_grid(grid)
    z = np.load(Path(dump) / f"{user}_{label.replace('/', '_')}_curve.npz")
    th = z["review_th"].astype(np.int64); y = z["y"].astype(np.float64); cols = z["cols"]
    t = cols[:, 0].astype(np.float64)
    zc = fork_basis_logit(cols, 1.0)
    pc = 1.0 / (1.0 + np.exp(-zc))
    pt = np.empty(len(y))
    for s in range(0, len(y), 100000):
        e = min(s + 100000, len(y))
        pt[s:e] = eval_t(table(cols[s:e, 1:129], B), lng, t[s:e])
    u = {"C0": zc, "T0": logit(pt)}
    masks = slice_masks(data, user, th); masks["lt1h"] = t < 3600.0
    base = losses(u["C0"], y)
    rows = []
    for var, uu in u.items():
        ell = losses(uu, y)
        rows.append({"user_id": int(user), "head": "curve", "variant": var, "n": int(len(y)), "loss": float(ell.sum()),
                     "loss_c0": float(base.sum()), "auc": auc(y, uu), "auc_c0": auc(y, u["C0"]),
                     "slices": {k: [int(mk.sum()), float(base[mk].sum()), float(ell[mk].sum())] for k, mk in masks.items()}})
    dp = np.abs(pt - pc)
    db = np.searchsorted(DBINS, t, side="right") - 1
    hist = {"all": np.histogram(dp, HBINS)[0].tolist()}
    for k, name in enumerate(DNAMES):
        hist[name] = np.histogram(dp[db == k], HBINS)[0].tolist()
    rng = np.random.default_rng(user)
    samp = np.sort(rng.choice(len(y), size=min(100, len(y)), replace=False))
    cs = cols[samp]
    vs = table(cs[:, 1:129], B)
    iv = {}
    for dmax in DMAX:
        for rho in RHOS:
            iv[f"{rho}|{dmax}"] = {"C0": fork_search(curve_prob_fn(cs, "fork"), len(samp), rho, dmax).tolist(),
                                   "T0": fork_search(lambda d: eval_t(vs, lng, d * DAY), len(samp), rho, dmax).tolist()}
    side = {"user_id": int(user), "n": int(len(y)), "dp_max": float(dp.max()), "dp_hist": hist,
            "dp_max_by_delay": {name: float(dp[db == k].max()) if (db == k).any() else None for k, name in enumerate(DNAMES)},
            "intervals": iv}
    return rows, side


def _init():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def cmd_replay(a):
    users = json.loads(Path(a.users).read_text())["users"]
    name = lambda u: Path(a.dump) / f"{u}_{a.label.replace('/', '_')}_curve.npz"
    present = sorted([u for u in users if name(u).exists()], key=lambda u: -name(u).stat().st_size)
    side_path = Path(str(a.out).replace(".jsonl", "") + "-side.jsonl")
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers, initializer=_init) as pool, open(a.out, "w") as fh, open(side_path, "w") as fs:
        for i, (rows, side) in enumerate(pool.imap_unordered(user_job, [(a.dump, a.label, u, a.data, a.grid) for u in present]), 1):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fs.write(json.dumps(side) + "\n")
            if i % 50 == 0 or i == len(present):
                print(f"[ex07 D] {i}/{len(present)} users, {time.time() - t0:.0f}s", flush=True)
    print(json.dumps({"users": len(present), "of": len(users), "out": a.out}))


def cmd_tablecheck(a):
    g, lng, B = load_grid(a.grid)
    x = np.frombuffer(Path(a.curves).read_bytes(), dtype="<f4").reshape(-1, 256)[:1000]
    rt = np.frombuffer(Path(a.rust_tables).read_bytes(), dtype="<f4").reshape(-1, len(g)).astype(np.float64)
    v = table(x[:, :128], B)
    d = float(np.abs(v - rt).max())
    out = {"check": "python float64 table vs Rust f32 table (first 1,000 check curves)", "max_abs": d, "pass": d <= 1e-6}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n"); print(json.dumps(out))
    raise SystemExit(0 if out["pass"] else 1)


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("replay")
    for k in ("dump", "label", "users", "data", "grid", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--workers", type=int, default=16)
    p = sub.add_parser("tablecheck")
    for k in ("grid", "curves", "rust-tables", "out"):
        p.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    {"replay": cmd_replay, "tablecheck": cmd_tablecheck}[a.cmd](a)


if __name__ == "__main__":
    main()
