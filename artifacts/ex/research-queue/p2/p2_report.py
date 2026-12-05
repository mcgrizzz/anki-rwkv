#!/usr/bin/env python
"""Prompt 2 read-out (design.md "Read-out"): per arm vs the matched control on one cohort, from the scorer's EX01 curve
dumps (REF, benchmark rows: y, p_instant, p_ahead, cols = [t, 128 mixture weights, 128 residual logits]).

  deployed monotone curve = the fork's mixture-only curve (ex01_integration.fork_basis_logit), benchmark rows  PRIMARY
  benchmark curve         = p_ahead (residual included)
  instant                 = p_instant; also vs SM188 when its dump is given
  curve calibration       = mean signed bias (y - p) and the 70-cell max |bias| (curve deciles with Step 1's 732 edges x
                            7 show-time delay bins, cells >= 1,000 rows) and 15-bin equal-mass ECE, for both curves.
Delta% = 100 x (sum LL arm / sum LL control - 1) over users present in both with equal benchmark rows; paired user
bootstrap 2,000 draws, default_rng(0), 95% percentile CI.
usage: p2_report.py --dump ARM=DIR:LABEL ... --control ARM --sm188 DIR:LABEL --edges STEP1_JSON --data DATA --out JSON
"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/bulk/ML/anki-rwkv-work/wt/ex01/scripts")
H = 3600.0
OWN_BINS = [600, H, 24 * H, 7 * 24 * H, 30 * 24 * H, 90 * 24 * H]
EPS = 1e-5


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def load(args):
    d, label, u = args
    from ex01_integration import fork_basis_logit
    z = np.load(Path(d) / f"{u}_{label.replace('/', '_')}_curve.npz")
    cols = z["cols"]
    mono = 1 / (1 + np.exp(-fork_basis_logit(cols, 1.0)))
    return u, {"th": z["review_th"], "y": z["y"].astype(float), "inst": z["p_instant"].astype(float),
               "full": z["p_ahead"].astype(float), "mono": mono, "t": cols[:, 0].astype(float)}


def boot(a, c, draws=2000):
    a, c = np.asarray(a, float), np.asarray(c, float)
    rng = np.random.default_rng(0); idx = rng.integers(0, len(a), size=(draws, len(a)))
    d = 100 * (a[idx].sum(1) / c[idx].sum(1) - 1)
    return {"pct": round(float(100 * (a.sum() / c.sum() - 1)), 4),
            "ci": [round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]}


def calib(y, p, edges):
    dec = np.clip(np.searchsorted(edges, p, side="right"), 0, 9)
    return dec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", nargs="+", required=True); ap.add_argument("--control", required=True)
    ap.add_argument("--sm188"); ap.add_argument("--edges", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    specs = dict(s.split("=", 1) for s in a.dump)
    if a.sm188:
        specs["SM188"] = a.sm188
    edges = np.array(json.loads(Path(a.edges).read_text())["decile_edges_from_732"])
    data = {}
    for arm, spec in specs.items():
        d, label = spec.split(":", 1)
        users = sorted(int(p.name.split("_")[0]) for p in Path(d).glob(f"*_{label.replace('/', '_')}_curve.npz"))
        with Pool(24) as pool:
            data[arm] = dict(pool.map(load, [(d, label, u) for u in users]))
    C = data[a.control]
    res = {"control": a.control, "arms": {}}
    for arm in [x for x in data if x != a.control]:
        A = data[arm]
        users = sorted(u for u in set(A) & set(C) if np.array_equal(A[u]["th"], C[u]["th"]))
        out = {"users": len(users), "rows": int(sum(len(C[u]["y"]) for u in users))}
        heads = (("deployed_monotone_curve", "mono"), ("benchmark_curve", "full"), ("instant", "inst")) if arm != "SM188" \
            else (("instant", "inst"),)
        for name, k in heads:
            out[name] = boot([ll(A[u]["y"], A[u][k]).sum() for u in users], [ll(C[u]["y"], C[u][k]).sum() for u in users])
        res["arms"][arm] = out
    # calibration per model (own rows)
    res["calibration"] = {}
    for arm, D in data.items():
        if arm == "SM188":
            continue
        y = np.concatenate([D[u]["y"] for u in D]); t = np.concatenate([D[u]["t"] for u in D])
        cal = {}
        for name, k in (("deployed_monotone_curve", "mono"), ("benchmark_curve", "full")):
            p = np.concatenate([D[u][k] for u in D])
            cell = np.clip(np.searchsorted(edges, p, side="right"), 0, 9) * 7 + np.digitize(t, OWN_BINS)
            n = np.bincount(cell, minlength=70); b = np.bincount(cell, y - p, 70)
            bias = np.where(n >= 1000, b / np.maximum(n, 1), np.nan)
            order = np.argsort(p); bins = np.array_split(order, 15)
            ece = sum(len(x) * abs(y[x].mean() - p[x].mean()) for x in bins) / len(y)
            cal[name] = {"mean_bias": round(float((y - p).mean()), 5), "max_abs_cell_bias": round(float(np.nanmax(np.abs(bias))), 5),
                         "cells": int((n >= 1000).sum()), "ece15": round(float(ece), 5)}
        res["calibration"][arm] = cal
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
