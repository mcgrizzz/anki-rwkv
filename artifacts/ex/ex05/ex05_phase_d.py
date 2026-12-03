#!/usr/bin/env python
"""EX05 phase D (artifacts/ex/ex05/design.md §4-§6, amendment A1): replay on EX01's existing held-out dumps.

Built on EX01's R3 replay (scripts/ex01_integration.py, ex01_fit.py of the EX01 tree, imported unchanged), per user:
  C0, T, T_assign, IT, IT_assign      exactly R3's arms (λ = 30); integrity check 1 compares them with the recorded R3 rows
  IT@λ, IT_assign@λ                   candidate P's path: the I-T rule with prior strength λ in {30, 300, 3000, 30000, 300000}
                                      and λ = inf (integrity check 3: must equal C0 exactly)
  TBT, TBT_assign                     EX01's T+BT (benchmark fit population, EX01's frozen per-model priors), with the
                                      latest parameters (EX01's timing; check 2 compares the scorer-curve TBT row with the
                                      recorded EX01 row) and with the (θ, a, b) fitted on benchmark reviews strictly before
                                      the card's previous answer (assignment time)
Side outputs per user (no per-review data):
  cells  D2.1: sums of n, C0, IT_assign(30) and IT(30) losses by fit maturity at assignment (completed I-T blocks
         0 / 1-3 / 4-15 / 16+) x interval (elapsed < 1 d, 1-6 d, 7-29 d, 30+ d) x card answer number (<= 3, 4-16, 17+)
  var    D2.2 (exploratory, A1.3): block-only I-T fits (λ = 3) over complete 500-review blocks, card-clustered
         within-block sandwich variance of ln θ, between-block variance, lag-1 autocorrelation
Leak test (check 4): `leak` subcommand.

usage: ex05_phase_d.py replay --dump-all D --dump-bench B --label L --users F --data DATA --curve scorer|fork --model M
                              --set S --out rows.jsonl [--workers 6] [--device cuda]
       ex05_phase_d.py leak   --dump-all D --dump-bench B --label L --users F --data DATA --curve C --model M --out J
       ex05_phase_d.py check  --rows rows.jsonl --r3-rows R3 [--ex01-rows E] --out J
"""
import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

EX01 = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex01/scripts")
sys.path.insert(0, str(EX01))
from ex01_fit import BLOCK, INF, K1, LOG2_THETA, THETAS, auc, blocks, fit, losses, pen_t, slice_masks   # noqa: E402
from ex01_integration import block_choices, grid_logits, prev_answer_th   # noqa: E402

LAMS = [30.0, 300.0, 3000.0, 30000.0, 300000.0]
SEL = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex01/artifacts/ex/ex01/fit")
H = np.log(2.0) / 12.0   # grid step in ln θ
MAT = np.array([0, 1, 4, 16])                 # completed I-T blocks at assignment: 0 | 1-3 | 4-15 | 16+
IVL = np.array([0.0, 1.0, 7.0, 30.0])         # elapsed days: <1 | 1-6 | 7-29 | 30+
ANS = np.array([1, 4, 17])                    # card answer number: <=3 | 4-16 | 17+


def tbt_prior(model):
    return tuple(json.loads((SEL / f"selection-{model}-screen732.json").read_text())["frozen_priors"]["TBT"])


def run_tbt_params(U, y, lt, lb, la):
    """ex01_fit.run_tbt verbatim, also returning the parameters in force after each complete block (P[0] = identity)."""
    pen = pen_t(lt)
    out = U[:, K1].copy()
    k, a, b = K1, 1.0, 0.0
    P = [(K1, 1.0, 0.0)]
    for s, e in blocks(len(y)):
        yf = y[:s]
        for _ in range(3):
            cache = {}

            def f(j):
                if j not in cache:
                    cache[j] = losses(a * U[:s, j] + b, yf).sum() + pen[j]
                return cache[j]
            while True:
                cand = [j for j in (k - 1, k + 1) if 0 <= j < len(THETAS)]
                best = min(cand, key=f)
                if f(best) < f(k):
                    k = best
                else:
                    break
            a, b = fit(U[:s, k], yf, lb, la, w0=(a, b), iters=8)
        out[s:e] = a * U[s:e, k] + b
        P.append((k, a, b))
    return out, P


def tbt_apply(U, P, idx):
    """Corrected logits with the parameters P[idx[i]] for row i."""
    kk = np.array([p[0] for p in P])[idx]; aa = np.array([p[1] for p in P])[idx]; bb = np.array([p[2] for p in P])[idx]
    return aa * U[np.arange(len(idx)), kk] + bb


def prepare(dump_all, dump_bench, label, user, data, curve, device):
    """R3's replay_user preamble (same checks), returning everything the arms need."""
    import pandas as pd
    name = f"{user}_{label.replace('/', '_')}"
    a = np.load(Path(dump_all) / f"{name}_curve_all.npz")
    b = np.load(Path(dump_bench) / f"{name}_curve.npz")
    th_all = a["review_th"].astype(np.int64)
    if len(th_all) and not np.all(np.diff(th_all) > 0):
        raise ValueError(f"user {user}: all-scope review_th not strictly increasing")
    m = a["bench"].astype(bool)
    if not np.array_equal(th_all[m], b["review_th"].astype(np.int64)):
        raise ValueError(f"user {user}: benchmark reviews of the all-scope dump differ from EX01's dump")
    y_all = a["y"].astype(np.float64)
    U_all, kind = grid_logits(a["cols"], a["p_ahead"], curve, device)
    if curve == "scorer" and not np.array_equal(a["cols"][m], b["cols"]):
        raise ValueError(f"user {user}: benchmark curve inputs differ from EX01's dump")
    th = th_all[m]
    prev = prev_answer_th(data, user, th)
    cid = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}", columns=["card_id"])["card_id"].to_numpy()
    ans = pd.Series(cid).groupby(cid).cumcount().to_numpy() + 1
    return {"th_all": th_all, "y_all": y_all, "U_all": U_all, "m": m, "th": th, "prev": prev,
            "t_days": a["cols"][m][:, 0].astype(np.float64) / 86400.0, "ans": ans[th - 1], "cid_all": cid[th_all - 1]}


def arms(d, model, lams=LAMS, with_tbt=True):
    """θ indices (and TBT logits) per arm for the benchmark reviews."""
    th_all, y_all, U_all, m, th, prev = d["th_all"], d["y_all"], d["U_all"], d["m"], d["th"], d["prev"]
    L_all = losses(U_all, y_all[:, None])
    y = y_all[m]; U = U_all[m]; L = L_all[m]
    pos_all = np.flatnonzero(m)
    n_prev_all = np.searchsorted(th_all, prev, side="left")
    n_prev_bench = np.searchsorted(th, prev, side="left")
    pos_bench = np.arange(len(th))
    kb30 = block_choices(L, pen_t(30.0))
    ks = {"C0": np.full(len(th), K1), "T": kb30[pos_bench // BLOCK], "T_assign": kb30[n_prev_bench // BLOCK]}
    for lam in list(lams) + [INF]:
        kb = block_choices(L_all, pen_t(lam))
        ks[f"IT@{lam:g}"] = kb[pos_all // BLOCK]; ks[f"IT_assign@{lam:g}"] = kb[n_prev_all // BLOCK]
    ks["IT"], ks["IT_assign"] = ks["IT@30"], ks["IT_assign@30"]
    u = {v: U[np.arange(len(th)), k] for v, k in ks.items()}
    P = None
    if with_tbt:
        out, P = run_tbt_params(U, y, *tbt_prior(model))
        u["TBT"] = out
        u["TBT_assign"] = tbt_apply(U, P, n_prev_bench // BLOCK)
    return {"y": y, "U": U, "L": L, "L_all": L_all, "u": u, "ks": ks, "P": P, "n_prev_all": n_prev_all,
            "n_prev_bench": n_prev_bench}


def cells(d, r):
    """D2.1 sums by maturity x interval x card answer number."""
    mat = np.searchsorted(MAT, r["n_prev_all"] // BLOCK, side="right") - 1
    ivl = np.searchsorted(IVL, d["t_days"], side="right") - 1
    ab = np.searchsorted(ANS, d["ans"], side="right") - 1
    y = r["y"]
    out = np.zeros((4, 4, 3, 4))
    for j, v in enumerate((None, "C0", "IT_assign@30", "IT@30")):
        w = np.ones(len(y)) if v is None else losses(r["u"][v], y)
        np.add.at(out[..., j], (mat, ivl, ab), w)
    return out.tolist()


def theta_var(d, r):
    """D2.2 (exploratory): block-only fits over complete blocks of the I-T fit reviews."""
    L_all, cid = r["L_all"], d["cid_all"]
    nb = len(L_all) // BLOCK
    if nb < 8:
        return None
    pen = pen_t(3.0)
    lt, V, Vn, edge = [], [], [], 0
    for j in range(nb):
        Lb = L_all[j * BLOCK:(j + 1) * BLOCK]
        f = Lb.sum(0) + pen
        k = int(np.argmin(f))
        if k in (0, len(THETAS) - 1):
            edge += 1; continue
        curv = (f[k + 1] - 2 * f[k] + f[k - 1]) / H ** 2
        if not curv > 0:
            edge += 1; continue
        s = (Lb[:, k + 1] - Lb[:, k - 1]) / (2 * H)
        _, inv = np.unique(cid[j * BLOCK:(j + 1) * BLOCK], return_inverse=True)
        g = np.bincount(inv, weights=s)
        lt.append(LOG2_THETA[k] * np.log(2.0)); V.append(float((g ** 2).sum() / curv ** 2)); Vn.append(1.0 / curv)
    if len(lt) < 8:
        return {"blocks": nb, "usable": len(lt), "edge": edge}
    lt = np.array(lt); dev = lt - lt.mean()
    between = float(lt.var(ddof=1))
    return {"blocks": nb, "usable": len(lt), "edge": edge, "between_var": between,
            "within_var_clustered_mean": float(np.mean(V)), "within_var_naive_mean": float(np.mean(Vn)),
            "R_clustered": between / float(np.mean(V)) if np.mean(V) > 0 else None,
            "R_naive": between / float(np.mean(Vn)) if np.mean(Vn) > 0 else None,
            "lag1_autocorr": float((dev[1:] * dev[:-1]).sum() / (dev ** 2).sum()) if (dev ** 2).sum() > 0 else None}


def user_job(args):
    dump_all, dump_bench, label, user, data, curve, device, model, dset = args
    d = prepare(dump_all, dump_bench, label, user, data, curve, device)
    r = arms(d, model)
    y, U = r["y"], r["U"]
    masks = slice_masks(data, user, d["th"])
    base = losses(r["u"]["C0"], y)
    n_first = min(BLOCK, len(y))
    rows = []
    for var, u in r["u"].items():
        ell = losses(u, y)
        row = {"user_id": int(user), "model": model, "set": dset, "head": "curve", "variant": var, "curve": curve,
               "n": int(len(y)), "n_first": n_first, "n_fit_all": int(len(d["th_all"])), "loss": float(ell.sum()),
               "loss_c0": float(base.sum()), "loss_first": float(base[:n_first].sum()), "auc": auc(y, u),
               "auc_c0": auc(y, U[:, K1]),
               "slices": {s: [int(mk.sum()), float(base[mk].sum()), float(ell[mk].sum())] for s, mk in masks.items()}}
        if var in r["ks"]:
            row["theta_last"] = float(THETAS[r["ks"][var][-1]]) if len(y) else 1.0
        rows.append(row)
    side = {"user_id": int(user), "model": model, "set": dset, "curve": curve, "cells": cells(d, r), "var": theta_var(d, r),
            "theta_assign_hist_log2": np.histogram(LOG2_THETA[r["ks"]["IT_assign@30"]], bins=np.arange(-4.5, 4.6, 1.0))[0].tolist()}
    return rows, side


def _init():
    import os
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[v] = "1"


def cmd_replay(a):
    users = json.loads(Path(a.users).read_text())["users"]
    name = lambda u: Path(a.dump_all) / f"{u}_{a.label.replace('/', '_')}_curve_all.npz"
    present = sorted([u for u in users if name(u).exists()], key=lambda u: -name(u).stat().st_size)
    side_path = Path(str(a.out).replace(".jsonl", "") + "-side.jsonl")
    t0 = time.time()
    jobs = [(a.dump_all, a.dump_bench, a.label, u, a.data, a.curve, a.device, a.model, a.set) for u in present]
    ctx = mp.get_context("spawn")
    with ctx.Pool(a.workers, initializer=_init) as pool, open(a.out, "w") as fh, open(side_path, "w") as fs:
        for i, (rows, side) in enumerate(pool.imap_unordered(user_job, jobs), 1):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            fs.write(json.dumps(side) + "\n")
            if i % 50 == 0 or i == len(present):
                print(f"[ex05 D] {a.model}/{a.curve}: {i}/{len(present)} users, {time.time() - t0:.0f}s", flush=True)
    print(json.dumps({"users": len(present), "of": len(users), "curve": a.curve, "out": a.out, "side": str(side_path)}))


def cmd_leak(a):
    """Check 4: flipping the outcome of every review at or after a card's previous answer leaves the parameters used for
    that review bitwise unchanged (every IT_assign λ incl. inf, T_assign, TBT_assign); also IT_assign@inf = C0."""
    users = json.loads(Path(a.users).read_text())["users"]
    name = lambda u: Path(a.dump_bench) / f"{u}_{a.label.replace('/', '_')}_curve.npz"
    sizes = sorted((name(u).stat().st_size, u) for u in users if name(u).exists())
    rng = np.random.default_rng(0)
    small = [u for _, u in sizes[: max(8, len(sizes) // 2)]]
    pick = sorted(rng.choice(small, size=8, replace=False).tolist())
    res = {"check": "EX05 check 4 (leak) and check 3 (λ = inf = C0)", "model": a.model, "curve": a.curve, "users": [], "pass": True}
    for user in pick:
        d = prepare(a.dump_all, a.dump_bench, a.label, user, a.data, a.curve, a.device)
        r = arms(d, a.model)
        ok = {"inf_equals_C0": bool(np.array_equal(r["ks"]["IT_assign@inf"], r["ks"]["C0"])
                                    and np.array_equal(r["ks"]["IT@inf"], r["ks"]["C0"]))}
        cand = np.flatnonzero(d["prev"] > 0)
        sel = rng.choice(cand, size=min(5, len(cand)), replace=False) if len(cand) else []
        for i in sel:
            d2 = dict(d); y2 = d["y_all"].copy()
            flip = d["th_all"] >= d["prev"][i]
            y2[flip] = 1 - y2[flip]
            d2["y_all"] = y2
            r2 = arms(d2, a.model)
            for v in r["ks"]:
                if "assign" in v:
                    ok.setdefault(f"unchanged_{v}", True)
                    ok[f"unchanged_{v}"] &= bool(r["ks"][v][i] == r2["ks"][v][i])
            jb = r["n_prev_bench"][i] // BLOCK
            ok.setdefault("unchanged_TBT_assign_params", True)
            ok["unchanged_TBT_assign_params"] &= bool(r["P"][jb] == r2["P"][jb])
            ok.setdefault("flip_changes_something", False)
            ok["flip_changes_something"] |= bool(not np.array_equal(r["u"]["IT@30"], r2["u"]["IT@30"])
                                                 or not np.array_equal(r["u"]["TBT"], r2["u"]["TBT"]))
        res["users"].append({"user_id": int(user), "reviews_tested": int(len(sel)), **ok})
        res["pass"] &= all(ok.values())
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"pass": res["pass"], "model": a.model, "curve": a.curve,
                      "failed": [(r["user_id"], [k for k, v in r.items() if v is False]) for r in res["users"]]}))
    raise SystemExit(0 if res["pass"] else 1)


def cmd_check(a):
    """Checks 1 and 2: R3 arms vs the recorded R3 rows; TBT (scorer curve) vs the recorded EX01 rows; 1e-9 relative."""
    mine = {(r["user_id"], r["variant"]): r for r in map(json.loads, open(a.rows))}
    out = {"name": "EX05 checks 1-2", "rows": a.rows}
    for key, path, pairs in (("check1_r3", a.r3_rows, [(v, v) for v in ("C0", "T", "T_assign", "IT", "IT_assign")]),
                             ("check2_tbt", a.ex01_rows, [("TBT", "TBT")])):
        if not path:
            continue
        rec = [r for r in map(json.loads, open(path)) if r["head"] == "curve"]
        worst, n, miss = 0.0, 0, 0
        for mv, rv in pairs:
            for r in rec:
                if r["variant"] != rv:
                    continue
                k = (r["user_id"], mv)
                if k not in mine:
                    miss += 1; continue
                worst = max(worst, abs(mine[k]["loss"] - r["loss"]) / max(1.0, abs(r["loss"]))); n += 1
        out[key] = {"recorded": path, "compared": n, "missing": miss, "max_rel_diff": worst, "pass": miss == 0 and n > 0 and worst <= 1e-9}
    out["pass"] = all(v["pass"] for k, v in out.items() if k.startswith("check") and isinstance(v, dict))
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
    raise SystemExit(0 if out["pass"] else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for c in ("replay", "leak"):
        p = sub.add_parser(c)
        for k in ("dump-all", "dump-bench", "label", "users", "data", "model", "out"):
            p.add_argument(f"--{k}", required=True)
        p.add_argument("--curve", choices=("scorer", "fork"), required=True)
        p.add_argument("--device", default="cuda")
        if c == "replay":
            p.add_argument("--set", required=True); p.add_argument("--workers", type=int, default=6)
    p = sub.add_parser("check")
    p.add_argument("--rows", required=True); p.add_argument("--r3-rows", required=True); p.add_argument("--ex01-rows")
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"replay": cmd_replay, "leak": cmd_leak, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
