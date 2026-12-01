"""EX01: per-user online corrections of the curve head from the EX01 curve dumps (artifacts/ex/ex01/design.md).

Variants (curve head): C0 (uncorrected), BT (bias + temperature, SM66's Newton fit), T (whole-curve time scale θ_u),
T+BT (θ_u then BT, alternating 3 rounds). Instant head: iBT (BT on logit(p_instant)), reported only.
Online protocol (SM66): the user's benchmark reviews in review_th order; refit after every BLOCK = 500 reviews on all
earlier reviews; predict the next block; the first block stays uncorrected (it counts in the totals, identical in all arms).
Priors: grid {3, 30, 300, 3000, 30000} pseudo-reviews; BT: lam_b x lam_a (25 combos, as SM66); T: lam_t (5); T+BT: 125.
Chosen per variant by 5-fold CV across users (SM66's folds, seed 0); held-out sets use the screen's priors frozen
(the combo minimising the summed loss over all screen users).

θ is searched on a fixed grid: log2 θ = -4 .. 4 in steps of 1/12 octave (97 points, θ in [1/16, 16]); the θ = 1 column is
the model's own curve logit (logit of the dumped p_ahead), so a prior of +inf reproduces C0 exactly. T: exact grid
minimisation of the penalised prefix loss (prefix sums). T+BT: the T step is a local search on that grid from the current θ.

usage:
  ex01_fit.py check4  --dump D --label L --users F --out json
  ex01_fit.py fit     --dump D --label L --users F --model NAME --set SET --data DATA --out-dir O [--frozen screen.json] [--workers 24]
  ex01_fit.py report  --rows rows.jsonl [--counts run.json] --out-dir O
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex01_curve import curve_logit  # noqa: E402

GRID = [3.0, 30.0, 300.0, 3000.0, 30000.0]
BLOCK = 500
NFOLD = 5
EPS = 1e-6
LOG2_THETA = np.arange(-48, 49) / 12.0
THETAS = 2.0 ** LOG2_THETA
K1 = 48                                   # θ = 1
LOGT2 = (LOG2_THETA * np.log(2.0)) ** 2 / 2   # (log θ)^2 / 2
INF = float("inf")
COMBOS = {"BT": [(lb, la) for lb in GRID for la in GRID], "T": [(lt,) for lt in GRID],
          "TBT": [(lt, lb, la) for lt in GRID for lb in GRID for la in GRID], "iBT": [(lb, la) for lb in GRID for la in GRID]}


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def losses(u, y):
    return np.logaddexp(0.0, -np.abs(u)) + np.maximum(u, 0.0) - y * u


def fit(z, y, lam_b, lam_a, w0=None, iters=25):
    """SM66's Newton for logit' = a z + b with ridge lam_b*b^2/2 + lam_a*(a-1)^2/2 (copied); +inf priors = identity."""
    if lam_b == INF and lam_a == INF:
        return 1.0, 0.0
    a, b = (1.0, 0.0) if w0 is None else w0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(a * z + b)))
        r = p - y
        w = p * (1 - p)
        gb = r.sum() + lam_b * b
        hb = w.sum() + lam_b
        ga = (r * z).sum() + lam_a * (a - 1.0)
        haa = (w * z * z).sum() + lam_a
        hab = (w * z).sum()
        det = haa * hb - hab * hab
        sa = (ga * hb - gb * hab) / det
        sb = (haa * gb - hab * ga) / det
        sa = max(-1.5, min(1.5, sa))
        sb = max(-2.0, min(2.0, sb))
        a -= sa
        b -= sb
        if max(abs(sa), abs(sb)) < 1e-6:
            break
    return a, b


def pen_t(lam_t):
    return np.where(LOG2_THETA == 0, 0.0, lam_t * LOGT2) if lam_t == INF else lam_t * LOGT2


def load(dump, label, user):
    z = np.load(Path(dump) / f"{user}_{label.replace('/', '_')}_curve.npz")
    th = z["review_th"].astype(np.int64)
    if len(th) and not np.all(np.diff(th) > 0):
        raise ValueError(f"user {user}: review_th not strictly increasing")
    return {"th": th, "y": z["y"].astype(np.float64), "z": logit(z["p_ahead"]), "zi": logit(z["p_instant"]), "cols": z["cols"]}


def theta_logits(d):
    kind = "power" if d["cols"].shape[1] == 10 else "basis"
    U = np.empty((len(d["y"]), len(THETAS)))
    beyond = np.zeros(len(THETAS), dtype=np.int64)
    for k, th in enumerate(THETAS):
        U[:, k], beyond[k] = curve_logit(d["cols"], kind, th)
    U[:, K1] = d["z"]
    return U, beyond


def blocks(n):
    return [(s, min(s + BLOCK, n)) for s in range(BLOCK, n, BLOCK)]


# ------------------------------------------------------------------ online runs (return per-review corrected logits)
def run_bt(z, y, lb, la):
    out = z.copy()
    st = None
    for s, e in blocks(len(y)):
        st = fit(z[:s], y[:s], lb, la, w0=st, iters=8)
        out[s:e] = st[0] * z[s:e] + st[1]
    return out, {}


def run_t(U, y, lt, C=None):
    if C is None:
        C = np.cumsum(losses(U, y[:, None]), axis=0)
    pen = pen_t(lt)
    out = U[:, K1].copy()
    ks = []
    for s, e in blocks(len(y)):
        k = int(np.argmin(C[s - 1] + pen))
        out[s:e] = U[s:e, k]
        ks.append(k)
    return out, {"k_last": ks[-1] if ks else K1}


def run_tbt(U, y, lt, lb, la):
    pen = pen_t(lt)
    out = U[:, K1].copy()
    k, a, b = K1, 1.0, 0.0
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
    return out, {"k_last": k, "a_last": a, "b_last": b}


def total(u, y):
    return float(losses(u, y).sum())


# ------------------------------------------------------------------ phase 1: per-user tables
def phase1(args):
    dump, label, user = args
    t0 = time.perf_counter()
    d = load(dump, label, user)
    y, z, zi = d["y"], d["z"], d["zi"]
    U, beyond = theta_logits(d)
    C = np.cumsum(losses(U, y[:, None]), axis=0)
    tab = {"BT": [total(run_bt(z, y, *c)[0], y) for c in COMBOS["BT"]],
           "T": [total(run_t(U, y, *c, C=C)[0], y) for c in COMBOS["T"]],
           "TBT": [total(run_tbt(U, y, *c)[0], y) for c in COMBOS["TBT"]],
           "iBT": [total(run_bt(zi, y, *c)[0], y) for c in COMBOS["iBT"]]}
    return {"user_id": int(user), "n": int(len(y)), "L0": total(z, y), "L0i": total(zi, y), "tables": tab,
            "beyond_point_grid_by_k": beyond.tolist(), "seconds": round(time.perf_counter() - t0, 2)}


# ------------------------------------------------------------------ phase 2: per-user rows with the chosen priors
def auc(y, s):
    pos, neg = y > 0.5, y <= 0.5
    if pos.sum() == 0 or neg.sum() == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)   # average ranks for ties
    sums = np.bincount(inv, weights=ranks); ranks = (sums / cnt)[inv]
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def slice_masks(data, user, th):
    import pandas as pd
    df = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}", columns=["card_id", "day_offset", "rating", "elapsed_days"])
    if not (np.diff(df["day_offset"].to_numpy()) >= 0).all():
        raise ValueError(f"user {user}: revlog rows not in day order")
    ans = df.groupby("card_id").cumcount().to_numpy() + 1
    total = df.groupby("card_id")["card_id"].transform("size").to_numpy()   # the card's answers in the whole history
    prev = df.groupby("card_id")["rating"].shift(1).to_numpy()
    i = th - 1
    # A4: "cards with 128+ answers" = cards with at least 128 answers in the user's history (the repo's long-card rule);
    # the benchmark keeps answers up to a card's 128th, so "128+ earlier answers" is empty by construction.
    return {"same_day": df["elapsed_days"].to_numpy()[i] == 0, "after_lapse": prev[i] == 1,
            "first3": ans[i] <= 3, "long128": total[i] >= 128}


def phase2(args):
    dump, label, user, choice, data = args
    d = load(dump, label, user)
    y, z, zi = d["y"], d["z"], d["zi"]
    U, beyond = theta_logits(d)
    masks = slice_masks(data, user, d["th"])
    n_first = min(BLOCK, len(y))
    runs = {"C0": (z, {}), "BT": run_bt(z, y, *COMBOS["BT"][choice["BT"]]), "T": run_t(U, y, *COMBOS["T"][choice["T"]]),
            "TBT": run_tbt(U, y, *COMBOS["TBT"][choice["TBT"]])}
    iruns = {"C0": (zi, {}), "BT": run_bt(zi, y, *COMBOS["iBT"][choice["iBT"]])}
    rows = []
    for head, rr in (("curve", runs), ("instant", iruns)):
        base = losses(rr["C0"][0], y)
        for var, (u, info) in rr.items():
            ell = losses(u, y)
            row = {"user_id": int(user), "head": head, "variant": var, "n": int(len(y)), "n_first": n_first,
                   "loss": float(ell.sum()), "loss_c0": float(base.sum()), "loss_first": float(base[:n_first].sum()),
                   "auc": auc(y, u), "auc_c0": auc(y, rr["C0"][0]),
                   "slices": {k: [int(m.sum()), float(base[m].sum()), float(ell[m].sum())] for k, m in masks.items()}}
            if var != "C0":
                key = var if head == "curve" else "iBT"
                row["prior"] = dict(zip(("lam_t", "lam_b", "lam_a") if var == "TBT" else ("lam_t",) if var == "T" else ("lam_b", "lam_a"),
                                        COMBOS[key][choice[key]]))
            if "k_last" in info:
                row["theta_last"] = float(THETAS[info["k_last"]])
                row["beyond_point_grid"] = int(beyond[info["k_last"]])
            rows.append(row)
    return rows


def build_folds(users, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(users))
    fold = np.empty(len(users), dtype=int)
    fold[perm] = np.arange(len(users)) % NFOLD
    return {u: int(f) for u, f in zip(users, fold)}


def cmd_fit(a):
    users = json.loads(Path(a.users).read_text())["users"]
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    present = [u for u in users if (Path(a.dump) / f"{u}_{a.label.replace('/', '_')}_curve.npz").exists()]
    sizes = {u: os.path.getsize(Path(a.dump) / f"{u}_{a.label.replace('/', '_')}_curve.npz") for u in present}
    order = sorted(present, key=lambda u: -sizes[u])
    p1_path = out / f"phase1-{a.model}-{a.set}.jsonl"
    done = {}
    if p1_path.exists():
        for line in open(p1_path):
            r = json.loads(line); done[r["user_id"]] = r
    todo = [u for u in order if u not in done]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex, open(p1_path, "a") as fh:
        for i, r in enumerate(ex.map(phase1, [(a.dump, a.label, u) for u in todo]), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush(); done[r["user_id"]] = r
            if i % 25 == 0 or i == len(todo):
                print(f"[phase1] {i}/{len(todo)} users, {time.time() - t0:.0f}s", flush=True)
    us = [u for u in order if u in done]
    tables = {v: np.array([done[u]["tables"][v] for u in us]) for v in COMBOS}
    if a.frozen:
        fz = json.loads(Path(a.frozen).read_text())["frozen_choice"]
        choice = {u: dict(fz) for u in us}
        selection = {"mode": "frozen from screen", "frozen_choice": fz}
    else:
        fold = build_folds(sorted(us), seed=0)
        fvec = np.array([fold[u] for u in us])
        picks = {v: {f: int(np.argmin(tables[v][fvec != f].sum(axis=0))) for f in range(NFOLD)} for v in COMBOS}
        choice = {u: {v: picks[v][fold[u]] for v in COMBOS} for u in us}
        frozen = {v: int(np.argmin(tables[v].sum(axis=0))) for v in COMBOS}
        selection = {"mode": "5-fold CV across users, seed 0", "fold_picks": {v: {f: COMBOS[v][k] for f, k in p.items()} for v, p in picks.items()},
                     "frozen_choice": frozen, "frozen_priors": {v: COMBOS[v][k] for v, k in frozen.items()}}
    (out / f"selection-{a.model}-{a.set}.json").write_text(json.dumps(selection, indent=1) + "\n")
    rows_path = out / f"ex01-rows-{a.model}-{a.set}.jsonl"
    with ProcessPoolExecutor(a.workers) as ex, open(rows_path, "w") as fh:
        for rows in ex.map(phase2, [(a.dump, a.label, u, choice[u], a.data) for u in us]):
            for r in rows:
                r.update({"model": a.model, "set": a.set}); fh.write(json.dumps(r) + "\n")
    print(json.dumps({"users": len(us), "missing_dumps": len(users) - len(present), "rows": str(rows_path), "selection": selection.get("frozen_priors", selection.get("frozen_choice"))}))


def cmd_check4(a):
    users = json.loads(Path(a.users).read_text())["users"]
    res = {"check": "EX01 check 4: leak-freedom and +inf priors = C0", "users": [], "pass": True}
    for u in users:
        d = load(a.dump, a.label, u)           # asserts review_th strictly increasing
        y, z = d["y"], d["z"]
        U, _ = theta_logits(d)
        ok = {"review_th_increasing": True}
        # +inf priors reproduce C0 exactly
        ok["inf_BT"] = bool(np.array_equal(run_bt(z, y, INF, INF)[0], z))
        ok["inf_T"] = bool(np.array_equal(run_t(U, y, INF)[0], z))
        ok["inf_TBT"] = bool(np.array_equal(run_tbt(U, y, INF, INF, INF)[0], z))
        # leak-freedom: flipping the labels of one later block must not change any prediction up to and including it
        bl = blocks(len(y))
        if len(bl) >= 3:
            s, e = bl[len(bl) // 2]
            y2 = y.copy(); y2[s:e] = 1 - y2[s:e]
            for name, f in (("BT", lambda yy: run_bt(z, yy, 30.0, 30.0)[0]), ("T", lambda yy: run_t(U, yy, 30.0)[0]),
                            ("TBT", lambda yy: run_tbt(U, yy, 30.0, 30.0, 30.0)[0])):
                p1, p2 = f(y), f(y2)
                ok[f"leak_{name}_unchanged_through_block"] = bool(np.array_equal(p1[:e], p2[:e]))
        res["users"].append({"user_id": u, "n": int(len(y)), **ok})
        res["pass"] &= all(ok.values())
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"pass": res["pass"], "users": len(res["users"]),
                      "failed": [(r["user_id"], [k for k, v in r.items() if v is False]) for r in res["users"] if not all(v for k, v in r.items() if isinstance(v, bool))]}))
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check4")
    for k in ("dump", "label", "users", "out"):
        c.add_argument(f"--{k}", required=True)
    f = sub.add_parser("fit")
    for k in ("dump", "label", "users", "model", "set", "data", "out_dir"):
        f.add_argument(f"--{k.replace('_', '-')}", dest=k, required=True)
    f.add_argument("--frozen"); f.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()
    {"check4": cmd_check4, "fit": cmd_fit}[a.cmd](a)
