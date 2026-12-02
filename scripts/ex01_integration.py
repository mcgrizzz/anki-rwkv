"""EX01 amendment A5, check R3: replay of the integration rule I-T (artifacts/ex/ex01/design.md, "Amendment A5").

I-T per user: a 97-value accumulator C[k] of curve log loss over every curve-labelled review (all-scope dump,
EX01_DUMP_CURVE_SCOPE=all) from the user's first review, in review_th order; after every 500 of them
k* = argmin_k C[k] + 30 (ln θ_k)^2 / 2 (first minimum). Scored on EX01's benchmark reviews, against C0, with:
  IT         latest θ: the θ in force when the review's outcome arrives (EX01's timing)
  IT_assign  assignment-time θ: the θ in force just before the card's previous answer, when the card was shown (A5
             timing correction: that answer's own outcome cannot enter it), i.e. the θ that set the card's interval
and, for reference, EX01's own protocol on the benchmark reviews only:
  T          EX01's T (recomputed here; in scorer mode it must reproduce the recorded EX01 T rows)
  T_assign   EX01's T with assignment-time θ (θ from the benchmark reviews strictly before the previous answer)
Curves: "scorer" = EX01's curve (Big: basis mixture + interpolated residual, C0 = the scorer's p_ahead);
"fork" (Big only) = the release fork's predict_curve, the basis mixture without the residual (C0 = that curve at θ = 1).
Rows use ex01_fit.py's row format (head "curve"), so ex01_report.py and ex01_paired.py read them.

usage: ex01_integration.py replay --dump-all D --dump-bench B --label L --users F --data DATA --curve scorer|fork --out rows.jsonl
                                  --model M --set S
                                  [--device cpu|cuda] [--workers N]
       ex01_integration.py check-t --rows rows.jsonl --ex01-rows ex01-rows-<model>-heldout.jsonl
       ex01_integration.py selftest --dump-all D --label L --data DATA --user U [--curve scorer|fork]
       ex01_integration.py parity-export --dump D --label L --users-file F [--set-users S --largest 3] --out-dir O
       ex01_integration.py parity-compare --dump D --label L --rust-dir O --curve scorer|fork [--ex01-rows R] [--out J]
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex01_curve import basis_grids, curve_logit, split   # noqa: E402
from ex01_fit import (BLOCK, K1, THETAS, auc, logit, losses, pen_t, slice_masks)   # noqa: E402

LAM_T = 30.0   # frozen T prior (every fold of every model chose 30 on the screen)
VARIANTS = ("C0", "T", "T_assign", "IT", "IT_assign")


def fork_basis_logit(cols, theta):
    """Release fork predict_curve for the 128-basis head (no residual): raw = 1e-5 + (1-2e-5) Σ w 0.9^(t/(s θ)), t >= 1."""
    t, w, _, _ = split(cols, "basis")
    s_space, _ = basis_grids(w.shape[1], (cols.shape[1] - 1) // 2)
    tc = np.maximum(1.0, t)
    r = np.sum(w * 0.9 ** (tc[:, None] / (s_space * theta)), axis=-1)
    raw = 1e-5 + (1 - 2e-5) * r
    return np.log(raw / (1 - raw))


def grid_logits_gpu(cols, p_ahead, curve, dev):
    """The same grid on the GPU (ex01_fit_gpu.theta_logits_gpu, validated against the CPU to <= 4.7e-15 relative)."""
    import torch
    from ex01_fit_gpu import theta_logits_gpu
    kind = "power" if cols.shape[1] == 10 else "basis"
    if curve == "fork" and kind == "basis":
        c = torch.as_tensor(cols, device=dev).to(torch.float64)
        t, w = c[:, 0], c[:, 1:1 + (cols.shape[1] - 1) // 2]
        s_space = torch.as_tensor(basis_grids(w.shape[1], (cols.shape[1] - 1) // 2)[0], device=dev)
        tc = torch.clamp(t, min=1.0)
        U = torch.empty((len(t), len(THETAS)), dtype=torch.float64, device=dev)
        for k, th in enumerate(THETAS):
            raw = 1e-5 + (1 - 2e-5) * torch.sum(w * 0.9 ** (tc[:, None] / (s_space * float(th))), dim=-1)
            U[:, k] = torch.log(raw / (1 - raw))
        return U.cpu().numpy(), kind
    U, _ = theta_logits_gpu({"cols": cols, "z": logit(p_ahead)}, dev)
    return U.cpu().numpy(), kind


def grid_logits(cols, p_ahead, curve, device="cpu"):
    if device != "cpu":
        return grid_logits_gpu(cols, p_ahead, curve, device)
    kind = "power" if cols.shape[1] == 10 else "basis"
    U = np.empty((len(cols), len(THETAS)))
    for k, th in enumerate(THETAS):
        U[:, k] = fork_basis_logit(cols, th) if (curve == "fork" and kind == "basis") else curve_logit(cols, kind, th)[0]
    if curve == "scorer" or kind == "power":
        U[:, K1] = logit(p_ahead)   # as ex01_fit.theta_logits: C0 is the scorer's own p_ahead
    return U, kind


def block_choices(L, pen):
    """kb[b] = θ index in force after b complete blocks of 500 rows of L (kb[0] = θ = 1)."""
    C = np.cumsum(L, axis=0)
    nb = len(L) // BLOCK
    kb = np.full(nb + 1, K1, dtype=np.int64)
    for b in range(1, nb + 1):
        kb[b] = int(np.argmin(C[b * BLOCK - 1] + pen))
    return kb


def prev_answer_th(data, user, th):
    """1-based revlog row of the previous answer of the same card for each review_th in th (0 if none)."""
    import pandas as pd
    cid = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}", columns=["card_id"])["card_id"]
    rows = np.arange(1, len(cid) + 1)
    prev = pd.Series(rows).groupby(cid.to_numpy()).shift(1).fillna(0).astype(np.int64).to_numpy()
    return prev[th - 1]


def replay_user(args):
    dump_all, dump_bench, label, user, data, curve, device, model, dset = args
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
    pen = pen_t(LAM_T)
    L_all = losses(U_all, y_all[:, None])
    kb_all = block_choices(L_all, pen)
    th = th_all[m]; y = y_all[m]; U = U_all[m]; L = L_all[m]
    kb_bench = block_choices(L, pen)
    pos_all = np.flatnonzero(m)                        # each benchmark review's position among all fit reviews
    prev = prev_answer_th(data, user, th)
    n_prev_all = np.searchsorted(th_all, prev, side="left")    # fit reviews strictly before the previous answer (A5 timing correction)
    n_prev_bench = np.searchsorted(th, prev, side="left")
    pos_bench = np.arange(len(th))
    ks = {"C0": np.full(len(th), K1),
          "T": kb_bench[pos_bench // BLOCK], "T_assign": kb_bench[n_prev_bench // BLOCK],
          "IT": kb_all[pos_all // BLOCK], "IT_assign": kb_all[n_prev_all // BLOCK]}
    masks = slice_masks(data, user, th)
    rows_ = np.arange(len(th))
    base = L[rows_, ks["C0"]]
    n_first = min(BLOCK, len(y))
    out = []
    for var in VARIANTS:
        k = ks[var]
        ell = L[rows_, k]
        u = U[rows_, k]
        out.append({"user_id": int(user), "model": model, "set": dset, "head": "curve", "variant": var, "curve": curve, "n": int(len(y)), "n_first": n_first,
                    "n_fit_all": int(len(th_all)), "loss": float(ell.sum()), "loss_c0": float(base.sum()),
                    "loss_first": float(base[:n_first].sum()), "auc": auc(y, u), "auc_c0": auc(y, U[:, K1]),
                    "slices": {s: [int(mk.sum()), float(base[mk].sum()), float(ell[mk].sum())] for s, mk in masks.items()},
                    "theta_last": float(THETAS[k[-1]]) if len(k) else 1.0,
                    "theta_changed_share": float((k != ks["IT"]).mean()) if var == "IT_assign" else None,
                    "prior": {"lam_t": LAM_T} if var != "C0" else None})
    return out


def cmd_replay(a):
    users = json.loads(Path(a.users).read_text())["users"]
    name = lambda u: Path(a.dump_all) / f"{u}_{a.label.replace('/', '_')}_curve_all.npz"
    present = sorted([u for u in users if name(u).exists()], key=lambda u: -name(u).stat().st_size)
    t0 = time.time()
    jobs = [(a.dump_all, a.dump_bench, a.label, u, a.data, a.curve, a.device, a.model, a.set) for u in present]
    if a.device != "cpu":   # one GPU process; the slices' parquet reads are the only other cost
        import builtins
        it = builtins.map(replay_user, jobs)
        ex = None
    else:
        ex = ProcessPoolExecutor(a.workers)
        it = ex.map(replay_user, jobs)
    with open(a.out, "w") as fh:
        for i, rows in enumerate(it, 1):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            if i % 50 == 0 or i == len(present):
                print(f"[replay] {i}/{len(present)} users, {time.time() - t0:.0f}s", flush=True)
    if ex is not None:
        ex.shutdown()
    print(json.dumps({"users": len(present), "of": len(users), "curve": a.curve, "device": a.device, "out": a.out}))


class Accumulator:
    """I-T as the fork runs it, one answer at a time (the reference for the Rust port): add the answer's loss row, count
    it, refit at every 500th; `k` is the θ index in force after the answer."""

    def __init__(self, lam_t=LAM_T):
        self.C = np.zeros(len(THETAS)); self.n = 0; self.k = K1; self.pen = pen_t(lam_t)

    def answer(self, loss_row):
        self.C += loss_row; self.n += 1
        if self.n % BLOCK == 0:
            self.k = int(np.argmin(self.C + self.pen))
        return self.k


def cmd_selftest(a):
    """The vectorized replay's θ choices (IT, IT_assign) equal a one-answer-at-a-time Accumulator walk over the revlog."""
    import pandas as pd
    name = f"{a.user}_{a.label.replace('/', '_')}"
    z = np.load(Path(a.dump_all) / f"{name}_curve_all.npz")
    th_all = z["review_th"].astype(np.int64); y_all = z["y"].astype(np.float64)
    U, _ = grid_logits(z["cols"], z["p_ahead"], a.curve)
    L = losses(U, y_all[:, None])
    cid = pd.read_parquet(Path(a.data) / "revlogs" / f"user_id={a.user}", columns=["card_id"])["card_id"].to_numpy()
    acc, j = Accumulator(), 0
    k_in_force_before = {}       # revlog row -> θ index in force when that row's outcome arrives
    k_after = np.empty(len(cid) + 1, dtype=np.int64); k_after[0] = K1   # θ index right after revlog row r (1-based)
    for r in range(1, len(cid) + 1):
        k_in_force_before[r] = acc.k
        if j < len(th_all) and th_all[j] == r:
            acc.answer(L[j]); j += 1
        k_after[r] = acc.k
    last = {}
    prev = np.zeros(len(cid) + 1, dtype=np.int64)
    for r in range(1, len(cid) + 1):
        prev[r] = last.get(cid[r - 1], 0); last[cid[r - 1]] = r
    m = z["bench"].astype(bool); th = th_all[m]
    seq_it = np.array([k_in_force_before[int(t)] for t in th]); seq_assign = np.array([k_in_force_before.get(int(r), K1) for r in prev[th]])
    kb = block_choices(L, pen_t(LAM_T))
    vec_it = kb[np.flatnonzero(m) // BLOCK]; vec_assign = kb[np.searchsorted(th_all, prev[th], side="left") // BLOCK]
    ok = bool(np.array_equal(seq_it, vec_it) and np.array_equal(seq_assign, vec_assign))
    print(json.dumps({"selftest": "sequential Accumulator vs vectorized replay", "user": a.user, "fit_reviews": int(len(th_all)),
                      "benchmark": int(m.sum()), "it_equal": bool(np.array_equal(seq_it, vec_it)),
                      "assign_equal": bool(np.array_equal(seq_assign, vec_assign)),
                      "assign_differs_from_latest": float((seq_assign != seq_it).mean()), "pass": ok}))
    sys.exit(0 if ok else 1)


def cmd_parity_export(a):
    """R2: EX01's own benchmark inputs for the fork's Rust accumulator (EX01TSP1: u32 n, u32 ncols, n*ncols f32 cols, n f32 y),
    for the users of --users-file plus the --largest users of --set-users. Local only (review-level data)."""
    import struct
    users = list(json.loads(Path(a.users_file).read_text())["users"])
    name = lambda u: Path(a.dump) / f"{u}_{a.label.replace('/', '_')}_curve.npz"
    if a.set_users:
        pool = [u for u in json.loads(Path(a.set_users).read_text())["users"] if name(u).exists()]
        users += [u for u in sorted(pool, key=lambda u: -name(u).stat().st_size)[:a.largest] if u not in users]
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    done = []
    for u in users:
        if not name(u).exists():
            continue
        z = np.load(name(u))
        cols = np.ascontiguousarray(z["cols"], dtype="<f4"); y = np.ascontiguousarray(z["y"], dtype="<f4")
        with open(out / f"{u}.bin", "wb") as fh:
            fh.write(b"EX01TSP1" + struct.pack("<II", *cols.shape)); fh.write(cols.tobytes()); fh.write(y.tobytes())
        done.append(int(u))
    (out / "users.json").write_text(json.dumps({"users": done}))
    print(json.dumps({"exported": len(done), "users": done}))


def cmd_parity_compare(a):
    """R2: the Rust accumulator's per-user curve LogLoss (EX01 protocol on the benchmark reviews) against the Python
    reference on the same inputs (and, for the 3-term models, the recorded EX01 T rows). Tolerance: 1e-5 per user."""
    users = json.loads((Path(a.rust_dir) / "users.json").read_text())["users"]
    rec = {}
    if a.ex01_rows:
        rec = {r["user_id"]: r for r in map(json.loads, open(a.ex01_rows)) if r["head"] == "curve" and r["variant"] == "T"}
    pen = pen_t(LAM_T)
    out, worst, worst_rec, disagree = [], 0.0, 0.0, 0
    for u in users:
        rust = json.loads((Path(a.rust_dir) / f"{u}.json").read_text())
        z = np.load(Path(a.dump) / f"{u}_{a.label.replace('/', '_')}_curve.npz")
        y = z["y"].astype(np.float64)
        U, _ = grid_logits(z["cols"], z["p_ahead"], a.curve)
        L = losses(U, y[:, None]); C = np.cumsum(L, axis=0)
        kb = block_choices(L, pen)
        k = kb[np.arange(len(y)) // BLOCK]
        py_loss = float(L[np.arange(len(y)), k].sum())
        d = abs(rust["loss"] - py_loss) / len(y)
        worst = max(worst, d)
        diffs = []
        for b, (kr, kp) in enumerate(zip(rust["k_blocks"], kb.tolist())):
            if kr != kp:
                v = C[b * BLOCK - 1] + pen
                diffs.append({"block": b, "rust": kr, "python": kp, "rel_margin": float((v[kr] - v[kp]) / abs(v[kp]))})
        disagree += len(diffs)
        row = {"user_id": u, "n": int(len(y)), "rust_mean_loss": rust["loss"] / len(y), "python_mean_loss": py_loss / len(y),
               "abs_diff_mean_loss": d, "theta_disagreements": diffs}
        if u in rec:
            row["recorded_ex01_T_mean_loss"] = rec[u]["loss"] / rec[u]["n"]
            row["abs_diff_vs_recorded"] = abs(rust["loss"] - rec[u]["loss"]) / rec[u]["n"]
            worst_rec = max(worst_rec, row["abs_diff_vs_recorded"])
        out.append(row)
    ok = worst <= 1e-5 and worst_rec <= 1e-5
    res = {"check": "EX01 A5 R2: fork Rust accumulator vs EX01 T on EX01's inputs", "curve": a.curve, "users": len(out),
           "max_abs_diff_mean_loss_vs_python": worst, "max_abs_diff_mean_loss_vs_recorded_ex01": worst_rec if rec else None,
           "theta_block_disagreements": disagree, "tolerance": 1e-5, "pass": ok, "per_user": out}
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_user"}))
    sys.exit(0 if ok else 1)


def cmd_check_t(a):
    """In scorer mode, the recomputed EX01 T and C0 rows must equal the recorded EX01 rows (same inputs, same code)."""
    mine = {(r["user_id"], r["variant"]): r for r in map(json.loads, open(a.rows)) if r["head"] == "curve"}
    rec = {(r["user_id"], r["variant"]): r for r in map(json.loads, open(a.ex01_rows)) if r["head"] == "curve"}
    worst, n, miss = 0.0, 0, 0
    for var in ("C0", "T"):
        for (u, v), r in rec.items():
            if v != var:
                continue
            if (u, v) not in mine:
                miss += 1; continue
            d = abs(mine[(u, v)]["loss"] - r["loss"]) / max(1.0, abs(r["loss"]))
            worst = max(worst, d); n += 1
    ok = miss == 0 and worst <= 1e-9
    print(json.dumps({"check": "R3 internal: recomputed EX01 C0/T vs recorded rows", "rows": n, "missing": miss,
                      "max_rel_diff": worst, "pass": ok}))
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("replay")
    for k in ("dump-all", "dump-bench", "label", "users", "data", "out", "model", "set"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--curve", choices=("scorer", "fork"), required=True)
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--device", default="cpu", help="cpu (worker pool) or cuda (one process)")
    p = sub.add_parser("check-t"); p.add_argument("--rows", required=True); p.add_argument("--ex01-rows", required=True)
    p = sub.add_parser("selftest")
    for k in ("dump-all", "label", "data"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--user", type=int, required=True); p.add_argument("--curve", choices=("scorer", "fork"), default="scorer")
    p = sub.add_parser("parity-export")
    for k in ("dump", "label", "users-file", "out-dir"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--set-users"); p.add_argument("--largest", type=int, default=3)
    p = sub.add_parser("parity-compare")
    for k in ("dump", "label", "rust-dir"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--curve", choices=("scorer", "fork"), required=True); p.add_argument("--ex01-rows"); p.add_argument("--out")
    a = ap.parse_args()
    {"replay": cmd_replay, "check-t": cmd_check_t, "selftest": cmd_selftest, "parity-export": cmd_parity_export,
     "parity-compare": cmd_parity_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
