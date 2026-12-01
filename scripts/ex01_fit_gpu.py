"""EX01 phase 1 on a GPU: the registered online fits of scripts/ex01_fit.py, batched over prior combinations (torch float64).

Same algorithm, constants and rules as the CPU reference (imported from ex01_fit / ex01_curve, not copied):
  BT/iBT  SM66's Newton for logit' = a z + b (ridge lam_b b^2/2 + lam_a (a-1)^2/2), warm start from the previous block,
          8 iterations per refit, step clamps a: ±1.5, b: ±2.0, stop after the update whose max |step| < 1e-6.
          Batched: one row per prior combination with an "active" mask, so each row follows exactly its CPU iterations.
  T       the 97-point θ grid; exact grid minimisation of the penalised prefix loss (prefix sums); np.argmin's
          first-minimum rule.
  T+BT    3 alternating rounds per refit: local hill-climb on the θ grid from the current θ (candidates k-1, k+1;
          on equal values k-1, as min(cand, key=f)), then the BT Newton step on the chosen column.
The θ-grid curve logits are computed on the GPU in float64 from the dumped float32 inputs, one θ at a time (no review x θ
x basis tensor), with ex01_curve's grids; the θ = 1 column is the model's logit of p_ahead, as on the CPU.
Ambiguous decisions are not resolved on the GPU: a θ argmin or hill-climb comparison closer than REL_TIE (relative), or a
non-finite value, flags the user, and the user's phase 1 is recomputed with the CPU reference (impl "cpu-fallback").
Output: the CPU phase-1 row schema plus "impl", "flags" and, for validation, the final per-combination states.

usage:
  ex01_fit_gpu.py phase1   --dump D --label L --users F --out phase1.jsonl [--device cuda]
  ex01_fit_gpu.py validate --dump D --label L --users F --out report.json [--cpu-ref phase1.jsonl] [--device cuda]
  ex01_fit_gpu.py fixtures --out report.json [--device cuda]
  ex01_fit_gpu.py bench    --dump D --label L --user U [--device cuda]
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ex01_fit as ref  # noqa: E402
from ex01_curve import basis_grids  # noqa: E402

REL_TIE = 1e-9
F64 = torch.float64


# ------------------------------------------------------------------ elementwise functions (same formulas as ref)
def t_losses(u, y):
    return torch.logaddexp(torch.zeros((), dtype=F64, device=u.device), -u.abs()) + torch.clamp(u, min=0.0) - y * u


def t_logit(p, dev):
    p = torch.as_tensor(np.asarray(p, dtype=np.float64), device=dev)
    p = torch.clamp(p, ref.EPS, 1 - ref.EPS)
    return torch.log(p) - torch.log1p(-p)


def theta_logits_gpu(d, dev):
    cols = torch.as_tensor(d["cols"], device=dev).to(F64)
    t = cols[:, 0]
    n = len(t)
    U = torch.empty((n, len(ref.THETAS)), dtype=F64, device=dev)
    beyond = np.zeros(len(ref.THETAS), dtype=np.int64)
    tc = torch.clamp(t, min=1.0)
    if cols.shape[1] == 10:   # 3-term power law (Small, Tiny)
        w, s_raw, d_raw = cols[:, 1:4], cols[:, 4:7], cols[:, 7:10]
        s0 = torch.exp(torch.clamp(s_raw, -25, 25)); dd = torch.exp(torch.clamp(d_raw, -25, 25))
        for k, th in enumerate(ref.THETAS):
            s = s0 * float(th)
            r = torch.sum(w * torch.exp(-dd * torch.log1p(tc[:, None] / (1e-7 + s))), dim=-1)
            raw = 1e-5 + (1 - 2e-5) * r
            U[:, k] = torch.log(raw / (1 - raw)) + 1e-5
    else:                     # 128 basis curves + 128-point interpolated residual (Big)
        nb = (cols.shape[1] - 1) // 2
        w, logits = cols[:, 1:1 + nb], cols[:, 1 + nb:1 + 2 * nb]
        s_space, point_space = (torch.as_tensor(g, device=dev) for g in basis_grids(nb, logits.shape[1]))
        rows = torch.arange(n, device=dev)
        for k, th in enumerate(ref.THETAS):
            ss = s_space * float(th)
            r = torch.sum(w * 0.9 ** (tc[:, None] / ss), dim=-1)
            raw = 1e-5 + (1 - 2e-5) * r
            ps = point_space * float(th)
            right = torch.searchsorted(ps, tc.contiguous(), right=False)
            beyond[k] = int((right >= len(ps)).sum())
            right = torch.clamp(right, max=len(ps) - 1); left = torch.clamp(right - 1, min=0)
            xl, xr = ps[left], ps[right]
            yl, yr = logits[rows, left], logits[rows, right]
            gap = xr > xl
            frac = torch.where(gap, (torch.minimum(tc, xr) - xl) / torch.where(gap, xr - xl, torch.ones_like(xr)), torch.zeros_like(xr))
            res = 1e-5 + (1 - 2e-5) * (yl + (yr - yl) * frac)
            U[:, k] = torch.log(raw / (1 - raw)) + res
    U[:, ref.K1] = torch.as_tensor(d["z"], dtype=F64, device=dev)   # the CPU's own logit(p_ahead) values, bit for bit
    return U, beyond


# ------------------------------------------------------------------ batched fits
def fit_batch(z, y, lb, la, a, b, iters=8):
    """ref.fit for C prior combinations at once. z: [m] or [C, m]; lb, la, a, b: [C]. Returns new (a, b)."""
    zz = z if z.dim() == 2 else z.unsqueeze(0)
    active = torch.ones_like(a, dtype=torch.bool)
    for _ in range(iters):
        if not bool(active.any()):
            break
        p = 1.0 / (1.0 + torch.exp(-(a[:, None] * zz + b[:, None])))
        r = p - y
        w = p * (1 - p)
        gb = r.sum(1) + lb * b
        hb = w.sum(1) + lb
        ga = (r * zz).sum(1) + la * (a - 1.0)
        haa = (w * zz * zz).sum(1) + la
        hab = (w * zz).sum(1)
        det = haa * hb - hab * hab
        sa = (ga * hb - gb * hab) / det
        sb = (haa * gb - hab * ga) / det
        sa = torch.clamp(sa, -1.5, 1.5)
        sb = torch.clamp(sb, -2.0, 2.0)
        a = torch.where(active, a - sa, a)
        b = torch.where(active, b - sb, b)
        active = active & ~(torch.maximum(sa.abs(), sb.abs()) < 1e-6)
    return a, b


def online_bt(zv, y, combos, dev):
    C = len(combos)
    lb = torch.tensor([c[0] for c in combos], dtype=F64, device=dev); la = torch.tensor([c[1] for c in combos], dtype=F64, device=dev)
    a = torch.ones(C, dtype=F64, device=dev); b = torch.zeros(C, dtype=F64, device=dev)
    n = len(y); first = min(ref.BLOCK, n)
    total = torch.full((C,), float(t_losses(zv[:first], y[:first]).sum()), dtype=F64, device=dev)
    for s, e in ref.blocks(n):
        a, b = fit_batch(zv[:s], y[:s], lb, la, a, b, iters=8)
        total = total + t_losses(a[:, None] * zv[None, s:e] + b[:, None], y[s:e]).sum(1)
    return total, {"a": a.tolist(), "b": b.tolist()}


def first_argmin(v):
    """np.argmin per row (first minimum), and whether the runner-up is within REL_TIE of the minimum."""
    m = v.min(1, keepdim=True).values
    idx = torch.argmax((v == m).to(torch.int8), dim=1)
    v2 = v.clone(); v2[torch.arange(len(v)), idx] = float("inf")
    second = v2.min(1).values
    near = (second - m[:, 0]).abs() <= REL_TIE * m[:, 0].abs().clamp(min=1.0)
    return idx, near


def online_t(U, y, combos, dev, events=None):
    C = len(combos)
    Cs = torch.cumsum(t_losses(U, y[:, None]), dim=0)
    pens = torch.stack([torch.as_tensor(ref.pen_t(c[0]), device=dev) for c in combos])   # [C, 97]
    n = len(y); first = min(ref.BLOCK, n)
    total = torch.full((C,), float(t_losses(U[:first, ref.K1], y[:first]).sum()), dtype=F64, device=dev)
    k = torch.full((C,), ref.K1, dtype=torch.long, device=dev); flags = 0
    for bi, (s, e) in enumerate(ref.blocks(n)):
        vals = Cs[s - 1][None, :] + pens
        k, near = first_argmin(vals)
        flags += int(near.sum())
        if events is not None and bool(near.any()):
            for c in torch.nonzero(near).flatten().tolist():
                v = vals[c].clone(); kb = int(k[c]); best = float(v[kb]); v[kb] = float("inf"); kr = int(torch.argmin(v)); runner = float(v[kr])
                events.append({"variant": "T", "combo": list(combos[c]), "block": bi, "prefix": s, "decision": "theta argmin",
                               "best_k": kb, "best": best, "runner_k": kr, "runner": runner, "gap": runner - best,
                               "threshold": REL_TIE * max(abs(best), 1.0)})
        total = total + t_losses(U[s:e][:, k].T, y[s:e]).sum(1)
    return total, {"k": k.tolist()}, flags


def online_tbt(U, y, combos, dev, events=None):
    C = len(combos)
    lt = [c[0] for c in combos]
    lb = torch.tensor([c[1] for c in combos], dtype=F64, device=dev); la = torch.tensor([c[2] for c in combos], dtype=F64, device=dev)
    pens = torch.stack([torch.as_tensor(ref.pen_t(x), device=dev) for x in lt])   # [C, 97]
    n, KN = len(y), U.shape[1]
    first = min(ref.BLOCK, n)
    total = torch.full((C,), float(t_losses(U[:first, ref.K1], y[:first]).sum()), dtype=F64, device=dev)
    k = torch.full((C,), ref.K1, dtype=torch.long, device=dev)
    a = torch.ones(C, dtype=F64, device=dev); b = torch.zeros(C, dtype=F64, device=dev)
    rows = torch.arange(C, device=dev)
    flags = 0
    for bi, (s, e) in enumerate(ref.blocks(n)):
        Us, yf = U[:s], y[:s]
        for rnd in range(3):
            def f(j):   # [C] penalised prefix loss at column j (per combination); +inf outside the grid
                valid = (j >= 0) & (j < KN)
                jj = j.clamp(0, KN - 1)
                val = t_losses(a[:, None] * Us[:, jj].T + b[:, None], yf).sum(1) + pens[rows, jj]
                return torch.where(valid, val, torch.full_like(val, float("inf")))
            fk = f(k)
            active = torch.ones(C, dtype=torch.bool, device=dev)
            while bool(active.any()):
                fl, fr = f(k - 1), f(k + 1)
                take_left = fl <= fr
                best = torch.where(take_left, k - 1, k + 1)
                fb = torch.where(take_left, fl, fr)
                scale = fk.abs().clamp(min=1.0)
                both_finite = torch.isfinite(fl) & torch.isfinite(fr)
                near = active & (((fb - fk).abs() <= REL_TIE * scale) | (both_finite & ((fl - fr).abs() <= REL_TIE * scale) & (fb < fk)))
                flags += int(near.sum())
                if events is not None and bool(near.any()):
                    for c in torch.nonzero(near).flatten().tolist():
                        thr = REL_TIE * float(scale[c])
                        events.append({"variant": "TBT", "combo": list(combos[c]), "block": bi, "prefix": s, "round": rnd,
                                       "decision": "move vs stay" if abs(float(fb[c] - fk[c])) <= thr else "left vs right neighbour",
                                       "k": int(k[c]), "a": float(a[c]), "b": float(b[c]), "f_k": float(fk[c]), "f_left": float(fl[c]),
                                       "f_right": float(fr[c]), "gpu_move": bool(fb[c] < fk[c]), "gpu_to": int(best[c]) if bool(fb[c] < fk[c]) else int(k[c]),
                                       "threshold": thr})
                move = active & (fb < fk)
                k = torch.where(move, best, k)
                fk = torch.where(move, fb, fk)
                active = move
            z = Us[:, k].T                     # [C, s]
            a, b = fit_batch(z, yf, lb, la, a, b, iters=8)
        total = total + t_losses(a[:, None] * U[s:e][:, k].T + b[:, None], y[s:e]).sum(1)
    return total, {"k": k.tolist(), "a": a.tolist(), "b": b.tolist()}, flags


def phase1_user(dump, label, user, dev, with_states=False):
    t0 = time.perf_counter()
    d = ref.load(dump, label, user)
    y = torch.as_tensor(d["y"], dtype=F64, device=dev)
    z = torch.as_tensor(d["z"], dtype=F64, device=dev)   # logit(p_ahead) computed by ref.load (numpy), as on the CPU
    zi = torch.as_tensor(d["zi"], dtype=F64, device=dev)
    U, beyond = theta_logits_gpu(d, dev)
    bt, sbt = online_bt(z, y, ref.COMBOS["BT"], dev)
    tt, st, f1 = online_t(U, y, ref.COMBOS["T"], dev)
    tb, stb, f2 = online_tbt(U, y, ref.COMBOS["TBT"], dev)
    ib, sib = online_bt(zi, y, ref.COMBOS["iBT"], dev)
    tabs = {"BT": bt.tolist(), "T": tt.tolist(), "TBT": tb.tolist(), "iBT": ib.tolist()}
    finite = all(math.isfinite(x) for v in tabs.values() for x in v)
    row = {"user_id": int(user), "n": int(len(d["y"])), "L0": float(t_losses(z, y).sum()), "L0i": float(t_losses(zi, y).sum()),
           "tables": tabs, "beyond_point_grid_by_k": beyond.tolist(), "seconds": round(time.perf_counter() - t0, 2),
           "impl": "gpu", "flags": {"near_ties": f1 + f2, "non_finite": not finite}}
    if with_states:
        row["states"] = {"BT": sbt, "T": st, "TBT": stb, "iBT": sib}
    return row


def needs_cpu(row):
    """Amendment A3: only invalid output (non-finite) sends a user to the CPU; near-tie flags are diagnostic."""
    return bool(row["flags"]["non_finite"])


def resolve(row, dump, label, user):
    """Invalid (non-finite) output on the GPU: recompute with the CPU reference. Near ties are kept as flags."""
    if needs_cpu(row):
        cpu = ref.phase1((dump, label, user))
        cpu["impl"] = "cpu-fallback"; cpu["flags"] = row["flags"]; cpu["gpu_seconds"] = row["seconds"]
        return cpu
    return row


# ------------------------------------------------------------------ CPU reference with final states (validation only)
def cpu_states(dump, label, user):
    d = ref.load(dump, label, user)
    y, z, zi = d["y"], d["z"], d["zi"]
    U, _ = ref.theta_logits(d)
    C = np.cumsum(ref.losses(U, y[:, None]), axis=0)

    def bt_last(zv, lb, la):
        st = None
        for s, e in ref.blocks(len(y)):
            st = ref.fit(zv[:s], y[:s], lb, la, w0=st, iters=8)
        return st if st is not None else (1.0, 0.0)
    out = {"BT": {"a": [], "b": []}, "iBT": {"a": [], "b": []}, "T": {"k": []}, "TBT": {"k": [], "a": [], "b": []}}
    for c in ref.COMBOS["BT"]:
        a, b = bt_last(z, *c); out["BT"]["a"].append(a); out["BT"]["b"].append(b)
    for c in ref.COMBOS["iBT"]:
        a, b = bt_last(zi, *c); out["iBT"]["a"].append(a); out["iBT"]["b"].append(b)
    for c in ref.COMBOS["T"]:
        out["T"]["k"].append(ref.run_t(U, y, *c, C=C)[1]["k_last"])
    for c in ref.COMBOS["TBT"]:
        info = ref.run_tbt(U, y, *c)[1]
        out["TBT"]["k"].append(info["k_last"]); out["TBT"]["a"].append(info.get("a_last", 1.0)); out["TBT"]["b"].append(info.get("b_last", 0.0))
    return out, U


def compare_tables(g, c, rtol=REL_TIE, atol=1e-9):
    worst, bad = 0.0, []
    for v in ref.COMBOS:
        for i, (x, y) in enumerate(zip(g["tables"][v], c["tables"][v])):
            err = abs(x - y)
            rel = err / max(abs(y), 1e-300)
            worst = max(worst, rel if abs(y) > 1 else err)
            if err > atol + rtol * abs(y):
                bad.append({"variant": v, "combo": ref.COMBOS[v][i], "gpu": x, "cpu": y})
    for key in ("L0", "L0i"):
        if abs(g[key] - c[key]) > atol + rtol * abs(c[key]):
            bad.append({"field": key, "gpu": g[key], "cpu": c[key]})
    return worst, bad


def cmd_validate(a):
    dev = torch.device(a.device)
    users = json.loads(Path(a.users).read_text())["users"]
    cpu_ref = {}
    if a.cpu_ref:
        for line in open(a.cpu_ref):
            r = json.loads(line); cpu_ref[r["user_id"]] = r
    report = {"label": a.label, "rtol": REL_TIE, "atol": 1e-9, "users": [], "pass": True}
    tabs_g, tabs_c = {}, {}
    for u in users:
        g = phase1_user(a.dump, a.label, u, dev, with_states=True)
        c = cpu_ref.get(u) or ref.phase1((a.dump, a.label, u))
        cs, _ = cpu_states(a.dump, a.label, u)
        worst, bad = compare_tables(g, c)
        k_eq = g["states"]["T"]["k"] == cs["T"]["k"] and g["states"]["TBT"]["k"] == cs["TBT"]["k"]
        ab = max([abs(x - y) for v in ("BT", "iBT", "TBT") for f in ("a", "b") for x, y in zip(g["states"][v][f], cs[v][f])] or [0.0])
        ok = not bad and k_eq and not g["flags"]["near_ties"] and not g["flags"]["non_finite"]
        report["users"].append({"user_id": u, "n": g["n"], "gpu_seconds": g["seconds"], "cpu_seconds": c.get("seconds"),
                                "worst_rel_table_diff": worst, "mismatches": bad[:10], "theta_choices_equal": k_eq,
                                "max_abs_final_ab_diff": ab, "flags": g["flags"], "pass": ok})
        report["pass"] &= ok
        tabs_g[u], tabs_c[u] = g["tables"], c["tables"]
        print(json.dumps(report["users"][-1])[:400], flush=True)
    # prior choices: the CV picks per fold and the frozen choice, from the GPU tables and from the CPU tables
    us = sorted(tabs_g)
    if len(us) >= ref.NFOLD:
        fold = ref.build_folds(us, seed=0); fvec = np.array([fold[u] for u in us])
        same = {}
        for v in ref.COMBOS:
            G = np.array([tabs_g[u][v] for u in us]); Cc = np.array([tabs_c[u][v] for u in us])
            pg = [int(np.argmin(G[fvec != f].sum(0))) for f in range(ref.NFOLD)] + [int(np.argmin(G.sum(0)))]
            pc = [int(np.argmin(Cc[fvec != f].sum(0))) for f in range(ref.NFOLD)] + [int(np.argmin(Cc.sum(0)))]
            same[v] = {"gpu": pg, "cpu": pc, "equal": pg == pc}
        report["prior_choices"] = same
        report["pass"] &= all(x["equal"] for x in same.values())
        print(json.dumps({"prior_choices_equal": {v: x["equal"] for v, x in same.items()}}), flush=True)
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    print("VALIDATE PASS" if report["pass"] else "VALIDATE FAIL", flush=True)
    raise SystemExit(0 if report["pass"] else 1)


def cmd_fixtures(a):
    """Synthetic cases for convergence, clamps and ties: GPU decisions and states vs the CPU reference functions."""
    dev = torch.device(a.device)
    rng = np.random.default_rng(0)
    res = {"cases": [], "pass": True}

    def case(name, ok, **info):
        res["cases"].append({"case": name, "pass": bool(ok), **info}); res["pass"] &= bool(ok)
        print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(info)[:300], flush=True)
    # 1 convergence: well-conditioned logistic data, many prior strengths
    z = rng.normal(0, 2, 4000); y = (rng.random(4000) < 1 / (1 + np.exp(-(0.7 * z + 0.3)))).astype(float)
    for lb, la in [(3.0, 3.0), (300.0, 30.0), (30000.0, 30000.0)]:
        ca, cb = ref.fit(z, y, lb, la, iters=25)
        ga, gb = fit_batch(torch.as_tensor(z, device=dev), torch.as_tensor(y, device=dev), torch.tensor([lb], dtype=F64, device=dev),
                           torch.tensor([la], dtype=F64, device=dev), torch.ones(1, dtype=F64, device=dev), torch.zeros(1, dtype=F64, device=dev), iters=25)
        case(f"convergence lb={lb} la={la}", abs(float(ga[0]) - ca) < 1e-9 and abs(float(gb[0]) - cb) < 1e-9, cpu=[ca, cb], gpu=[float(ga[0]), float(gb[0])])
    # 2 clamps: all-positive labels with very negative logits drive steps to the clamps; iteration-by-iteration equality
    z = np.full(500, -8.0) + rng.normal(0, 0.01, 500); y = np.ones(500)
    for it in (1, 2, 3, 8):
        ca, cb = ref.fit(z, y, 3.0, 3.0, iters=it)
        ga, gb = fit_batch(torch.as_tensor(z, device=dev), torch.as_tensor(y, device=dev), torch.tensor([3.0], dtype=F64, device=dev),
                           torch.tensor([3.0], dtype=F64, device=dev), torch.ones(1, dtype=F64, device=dev), torch.zeros(1, dtype=F64, device=dev), iters=it)
        case(f"clamps iters={it}", abs(float(ga[0]) - ca) < 1e-9 and abs(float(gb[0]) - cb) < 1e-9, cpu=[ca, cb], gpu=[float(ga[0]), float(gb[0])])
    # 3 stopping: a row that converges early stays frozen while another row keeps iterating
    z = rng.normal(0, 1, 3000); y = (rng.random(3000) < 0.5).astype(float)
    pairs = [(30000.0, 30000.0), (3.0, 3.0)]
    cpu = [ref.fit(z, y, lb, la, iters=8) for lb, la in pairs]
    ga, gb = fit_batch(torch.as_tensor(z, device=dev), torch.as_tensor(y, device=dev), torch.tensor([p[0] for p in pairs], dtype=F64, device=dev),
                       torch.tensor([p[1] for p in pairs], dtype=F64, device=dev), torch.ones(2, dtype=F64, device=dev), torch.zeros(2, dtype=F64, device=dev), iters=8)
    case("per-row stopping", all(abs(float(ga[i]) - cpu[i][0]) < 1e-9 and abs(float(gb[i]) - cpu[i][1]) < 1e-9 for i in range(2)), cpu=cpu, gpu=[[float(ga[i]), float(gb[i])] for i in range(2)])
    # 4 ties: identical θ columns (exact ties everywhere): T must take the first minimum and be flagged; T+BT must not move and flag
    n = 2600; zc = rng.normal(0, 1, n); y = (rng.random(n) < 0.5).astype(float)
    U = np.repeat(zc[:, None], len(ref.THETAS), axis=1)
    Ut = torch.as_tensor(U, device=dev); yt = torch.as_tensor(y, device=dev)
    _, st, fl = online_t(Ut, yt, [(0.0,)], dev)
    cpu_k = ref.run_t(U, y, 0.0)[1]["k_last"]
    case("tie: T first minimum", st["k"][0] == cpu_k == 0 and fl > 0, gpu_k=st["k"][0], cpu_k=cpu_k, flags=fl)
    _, stb, fl2 = online_tbt(Ut, yt, [(0.0, 3.0, 3.0)], dev)
    cpu_tbt = ref.run_tbt(U, y, 0.0, 3.0, 3.0)[1]["k_last"]
    case("tie: T+BT hill-climb (equal neighbours)", stb["k"][0] == cpu_tbt and fl2 > 0, gpu_k=stb["k"][0], cpu_k=cpu_tbt, flags=fl2)
    # 5 left preference: a strictly convex column profile with a unique minimum to the left of K1
    prof = (np.arange(len(ref.THETAS)) - 40) ** 2 * 1e-3
    U2 = zc[:, None] + prof[None, :] * 0.0 + np.linspace(-0.2, 0.2, len(ref.THETAS))[None, :] * (zc[:, None] > 0)
    _, stb2, _ = online_tbt(torch.as_tensor(U2, device=dev), yt, [(30.0, 30.0, 30.0)], dev)
    cpu2 = ref.run_tbt(U2, y, 30.0, 30.0, 30.0)[1]["k_last"]
    case("T+BT hill-climb path", stb2["k"][0] == cpu2, gpu_k=stb2["k"][0], cpu_k=cpu2)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print("FIXTURES PASS" if res["pass"] else "FIXTURES FAIL", flush=True)
    raise SystemExit(0 if res["pass"] else 1)


def _cpu_fallback(args):
    dump, label, user, gpu_flags, gpu_seconds = args
    row = ref.phase1((dump, label, user))
    row.update({"impl": "cpu-fallback", "gpu_flags": gpu_flags, "gpu_seconds": gpu_seconds})
    return row


def cmd_phase1(a):
    """GPU phase 1 for the users not yet in --out (CPU rows already there are kept and reused). A user whose GPU fit
    raises a flag (near tie, non-finite) is not accepted from the GPU: its GPU row goes to <out>.gpu-flagged.jsonl
    (diagnostic only) and its accepted row is the CPU reference (impl "cpu-fallback", the GPU flags kept)."""
    from concurrent.futures import ProcessPoolExecutor
    dev = torch.device(a.device)
    users = json.loads(Path(a.users).read_text())["users"]
    out = Path(a.out); diag = Path(str(out) + ".gpu-flagged.jsonl")
    done = {json.loads(l)["user_id"] for l in open(out)} if out.exists() else set()
    if diag.exists():   # flagged on an earlier run: their accepted row comes from `fallback`, not another GPU pass
        done |= {json.loads(l)["user_id"] for l in open(diag)}
    sizes = {u: (Path(a.dump) / f"{u}_{a.label.replace('/', '_')}_curve.npz") for u in users}
    present = [u for u in users if sizes[u].exists() and u not in done]
    present.sort(key=lambda u: -sizes[u].stat().st_size)
    t0 = time.time(); flagged = []
    with open(out, "a") as fh, open(diag, "a") as dh:
        for i, u in enumerate(present, 1):
            row = phase1_user(a.dump, a.label, u, dev)
            if needs_cpu(row):
                dh.write(json.dumps(row) + "\n"); dh.flush(); flagged.append((u, row["flags"], row["seconds"]))
            else:
                fh.write(json.dumps(row) + "\n"); fh.flush()
            if i % 25 == 0 or i == len(present):
                print(f"[phase1-gpu] {i}/{len(present)} users, {time.time() - t0:.0f}s, flagged {len(flagged)}", flush=True)
    print(f"[phase1-gpu] GPU part done in {time.time() - t0:.0f}s; {len(flagged)} flagged users need the CPU fallback", flush=True)
    if a.defer_fallback:
        return
    if flagged:
        with ProcessPoolExecutor(a.workers) as ex, open(out, "a") as fh:
            for row in ex.map(_cpu_fallback, [(a.dump, a.label, u, f, sec) for u, f, sec in flagged]):
                fh.write(json.dumps(row) + "\n"); fh.flush()
    print(f"[phase1-gpu] complete in {time.time() - t0:.0f}s", flush=True)


def cmd_fallback(a):
    """Settle every user in <out>.gpu-flagged.jsonl not yet accepted in <out> (amendment A3):
      near-tie flags only, finite output  -> the GPU row is accepted (impl "gpu", flags kept, "flag_policy": "A3 diagnostic");
      non-finite output                   -> CPU reference row (impl "cpu-fallback"), computed under an exclusive lock per user.
    With --wait, return only when every such user has an accepted row."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    out = Path(a.out); diag = Path(str(out) + ".gpu-flagged.jsonl")

    def accepted():
        return {json.loads(l)["user_id"] for l in open(out)} if out.exists() else set()
    rows = {}
    for line in (open(diag) if diag.exists() else []):
        r = json.loads(line); rows[r["user_id"]] = r
    done = accepted()
    promote = [r for u, r in rows.items() if u not in done and not needs_cpu(r)]
    with open(out, "a") as fh:
        for r in promote:
            r["flag_policy"] = "A3 diagnostic (near tie, GPU row accepted)"
            fh.write(json.dumps(r) + "\n")
    todo = sorted([r for u, r in rows.items() if u not in done and needs_cpu(r)], key=lambda r: -r["n"])
    mine = []
    for r in todo:
        lock = Path(f"{out}.fallback-{r['user_id']}.lock")
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)); mine.append(r)
        except FileExistsError:
            pass
    t0 = time.time()
    print(f"[fallback] {len(rows)} users in the flag file: {len(promote)} near-tie rows accepted from the GPU now, "
          f"{len(todo)} need the CPU (non-finite), {len(mine)} computed here", flush=True)
    try:
        if mine:
            with ProcessPoolExecutor(max(1, min(a.workers, len(mine)))) as ex, open(out, "a") as fh:
                for i, row in enumerate(ex.map(_cpu_fallback, [(a.dump, a.label, r["user_id"], r["flags"], r["seconds"]) for r in mine]), 1):
                    fh.write(json.dumps(row) + "\n"); fh.flush()
                    Path(f"{out}.fallback-{row['user_id']}.lock").unlink(missing_ok=True)
                    print(f"[fallback] {i}/{len(mine)} done ({row['user_id']}), {time.time() - t0:.0f}s", flush=True)
    finally:
        for r in mine:
            Path(f"{out}.fallback-{r['user_id']}.lock").unlink(missing_ok=True)
    need = {u for u, r in rows.items() if needs_cpu(r)}
    if a.wait:
        while not need <= accepted():
            missing = need - accepted()
            if not [u for u in missing if Path(f"{out}.fallback-{u}.lock").exists()]:
                raise SystemExit(f"[fallback] users neither accepted nor in progress: {sorted(missing)[:10]}")
            time.sleep(60)
    print(f"[fallback] complete", flush=True)


def cmd_explain(a):
    """Every flag event of one user's GPU phase 1, with the CPU's decision at the same point (CPU theta-grid logits,
    the GPU's state at that point): T recomputes the block's argmin from the CPU prefix sums; T+BT recomputes the
    hill-climb comparison with numpy for the same (k, a, b)."""
    dev = torch.device(a.device)
    d = ref.load(a.dump, a.label, a.user)
    y = torch.as_tensor(d["y"], dtype=F64, device=dev)
    U, _ = theta_logits_gpu(d, dev)
    ev_t, ev_tbt = [], []
    online_t(U, y, ref.COMBOS["T"], dev, events=ev_t)
    online_tbt(U, y, ref.COMBOS["TBT"], dev, events=ev_tbt)
    Uc, _ = ref.theta_logits(d); yc = d["y"]
    Cc = np.cumsum(ref.losses(Uc, yc[:, None]), axis=0)
    for e in ev_t:
        v = Cc[e["prefix"] - 1] + ref.pen_t(e["combo"][0])
        kc = int(np.argmin(v)); vv = v.copy(); vv[kc] = np.inf
        e.update({"cpu_best_k": kc, "cpu_best": float(v[kc]), "cpu_runner_k": int(np.argmin(vv)), "cpu_runner": float(vv.min()),
                  "observed_disagreement": kc != e["best_k"]})
    for e in ev_tbt:
        s, k, aa, bb = e["prefix"], e["k"], e["a"], e["b"]
        pen = ref.pen_t(e["combo"][0])
        f = lambda j: float(ref.losses(aa * Uc[:s, j] + bb, yc[:s]).sum() + pen[j]) if 0 <= j < len(ref.THETAS) else float("inf")
        fl, fk, fr = f(k - 1), f(k), f(k + 1)
        bestc = k - 1 if fl <= fr else k + 1; fb = min(fl, fr)
        cpu_move = fb < fk
        e.update({"cpu_f_k": fk, "cpu_f_left": fl, "cpu_f_right": fr, "cpu_move": cpu_move, "cpu_to": bestc if cpu_move else k,
                  "observed_disagreement": (cpu_move != e["gpu_move"]) or (cpu_move and bestc != e["gpu_to"]),
                  "max_abs_f_diff_gpu_cpu": max(abs(fl - e["f_left"]) if math.isfinite(fl) else 0, abs(fk - e["f_k"]), abs(fr - e["f_right"]) if math.isfinite(fr) else 0)})
    out = {"user_id": a.user, "n": len(yc), "events": ev_t + ev_tbt}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    for e in out["events"]:
        if e["variant"] == "T":
            print(f"T  combo {e['combo']} block {e['block']} (prefix {e['prefix']}): best k={e['best_k']} {e['best']:.6f}, runner-up k={e['runner_k']} {e['runner']:.6f}, "
                  f"gap {e['gap']:.3e} <= thr {e['threshold']:.3e}; CPU best k={e['cpu_best_k']} gap {e['cpu_runner'] - e['cpu_best']:.3e}; disagree={e['observed_disagreement']}")
        else:
            print(f"TBT combo {e['combo']} block {e['block']} (prefix {e['prefix']}) round {e['round']} {e['decision']}: k={e['k']} f_k={e['f_k']:.6f} "
                  f"f_left={e['f_left']:.6f} f_right={e['f_right']:.6f} thr {e['threshold']:.3e}; GPU move={e['gpu_move']}->{e['gpu_to']}, "
                  f"CPU move={e['cpu_move']}->{e['cpu_to']}; |f gpu-cpu| <= {e['max_abs_f_diff_gpu_cpu']:.2e}; disagree={e['observed_disagreement']}")


def cmd_bench(a):
    dev = torch.device(a.device)
    torch.cuda.synchronize() if dev.type == "cuda" else None
    t0 = time.perf_counter()
    row = phase1_user(a.dump, a.label, a.user, dev)
    print(json.dumps({"user_id": a.user, "n": row["n"], "seconds": row["seconds"], "flags": row["flags"]}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("phase1", "validate"):
        p = sub.add_parser(name)
        for k in ("dump", "label", "users", "out"):
            p.add_argument(f"--{k}", required=True)
        p.add_argument("--device", default="cuda")
        if name == "validate":
            p.add_argument("--cpu-ref")
        else:
            p.add_argument("--workers", type=int, default=16)
            p.add_argument("--defer-fallback", action="store_true", help="GPU part only; flagged users wait for `fallback`")
    p = sub.add_parser("fallback")
    for k in ("dump", "label", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--wait", action="store_true", help="return only when every flagged user is accepted")
    p = sub.add_parser("fixtures"); p.add_argument("--out", required=True); p.add_argument("--device", default="cuda")
    p = sub.add_parser("explain")
    for k in ("dump", "label", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--user", type=int, required=True); p.add_argument("--device", default="cuda")
    p = sub.add_parser("bench")
    for k in ("dump", "label"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--user", type=int, required=True); p.add_argument("--device", default="cuda")
    a = ap.parse_args()
    {"phase1": cmd_phase1, "validate": cmd_validate, "fixtures": cmd_fixtures, "bench": cmd_bench, "fallback": cmd_fallback, "explain": cmd_explain}[a.cmd](a)
