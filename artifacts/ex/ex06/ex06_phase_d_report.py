#!/usr/bin/env python
"""EX06 phase D report (design §4), CPU only; run only after E1-E6 pass (the pipeline enforces it).

Every arm vs C0: review-weighted curve LogLoss Δ% with a paired user bootstrap (2,000, seed 0, 95% percentile), mean
within-user AUC change with CI, share of users improved. Slices: same-day, elapsed < 1 h, post-lapse, first 3 answers,
cards that eventually accumulate 128+ answers, light/mid/heavy users (terciles of the set's benchmark review counts).
Safeguard (P vs C0): fails if any registered slice has Δ point > +0.05% and CI lower > 0.
Continue rule: P vs C0 Δ <= -0.05%, CI upper < 0, safeguard passed (E1-E6 passed upstream).
Diagnostics: share of curves changed by the projection, max |P - p_full| and max |P - p_fork| on the grid (seeded
subsample quantiles), interval ratios at ρ in {0.80, 0.90, 0.95} (P vs C0, P vs REF; seeded subsample of curves).
usage: ex06_phase_d_report.py --rows rows.jsonl --out-dir O
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

B, SEED, GO, SAFE = 2000, 0, -0.05, 0.05
SL = {"same_day": "same-day re-reviews", "lt1h": "elapsed < 1 hour", "after_lapse": "review right after a lapse",
      "first3": "a card's first 3 answers", "long128": "cards that eventually accumulate 128+ answers"}


def pct(num, den, idx):
    bs = 100 * num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(float(100 * num.sum() / den.sum()), 4), round(float(lo), 4), round(float(hi), 4)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    by = defaultdict(dict)
    for r in map(json.loads, open(a.rows)):
        by[r["variant"]][r["user_id"]] = r
    users = sorted(by["C0"])
    idx = np.random.default_rng(SEED).integers(0, len(users), size=(B, len(users)))
    n = np.array([by["C0"][u]["n"] for u in users])
    q1, q2 = np.percentile(n, [100 / 3, 200 / 3])
    terc = {"light users": n <= q1, "mid users": (n > q1) & (n <= q2), "heavy users": n > q2}
    L = lambda v: np.array([by[v][u]["loss"] for u in users])
    c0 = L("C0")
    out = {"status": "developmental (EX01 Big held-out, previously examined; REF - C0 already reported on these users)",
           "users": len(users), "reviews": int(n.sum()), "arms": {}}
    for v in ("REF", "P", "RM", "INT"):
        lv = L(v)
        d_auc = np.array([(by[v][u]["auc"] or 0) - (by[v][u]["auc_c0"] or 0) for u in users])
        bs = d_auc[idx].mean(1)
        rec = {"delta_pct": pct(lv - c0, c0, idx), "users_improved": round(float((lv < c0).mean()), 4),
               "within_user_auc_delta": [round(float(d_auc.mean()), 6)] + [round(float(x), 6) for x in np.percentile(bs, [2.5, 97.5])],
               "slices": {}}
        for k, name in SL.items():
            num = np.array([by[v][u]["slices"][k][2] - by[v][u]["slices"][k][1] for u in users])
            den = np.array([by[v][u]["slices"][k][1] for u in users])
            rec["slices"][name] = {"reviews": int(sum(by[v][u]["slices"][k][0] for u in users)), "delta_pct": pct(num, den, idx)}
        for name, mk in terc.items():
            sub = np.flatnonzero(mk)
            sidx = np.random.default_rng(SEED).integers(0, len(sub), size=(B, len(sub)))
            rec["slices"][name] = {"users": int(len(sub)), "delta_pct": pct((lv - c0)[sub], c0[sub], sidx)}
        out["arms"][v] = rec
    P = out["arms"]["P"]
    viol = [s for s, x in P["slices"].items() if x["delta_pct"][0] > SAFE and x["delta_pct"][1] > 0]
    out["safeguard"] = {"rule": "fails if any registered slice has P-vs-C0 delta point > +0.05% and CI lower > 0", "violations": viol, "pass": not viol}
    out["continue_rule"] = {"rule": "P vs C0: delta <= -0.05%, CI upper < 0, safeguard passed (E1-E6 passed upstream)",
                            "delta_pct": P["delta_pct"],
                            "continue_to_S": bool(P["delta_pct"][0] <= GO and P["delta_pct"][2] < 0 and not viol),
                            "note": "per the owner, S/C are not scored before the phase D findings are returned"}
    side = [json.loads(l) for l in open(str(a.rows).replace(".jsonl", "") + "-side.jsonl")]
    df = np.concatenate([s["dev_full_sample"] for s in side]); dk = np.concatenate([s["dev_fork_sample"] for s in side])
    q = lambda x: {f"p{p}": round(float(np.percentile(x, p)), 6) for p in (50, 90, 99)} | {"max": round(float(x.max()), 6)}
    out["projection"] = {"curves": int(sum(s["n"] for s in side)), "changed_share": round(sum(s["changed"] for s in side) / sum(s["n"] for s in side), 4),
                         "max_abs_P_minus_full_on_grid": q(df), "max_abs_P_minus_fork_on_grid": q(dk),
                         "max_abs_P_minus_full_all_curves": round(max(s["dev_full_max"] for s in side), 6)}
    iv = {}
    for rho in ("0.8", "0.9", "0.95"):
        P_ = np.concatenate([s["intervals"][rho]["P"] for s in side]).astype(float)
        C_ = np.concatenate([s["intervals"][rho]["C0"] for s in side]).astype(float)
        R_ = np.concatenate([s["intervals"][rho]["REF"] for s in side]).astype(float)
        rec = {"curves": int(len(P_))}
        for nm, other in (("P_vs_C0", C_), ("P_vs_REF", R_), ("REF_vs_C0", None)):
            r = (R_ / C_) if other is None else (P_ / other)
            rec[nm] = {"median_ratio": round(float(np.median(r)), 4), "p5_p95": [round(float(x), 4) for x in np.percentile(r, [5, 95])],
                       "share_equal": round(float((r == 1).mean()), 4), "share_changed_gt_10pct": round(float((np.abs(r - 1) > 0.1).mean()), 4)}
        iv[rho] = rec
    out["intervals"] = iv
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(a.out_dir) / "phase-d.json").write_text(json.dumps(out, indent=1) + "\n")
    md = [f"# EX06 phase D (developmental): {len(users)} users, {int(n.sum()):,} reviews", "",
          f"**Continue rule:** {out['continue_rule']['continue_to_S']} (P vs C0 {P['delta_pct']}); safeguard pass: {not viol} {viol or ''}", "",
          "| arm | Δ% vs C0 [95% CI] | users improved | within-user AUC Δ |", "|---|---|---|---|"]
    for v, x in out["arms"].items():
        md.append(f"| {v} | {x['delta_pct']} | {x['users_improved']} | {x['within_user_auc_delta']} |")
    md += ["", "| slice | REF | P | RM | INT |", "|---|---|---|---|---|"]
    for s in out["arms"]["P"]["slices"]:
        md.append(f"| {s} | " + " | ".join(str(out["arms"][v]["slices"][s]["delta_pct"]) for v in ("REF", "P", "RM", "INT")) + " |")
    md += ["", f"Projection: {out['projection']}", "", "Intervals (seeded subsample):"]
    for rho, x in iv.items():
        md.append(f"- ρ = {rho}: {x}")
    (Path(a.out_dir) / "phase-d.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"continue_rule": out["continue_rule"], "safeguard": out["safeguard"]}, indent=1))


if __name__ == "__main__":
    main()
