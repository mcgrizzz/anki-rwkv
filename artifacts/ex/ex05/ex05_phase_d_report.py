#!/usr/bin/env python
"""EX05 phase D report (design §6 and amendment A1), CPU only. Run only after checks 1-4 pass (the pipeline enforces it).

Per model and curve (developmental; EX01's examined held-out sets):
  every arm vs C0: review-weighted Δ% = 100 (Σ L_arm − Σ L_C0) / Σ L_C0, paired user bootstrap (2,000, seed 0, 95%
  percentile), share of users improved.
Continue rule (D -> S; design §6, A1.2: eligibility only): Big, fork curve: some λ in the grid has IT_assign@λ
  Δ ≤ −0.05% and CI upper < 0.
T+BT_assign flag (A1.4): Δ ≤ −0.05% and CI upper < 0 on a model -> "promising: separate follow-up"; never a candidate.
D2.1 (descriptive; A1.1): maturity x interval cells, summed over card-answer bins, and per card-answer bin:
  Δ% of IT_assign(30) and IT(30) vs C0 within the cell, and gap = Δ(IT_assign) − Δ(IT), each with a bootstrap CI.
  Pattern A: in the 16+ maturity row (all intervals), IT_assign(30) Δ < 0 with CI upper < 0.
  Pattern B: gap(16+ row) ≥ 2/3 x gap(1-3 row) (points), and within the 16+ row gap(30+ d) − gap(< 1 d) has a CI lower
             bound > 0.
  Neither or both: "indeterminate". Patterns are descriptive, not identifications.
D2.2 (exploratory; A1.3): users with >= 8 usable blocks: median R (card-clustered and naive), share R > 2, median lag-1
  autocorrelation. Not interpreted as a drift test.
usage: ex05_phase_d_report.py --runs model:curve:rows.jsonl ... --out-dir O
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

B, SEED, GO = 2000, 0, -0.05
LAMS = ["30", "300", "3000", "30000", "300000"]
MAT = ["0", "1-3", "4-15", "16+"]
IVL = ["<1 d", "1-6 d", "7-29 d", "30+ d"]
ANSB = ["answer <=3", "answer 4-16", "answer 17+"]


def pct(num, den, idx):
    point = 100 * num.sum() / den.sum() if den.sum() else float("nan")
    bs = 100 * num[idx].sum(1) / np.maximum(den[idx].sum(1), 1e-300)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(float(point), 4), round(float(lo), 4), round(float(hi), 4)]


def run(model, curve, rows_path):
    by = defaultdict(dict)
    for r in map(json.loads, open(rows_path)):
        by[r["variant"]][r["user_id"]] = r
    users = sorted(by["C0"])
    idx = np.random.default_rng(SEED).integers(0, len(users), size=(B, len(users)))
    L = {v: np.array([by[v][u]["loss"] for u in users]) for v in by}
    c0 = L["C0"]
    arms = {}
    for v in sorted(by):
        if v == "C0":
            continue
        arms[v] = {"delta_pct": pct(L[v] - c0, c0, idx), "users_improved": round(float((L[v] < c0).mean()), 4)}
    res = {"model": model, "curve": curve, "users": len(users), "reviews": int(sum(by["C0"][u]["n"] for u in users)), "arms": arms}
    # side outputs
    side = {s["user_id"]: s for s in map(json.loads, open(str(rows_path).replace(".jsonl", "") + "-side.jsonl"))}
    Cc = np.array([side[u]["cells"] for u in users])            # users x mat x ivl x ans x (n, C0, IT_assign, IT)

    def cell(sel):
        x = Cc[sel].reshape(len(users), -1, 4).sum(1) if isinstance(sel, tuple) else Cc[sel]
        n, l0, la, li = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        return {"reviews": int(n.sum()), "IT_assign": pct(la - l0, l0, idx), "IT": pct(li - l0, l0, idx),
                "gap": pct(la - li, l0, idx)}

    sl = lambda m=slice(None), i=slice(None), a=slice(None): (slice(None), m, i, a)
    d21 = {"by_maturity_interval": {f"{MAT[m]} | {IVL[i]}": cell(sl(m, i)) for m in range(4) for i in range(4)},
           "by_maturity": {MAT[m]: cell(sl(m)) for m in range(4)},
           "by_card_answer_bin": {ANSB[a]: {f"{MAT[m]} | {IVL[i]}": cell(sl(m, i, a)) for m in range(4) for i in range(4)} for a in range(3)}}
    g = lambda m, i: Cc[:, m, i, :, :].sum(1)
    hi_old, lo_old = g(3, 3), g(3, 0)
    # gap(30+) − gap(<1 d) in the 16+ row, as a difference of two ratios, bootstrapped jointly
    def gap_ratio(x, ii):
        return 100 * (x[ii, 2] - x[ii, 3]).sum(-1) / np.maximum(x[ii, 1].sum(-1), 1e-300)
    pt = gap_ratio(hi_old, slice(None)) - gap_ratio(lo_old, slice(None))
    bs = gap_ratio(hi_old, idx) - gap_ratio(lo_old, idx)
    d21["gap_16plus_30d_minus_lt1d"] = [round(float(pt), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]
    row16, row13 = d21["by_maturity"]["16+"], d21["by_maturity"]["1-3"]
    A = row16["IT_assign"][0] < 0 and row16["IT_assign"][2] < 0
    Bp = (row13["gap"][0] > 0 and row16["gap"][0] >= (2 / 3) * row13["gap"][0]) and d21["gap_16plus_30d_minus_lt1d"][1] > 0
    d21["pattern"] = "A" if A and not Bp else "B" if Bp and not A else "indeterminate"
    d21["pattern_flags"] = {"A": bool(A), "B": bool(Bp)}
    res["D2_1_descriptive"] = d21
    var = [side[u]["var"] for u in users if side[u]["var"] and side[u]["var"].get("R_clustered") is not None]
    if var:
        Rc = np.array([v["R_clustered"] for v in var]); Rn = np.array([v["R_naive"] for v in var])
        ac = np.array([v["lag1_autocorr"] for v in var if v["lag1_autocorr"] is not None])
        res["D2_2_exploratory"] = {"users": len(var), "median_R_clustered": round(float(np.median(Rc)), 3),
                                   "share_R_clustered_gt_2": round(float((Rc > 2).mean()), 3),
                                   "median_R_naive": round(float(np.median(Rn)), 3),
                                   "median_lag1_autocorr": round(float(np.median(ac)), 3) if len(ac) else None,
                                   "note": "exploratory (A1.3): block estimates share cards; not a drift test"}
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    results = {}
    for spec in a.runs:
        model, curve, path = spec.split(":", 2)
        results[f"{model}-{curve}"] = run(model, curve, path)
    big = results.get("big-fork")
    passing = [l for l in LAMS if big and big["arms"][f"IT_assign@{l}"]["delta_pct"][0] <= GO and big["arms"][f"IT_assign@{l}"]["delta_pct"][2] < 0]
    decision = {"rule": "design §6 / A1.2: continue to S iff, on Big's development set (fork curve), some λ gives IT_assign Δ <= -0.05% with CI upper < 0 (eligibility only; S chooses λ)",
                "lambdas_meeting_rule": passing, "continue_to_S": bool(passing)}
    tbt = {k: {"TBT_assign": r["arms"]["TBT_assign"]["delta_pct"], "TBT": r["arms"]["TBT"]["delta_pct"],
               "promising_separate_followup": r["arms"]["TBT_assign"]["delta_pct"][0] <= GO and r["arms"]["TBT_assign"]["delta_pct"][2] < 0}
           for k, r in results.items()}
    doc = {"status": "developmental (examined cohorts; in-sample for every λ)", "decision": decision, "tbt_assign": tbt, "results": results}
    (out / "phase-d.json").write_text(json.dumps(doc, indent=1) + "\n")
    md = ["# EX05 phase D (developmental)", "", f"**Continue to S:** {decision['continue_to_S']} (λ meeting the rule: {passing or 'none'})", ""]
    for k, r in results.items():
        md += [f"## {k} ({r['users']} users, {r['reviews']:,} reviews)", "", "| arm | Δ% vs C0 [95% CI] | users improved |", "|---|---|---|"]
        order = ["T", "T_assign", "TBT", "TBT_assign"] + [f"IT@{l}" for l in LAMS] + [f"IT_assign@{l}" for l in LAMS] + ["IT_assign@inf"]
        for v in order:
            if v in r["arms"]:
                x = r["arms"][v]; d = x["delta_pct"]
                md.append(f"| {v} | {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] | {x['users_improved']:.3f} |")
        d21 = r["D2_1_descriptive"]
        md += ["", f"D2.1 (descriptive) pattern: **{d21['pattern']}** {d21['pattern_flags']}; gap(16+, 30+ d) − gap(16+, <1 d): {d21['gap_16plus_30d_minus_lt1d']}", "",
               "| maturity \\| interval | reviews | IT_assign Δ% | IT Δ% | gap |", "|---|---|---|---|---|"]
        for c, x in d21["by_maturity_interval"].items():
            md.append(f"| {c} | {x['reviews']:,} | {x['IT_assign']} | {x['IT']} | {x['gap']} |")
        for c, x in d21["by_maturity"].items():
            md.append(f"| {c} (all) | {x['reviews']:,} | {x['IT_assign']} | {x['IT']} | {x['gap']} |")
        if "D2_2_exploratory" in r:
            md += ["", f"D2.2 (exploratory): {r['D2_2_exploratory']}"]
        md.append("")
    (out / "phase-d.md").write_text("\n".join(md) + "\n")
    print(json.dumps({"decision": decision, "tbt_assign": tbt}, indent=1))


if __name__ == "__main__":
    main()
