#!/usr/bin/env python
"""EX07 phase D report: non-inferiority criteria N1-N5 (design §4) and the reported extras. CPU only; run after C1-C4
and the table check pass (the pipeline enforces it).
usage: ex07_phase_d_report.py --rows rows.jsonl --out-dir O
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

B, SEED = 2000, 0
SL = {"same_day": "same-day re-reviews", "lt1h": "elapsed < 1 hour", "after_lapse": "review right after a lapse",
      "first3": "a card's first 3 answers", "long128": "cards that eventually accumulate 128+ answers"}
HBINS = np.concatenate([[0.0], np.logspace(-10, 0, 201)])


def pct(num, den, idx):
    bs = 100 * num[idx].sum(1) / den[idx].sum(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(float(100 * num.sum() / den.sum()), 6), round(float(lo), 6), round(float(hi), 6)]


def hist_q(h, qs):
    c = np.cumsum(h) / max(h.sum(), 1)
    return {f"p{q}": float(HBINS[1:][np.searchsorted(c, q / 100)]) if h.sum() else None for q in qs}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    by = defaultdict(dict)
    for r in map(json.loads, open(a.rows)):
        by[r["variant"]][r["user_id"]] = r
    users = sorted(by["C0"])
    idx = np.random.default_rng(SEED).integers(0, len(users), size=(B, len(users)))
    n = np.array([by["C0"][u]["n"] for u in users])
    c0 = np.array([by["C0"][u]["loss"] for u in users]); t0 = np.array([by["T0"][u]["loss"] for u in users])
    out = {"status": "developmental (EX01 Big held-out, previously examined)", "users": len(users), "reviews": int(n.sum())}
    N1 = pct(t0 - c0, c0, idx)
    out["N1"] = {"delta_pct": N1, "budget": "CI upper <= +0.005% and |point| <= 0.005%", "pass": N1[2] <= 0.005 and abs(N1[0]) <= 0.005}
    du = 100 * (t0 - c0) / c0
    out["N2"] = {"per_user_abs_delta_pct": {"p50": float(np.percentile(np.abs(du), 50)), "p99": float(np.percentile(np.abs(du), 99)), "max": float(np.abs(du).max())},
                 "users_changed": int((t0 != c0).sum()), "budget": "p99 <= 0.02%, max <= 0.05%",
                 "pass": float(np.percentile(np.abs(du), 99)) <= 0.02 and float(np.abs(du).max()) <= 0.05}
    q1, q2 = np.percentile(n, [100 / 3, 200 / 3])
    terc = {"light users": n <= q1, "mid users": (n > q1) & (n <= q2), "heavy users": n > q2}
    sl = {}
    for k, name in SL.items():
        num = np.array([by["T0"][u]["slices"][k][2] - by["T0"][u]["slices"][k][1] for u in users])
        den = np.array([by["T0"][u]["slices"][k][1] for u in users])
        sl[name] = {"reviews": int(sum(by["T0"][u]["slices"][k][0] for u in users)), "delta_pct": pct(num, den, idx)}
    for name, mk in terc.items():
        sub = np.flatnonzero(mk); sidx = np.random.default_rng(SEED).integers(0, len(sub), size=(B, len(sub)))
        sl[name] = {"users": int(len(sub)), "delta_pct": pct((t0 - c0)[sub], c0[sub], sidx)}
    out["N3"] = {"slices": sl, "budget": "each CI upper <= +0.01%", "pass": all(x["delta_pct"][2] <= 0.01 for x in sl.values())}
    side = [json.loads(l) for l in open(str(a.rows).replace(".jsonl", "") + "-side.jsonl")]
    h = np.sum([s["dp_hist"]["all"] for s in side], axis=0)
    mx = max(s["dp_max"] for s in side)
    qq = hist_q(h, (50, 99, 99.9, 99.99))
    out["N4"] = {"abs_dp_quantiles_bin_upper_edge": qq, "max": mx, "budget": "p99.9 <= 2e-4, max <= 2e-3",
                 "pass": qq["p99.9"] <= 2e-4 and mx <= 2e-3,
                 "by_delay": {k: {**hist_q(np.sum([s["dp_hist"][k] for s in side], axis=0), (99, 99.9)),
                                  "max": max((s["dp_max_by_delay"][k] or 0) for s in side),
                                  "reviews": int(np.sum([s["dp_hist"][k] for s in side]))} for k in side[0]["dp_max_by_delay"]}}
    iv, n5ok = {}, True
    for key in side[0]["intervals"]:
        C = np.concatenate([s["intervals"][key]["C0"] for s in side]).astype(float)
        T = np.concatenate([s["intervals"][key]["T0"] for s in side]).astype(float)
        d = np.abs(T - C)
        big = d > np.maximum(1, 0.01 * C)
        worst = d > np.maximum(2, 0.03 * C)
        rec = {"curves": int(len(C)), "equal": round(float((d == 0).mean()), 5), "pm1": round(float((d == 1).mean()), 5),
               "beyond_max1_1pct": round(float(big.mean()), 5), "max_abs_days": float(d.max()),
               "max_rel": round(float((d / C).max()), 5), "p999_rel": round(float(np.percentile(d / C, 99.9)), 5),
               "exceeds_max2_3pct": int(worst.sum())}
        rec["pass"] = rec["beyond_max1_1pct"] <= 0.001 and rec["exceeds_max2_3pct"] == 0
        n5ok &= rec["pass"]
        iv[key] = rec
    out["N5"] = {"by_rho_dmax": iv, "budget": "share |Δ| > max(1 d, 1%) <= 0.1%; no |Δ| > max(2 d, 3%)", "pass": n5ok}
    d_auc = np.array([(by["T0"][u]["auc"] or 0) - (by["T0"][u]["auc_c0"] or 0) for u in users])
    out["extras"] = {"within_user_auc_delta_mean": float(d_auc.mean()), "within_user_auc_delta_max_abs": float(np.abs(d_auc).max())}
    out["non_inferior"] = all(out[k]["pass"] for k in ("N1", "N2", "N3", "N4", "N5"))
    Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    (Path(a.out_dir) / "phase-d.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: (v["pass"] if isinstance(v, dict) and "pass" in v else v) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
