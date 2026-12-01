"""EX01 report from the per-user rows of ex01_fit.py (artifacts/ex/ex01/design.md, "Metrics and go rule").

Per model, set, head and variant (vs C0 on the same reviews):
  Δ% = 100 (Σ_u L_u − Σ_u L0_u) / Σ_u L0_u, review-weighted over all benchmark reviews (first blocks included),
  paired user bootstrap, 2,000 resamples, seed 0, 95% percentile interval (SM66's boot_idx / ci).
  go (curve head) = CI upper < 0 and Δ% <= −0.05%.
Also: Δ% after the first block; user-averaged LogLoss change (%); within-user AUC change (mean over users, CI);
share of users improved; slices (same-day, after a lapse, a card's first 3 reviews, 128+ earlier answers; light / mid /
heavy users = terciles of the set's review counts); θ at the last refit (T, T+BT).

usage: ex01_report.py --rows ex01-rows-<model>-<set>.jsonl --counts run.json --out-dir O
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

B, SEED, GO = 2000, 0, -0.05
SLICES = {"same_day": "same-day re-reviews", "after_lapse": "review right after a lapse", "first3": "a card's first 3 reviews",
          "long128": "cards that eventually accumulate 128+ answers"}


def boot_idx(U):
    return np.random.default_rng(SEED).integers(0, U, size=(B, U))


def pct_ci(num, den, idx):
    point = 100 * num.sum() / den.sum()
    bs = 100 * num[idx].sum(axis=1) / den[idx].sum(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(float(point), 4), round(float(lo), 4), round(float(hi), 4)]


def mean_ci(x, idx):
    bs = x[idx].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return [round(float(x.mean()), 6), round(float(lo), 6), round(float(hi), 6)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--counts", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.rows)]
    counts = json.loads(Path(a.counts).read_text())["review_counts"]
    model, dset = rows[0]["model"], rows[0]["set"]
    by = defaultdict(dict)
    for r in rows:
        by[(r["head"], r["variant"])][r["user_id"]] = r
    users = sorted(by[("curve", "C0")])
    U = len(users)
    idx = boot_idx(U)
    rc = np.array([counts[str(u)] for u in users])
    t1, t2 = np.percentile(rc, [100 / 3, 200 / 3])
    groups = {"light": rc <= t1, "mid": (rc > t1) & (rc <= t2), "heavy": rc > t2}
    out = {"model": model, "set": dset, "users": U, "benchmark_reviews": int(sum(by[("curve", "C0")][u]["n"] for u in users)),
           "bootstrap": {"resamples": B, "seed": SEED, "interval": "95% percentile, paired over users"},
           "go_rule": "curve head: CI upper < 0 and delta% <= -0.05", "tercile_cuts_reviews": [float(t1), float(t2)], "results": {}}
    for (head, var), rr in sorted(by.items()):
        if var == "C0":
            continue
        R = [rr[u] for u in users]
        L = np.array([r["loss"] for r in R]); L0 = np.array([r["loss_c0"] for r in R])
        n = np.array([r["n"] for r in R]); first = np.array([r["loss_first"] for r in R])
        res = {"delta_pct": pct_ci(L - L0, L0, idx), "delta_pct_after_first_block": pct_ci(L - L0, L0 - first, idx),
               "logloss_c0": round(float(L0.sum() / n.sum()), 6), "logloss": round(float(L.sum() / n.sum()), 6)}
        ua, ua0 = L / n, L0 / n
        bs = 100 * (ua[idx].mean(axis=1) - ua0[idx].mean(axis=1)) / ua0[idx].mean(axis=1)
        res["user_avg_delta_pct"] = [round(float(100 * (ua.mean() - ua0.mean()) / ua0.mean()), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]
        res["users_improved_share"] = round(float((L < L0).mean()), 4)
        ok = np.array([r["auc"] is not None and r["auc_c0"] is not None for r in R])
        dauc = np.array([(r["auc"] - r["auc_c0"]) if k else 0.0 for r, k in zip(R, ok)])
        sub = np.flatnonzero(ok); sidx = boot_idx(len(sub))
        res["within_user_auc"] = {"users": int(ok.sum()), "auc_c0_mean": round(float(np.mean([R[i]["auc_c0"] for i in sub])), 6),
                                  "delta_mean_ci": mean_ci(dauc[sub], sidx)}
        res["slices"] = {}
        for key, name in SLICES.items():
            cnt = np.array([r["slices"][key][0] for r in R]); s0 = np.array([r["slices"][key][1] for r in R]); s1 = np.array([r["slices"][key][2] for r in R])
            res["slices"][name] = {"reviews": int(cnt.sum()), "users": int((cnt > 0).sum()),
                                   "delta_pct": pct_ci(s1 - s0, s0, idx) if s0.sum() > 0 else None}
        for g, m in groups.items():
            gi = np.flatnonzero(m)
            res["slices"][f"{g} users"] = {"users": int(m.sum()), "reviews": int(n[gi].sum()), "delta_pct": pct_ci((L - L0)[gi], L0[gi], boot_idx(len(gi)))}
        if var in ("T", "TBT"):
            th = np.array([r.get("theta_last", 1.0) for r in R])
            res["theta_last"] = {"quantiles_5_25_50_75_95": [round(float(x), 4) for x in np.percentile(th, [5, 25, 50, 75, 95])],
                                 "share_theta_1": round(float((th == 1.0).mean()), 4),
                                 "beyond_point_grid_reviews": int(sum(r.get("beyond_point_grid", 0) for r in R))}
        res["priors_used"] = sorted({json.dumps(r.get("prior"), sort_keys=True) for r in R})
        if head == "curve":
            d, lo, hi = res["delta_pct"]
            res["go"] = bool(hi < 0 and d <= GO)
        out["results"][f"{head}/{var}"] = res
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    (od / f"ex01-result-{model}-{dset}.json").write_text(json.dumps(out, indent=1) + "\n")
    lines = [f"### {model}, {dset}: {U} users, {out['benchmark_reviews']:,} benchmark reviews", "",
             "| head / variant | LogLoss C0 → variant | Δ% [95% CI] | after first block | user-avg Δ% | users better | within-user AUC Δ [CI] | go |",
             "|---|---|---|---|---|---|---|---|"]
    for k, r in out["results"].items():
        d = r["delta_pct"]; f = r["delta_pct_after_first_block"]; ua = r["user_avg_delta_pct"]; au = r["within_user_auc"]["delta_mean_ci"]
        lines.append(f"| {k} | {r['logloss_c0']:.6f} → {r['logloss']:.6f} | {d[0]:+.3f}% [{d[1]:+.3f}, {d[2]:+.3f}] | {f[0]:+.3f}% | "
                     f"{ua[0]:+.3f}% | {100 * r['users_improved_share']:.1f}% | {au[0]:+.5f} [{au[1]:+.5f}, {au[2]:+.5f}] | "
                     f"{'GO' if r.get('go') else ('no go' if 'go' in r else '-')} |")
    lines += ["", "Slices (Δ% [95% CI]):", "", "| head / variant | " + " | ".join(next(iter(out["results"].values()))["slices"]) + " |",
              "|---|" + "---|" * len(next(iter(out["results"].values()))["slices"])]
    for k, r in out["results"].items():
        cells = []
        for s, v in r["slices"].items():
            dp = v["delta_pct"]
            cells.append("-" if dp is None else f"{dp[0]:+.3f}% [{dp[1]:+.3f}, {dp[2]:+.3f}] (n={v['reviews']:,})")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    (od / f"ex01-result-{model}-{dset}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:4 + len(out["results"])]))


if __name__ == "__main__":
    main()
