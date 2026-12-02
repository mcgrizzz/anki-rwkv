"""EX03 review check 1, part B: the scorer pipeline (small_model_heldout.py, fp32 variant, scorer-built e2s-query
inputs, GPU) vs part A's full-history forward (trainer-built show-time inputs, CPU float32), per benchmark review,
for A0, G1 and G2. Reports, per model and head, max |dp|; and the gate effect agreement
max |(p_G - p_A0)_scorer - (p_G - p_A0)_partA|, plus the size of the gate effect itself (so a pass is informative).
Pass: max |dp| < 1e-4 for every model and head (if A0 itself exceeds it, the input construction differs and the
gate-effect agreement < 1e-4 is the criterion; reported either way)."""
import json
from pathlib import Path
import numpy as np
E = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex03/artifacts/ex/ex03/checks/path-check")
D = Path("/mnt/bulk/ML/anki-rwkv-work/dumps/ex03/pathcheck")
LABEL = "sm118-e26-dec2ep32k-t91s2_fp32@e2s-query"
users = json.loads((E / "users.json").read_text())["users"]
res = {"method": __doc__, "users": users, "per_user": [], "summary": {}}
agg = {}
for u in users:
    S, A = {}, {}
    for m in ("A0", "G1", "G2"):
        z = np.load(D / m / f"{u}_{LABEL}.npz"); f = np.load(E / f"full_{m}_{u}.npz")
        S[m] = {"th": z["review_th"], "instant": z["p_instant"].astype(np.float64), "ahead": z["p_ahead"].astype(np.float64)}
        A[m] = {}
        for h in ("instant", "ahead"):
            pos = np.searchsorted(f[f"{h}_th"], S[m]["th"])
            ok = (pos < len(f[f"{h}_th"])) & (f[f"{h}_th"][np.minimum(pos, len(f[f"{h}_th"]) - 1)] == S[m]["th"])
            if not ok.all():
                raise SystemExit(f"user {u} {m} {h}: {int((~ok).sum())} benchmark reviews missing in part A")
            A[m][h] = f[f"{h}_p"][pos].astype(np.float64)
    assert all(np.array_equal(S[m]["th"], S["A0"]["th"]) for m in S)
    rec = {"user": u, "benchmark_reviews": int(len(S["A0"]["th"]))}
    for h in ("instant", "ahead"):
        for m in ("A0", "G1", "G2"):
            d = float(np.abs(S[m][h] - A[m][h]).max()); rec[f"{m}_{h}_max_abs_dp"] = d
            agg[(m, h)] = max(agg.get((m, h), 0.0), d)
        for g in ("G1", "G2"):
            eff_s, eff_a = S[g][h] - S["A0"][h], A[g][h] - A["A0"][h]
            rec[f"{g}_{h}_gate_effect_max_abs"] = float(np.abs(eff_a).max())
            rec[f"{g}_{h}_gate_effect_mean_abs"] = float(np.abs(eff_a).mean())
            rec[f"{g}_{h}_gate_effect_agreement_max_abs"] = float(np.abs(eff_s - eff_a).max())
            agg[(g, h, "agree")] = max(agg.get((g, h, "agree"), 0.0), rec[f"{g}_{h}_gate_effect_agreement_max_abs"])
            agg[(g, h, "effect")] = max(agg.get((g, h, "effect"), 0.0), rec[f"{g}_{h}_gate_effect_max_abs"])
    res["per_user"].append(rec)
res["summary"] = {" ".join(k): v for k, v in agg.items()}
direct = all(agg[(m, h)] < 1e-4 for m in ("A0", "G1", "G2") for h in ("instant", "ahead"))
agree = all(agg[(g, h, "agree")] < 1e-4 for g in ("G1", "G2") for h in ("instant", "ahead"))
res["pass_direct"], res["pass_gate_effect_agreement"] = direct, agree
res["ALL PASS"] = direct and agree
(E / "part-b.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res["summary"], indent=1)); print("ALL PASS" if res["ALL PASS"] else f"direct {direct} agreement {agree}")
