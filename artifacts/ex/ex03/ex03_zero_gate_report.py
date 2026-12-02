#!/usr/bin/env python
"""EX03 review: summary of the matched zero-gate diagnostic (checks/zero-gate-diag/windows.jsonl).

Per mode (train = dropout on with the trainer's per-update seeds; eval = dropout off) and model (A0 zero gates, G1, G2
selected), over the sampled users' windows:
  objective      the trainer's per-update loss (mean over windows; the training objective is the sum of per-update
                 means), without the EX03 L2 term (reported separately)
  components     label-weighted means: curve KD-mixed BCE (with Small's constant residual), curve KD-mixed BCE raw,
                 instant KD-mixed soft 4-class CE, w regulariser; and hard-label metrics on the same rows: binary
                 instant LogLoss of p_imm vs the 0/1 recall label, curve BCE of p_curve vs the 0/1 label
Paired differences G - A0 (absolute and relative %), 95% percentile intervals from a paired user bootstrap (2,000,
seed 0); also split by first window of a user (zero state) vs later windows (carried state).
usage: python ex03_zero_gate_report.py --dir checks/zero-gate-diag
"""
import argparse
import json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); a = ap.parse_args()
D = Path(a.dir)
rows = [json.loads(l) for l in open(D / "windows.jsonl")]
diag = json.loads((D / "diagnostic.json").read_text())
users = sorted({r["user"] for r in rows})
uidx = {u: i for i, u in enumerate(users)}
B, SEED = 2000, 0
idx = np.random.default_rng(SEED).integers(0, len(users), size=(B, len(users)))
COMP = {"curve_kd_bce": ("curve_kd_bce_sum", "n_curve"), "curve_raw_kd_bce": ("curve_raw_kd_bce_sum", "n_curve"),
        "instant_kd_soft_ce": ("instant_kd_softce_sum", "n_instant"), "w_regulariser": ("w_loss_sum", "n_curve"),
        "hard_instant_binary_logloss": ("hard_instant_binary_ll_sum", "n_instant"),
        "hard_curve_bce": ("hard_curve_bce_sum", "n_curve")}


def per_user(sel, mode, model, key, den):
    num = np.zeros(len(users)); n = np.zeros(len(users))
    for r in sel:
        x = r[f"{mode}:{model}"]; i = uidx[r["user"]]
        num[i] += x[key] if key != "loss" else x["loss"]
        n[i] += x[den] if den != "windows" else 1
    return num, n


def summarise(sel):
    out = {"windows": len(sel), "users": len({r["user"] for r in sel})}
    for mode in ("train", "eval"):
        res = {}
        for name, (key, den) in [("objective_per_update_mean", ("loss", "windows"))] + list(COMP.items()):
            base_num, n = per_user(sel, mode, "A0", key, den)
            ok = n > 0
            rec = {"A0": float(base_num.sum() / n.sum())}
            for g in ("G1", "G2"):
                num, _ = per_user(sel, mode, g, key, den)
                d = num - base_num
                bs = (d[idx] * ok[idx]).sum(1) / (n[idx] * ok[idx]).sum(1)
                bsr = 100 * (d[idx] * ok[idx]).sum(1) / (base_num[idx] * ok[idx]).sum(1)
                rec[g] = float(num.sum() / n.sum())
                rec[f"{g}_minus_A0"] = [float(d.sum() / n.sum())] + [float(v) for v in np.percentile(bs, [2.5, 97.5])]
                rec[f"{g}_minus_A0_pct"] = [float(100 * d.sum() / base_num.sum())] + [float(v) for v in np.percentile(bsr, [2.5, 97.5])]
                rec[f"{g}_users_lower_than_A0"] = float((d[ok] < 0).mean())
            res[name] = rec
        out[mode] = res
    return out


report = {"method": __doc__.split("usage:")[0], "sample": diag.get("sample"), "gate_l2_terms": diag.get("gate_l2_terms"),
          "validation": diag.get("validation"), "all_windows": summarise(rows),
          "first_window_of_user_zero_state": summarise([r for r in rows if r["offset"] == 0]),
          "later_windows_carried_state": summarise([r for r in rows if r["offset"] > 0])}
(D / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
for part in ("all_windows", "first_window_of_user_zero_state", "later_windows_carried_state"):
    s = report[part]
    print(part, s["windows"], "windows", s["users"], "users")
    for mode in ("train", "eval"):
        for name, rec in s[mode].items():
            print(f"  {mode:5s} {name:30s} A0 {rec['A0']:.6f}  G1-A0 {rec['G1_minus_A0_pct'][0]:+.4f}% [{rec['G1_minus_A0_pct'][1]:+.4f}, {rec['G1_minus_A0_pct'][2]:+.4f}]"
                  f"  G2-A0 {rec['G2_minus_A0_pct'][0]:+.4f}% [{rec['G2_minus_A0_pct'][1]:+.4f}, {rec['G2_minus_A0_pct'][2]:+.4f}]")
