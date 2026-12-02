"""EX03 review diagnostic v2: dropout contrast. Per model G, the paired difference-in-differences
[(G - A0) with dropout on] - [(G - A0) with dropout off], relative to A0 (dropout on), with a paired user bootstrap
(2,000, seed 0). Negative = the gate's relative advantage is larger with dropout on (the regime it was trained in).
Descriptive; not registered."""
import json
from pathlib import Path
import numpy as np
D = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex03/artifacts/ex/ex03/checks/zero-gate-diag-v2")
rows = [json.loads(l) for l in open(D / "windows.jsonl")]
users = sorted({r["user"] for r in rows}); ui = {u: i for i, u in enumerate(users)}
idx = np.random.default_rng(0).integers(0, len(users), size=(2000, len(users)))
Q = {"objective_per_update_mean": ("loss", None), "instant_kd_soft_ce": ("instant_kd_softce_sum", "n_instant"),
     "curve_kd_bce": ("curve_kd_bce_sum", "n_curve"), "hard_instant_binary_logloss": ("hard_instant_binary_ll_sum", "n_instant"),
     "hard_curve_bce": ("hard_curve_bce_sum", "n_curve")}
out = {"method": __doc__}
for q, (key, den) in Q.items():
    S = {}
    for mode in ("train", "eval"):
        for m in ("A0", "G1", "G2"):
            v = np.zeros(len(users))
            for r in rows:
                v[ui[r["user"]]] += r[f"{mode}:{m}"][key]
            S[(mode, m)] = v
    n = np.zeros(len(users))
    for r in rows:
        n[ui[r["user"]]] += 1 if den is None else r["train:A0"][den]
    base = S[("train", "A0")]
    for g in ("G1", "G2"):
        did = (S[("train", g)] - S[("train", "A0")]) - (S[("eval", g)] - S[("eval", "A0")])
        bs = 100 * did[idx].sum(1) / base[idx].sum(1)
        out[f"{q} {g}"] = [round(float(100 * did.sum() / base.sum()), 5)] + [round(float(x), 5) for x in np.percentile(bs, [2.5, 97.5])]
(D / "dropout-contrast.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "method"}, indent=1))
