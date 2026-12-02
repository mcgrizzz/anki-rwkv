"""EX03 review check 1B control: how much do the scorer's own predictions and gate effects move when only the random
id/day code draw changes (--seed-offset 1 vs 0; same pipeline, same GPU, fp32)? Compared with part B's
scorer-vs-trainer-input differences, where the codes are drawn differently (seed per window, batched_id_encodings)."""
import json
from pathlib import Path
import numpy as np
E = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex03/artifacts/ex/ex03/checks/path-check")
D0, D1 = Path("/mnt/bulk/ML/anki-rwkv-work/dumps/ex03/pathcheck"), Path("/mnt/bulk/ML/anki-rwkv-work/dumps/ex03/pathcheck-seed1")
LABEL = "sm118-e26-dec2ep32k-t91s2_fp32@e2s-query"
B = json.loads((E / "part-b.json").read_text())
users = json.loads((E / "users.json").read_text())["users"]
res = {"method": __doc__, "seed_control": {}, "part_b": {}}
for h, key in (("instant", "p_instant"), ("ahead", "p_ahead")):
    dp = {m: [] for m in ("A0", "G1", "G2")}; agree = {g: [] for g in ("G1", "G2")}
    for u in users:
        z0 = {m: np.load(D0 / m / f"{u}_{LABEL}.npz") for m in dp}; z1 = {m: np.load(D1 / m / f"{u}_{LABEL}.npz") for m in dp}
        assert all(np.array_equal(z0[m]["review_th"], z1[m]["review_th"]) for m in dp)
        for m in dp:
            dp[m].append(np.abs(z0[m][key].astype(np.float64) - z1[m][key].astype(np.float64)))
        for g in agree:
            e0 = z0[g][key].astype(np.float64) - z0["A0"][key]; e1 = z1[g][key].astype(np.float64) - z1["A0"][key]
            agree[g].append(np.abs(e0 - e1))
    res["seed_control"][h] = {**{f"{m}_max_abs_dp": float(np.concatenate(v).max()) for m, v in dp.items()},
                              **{f"{m}_median_abs_dp": float(np.median(np.concatenate(v))) for m, v in dp.items()},
                              **{f"{g}_gate_effect_disagreement_max": float(np.concatenate(v).max()) for g, v in agree.items()},
                              **{f"{g}_gate_effect_disagreement_median": float(np.median(np.concatenate(v))) for g, v in agree.items()}}
    res["part_b"][h] = {k.split(" ")[0] + ("_gate_effect_disagreement_max" if k.endswith("agree") else "_gate_effect_max" if k.endswith("effect") else "_max_abs_dp"): v
                        for k, v in B["summary"].items() if f" {h}" in k}
(E / "part-b-seed-control.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
