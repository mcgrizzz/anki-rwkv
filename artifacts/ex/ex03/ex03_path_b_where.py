"""EX03 review check 1B follow-up: where do the scorer-pipeline and trainer-input predictions differ (A0)?"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
E = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex03/artifacts/ex/ex03/checks/path-check")
D = Path("/mnt/bulk/ML/anki-rwkv-work/dumps/ex03/pathcheck")
DATA = Path("/mnt/bulk/ML/anki-rwkv-work/anki-rwkv/data/anki-revlogs-10k")
LABEL = "sm118-e26-dec2ep32k-t91s2_fp32@e2s-query"
out = {}
for u in json.loads((E / "users.json").read_text())["users"]:
    z = np.load(D / "A0" / f"{u}_{LABEL}.npz"); f = np.load(E / f"full_A0_{u}.npz")
    th = z["review_th"]
    df = pd.read_parquet(DATA / "revlogs" / f"user_id={u}")
    rec = {"benchmark_reviews": int(len(th)), "history": int(len(df)), "benchmark_th_range": [int(th.min()), int(th.max())],
           "columns": list(df.columns)}
    for h, key in (("instant", "p_instant"), ("ahead", "p_ahead")):
        pos = np.searchsorted(f[f"{h}_th"], th); a = f[f"{h}_p"][pos]; d = np.abs(z[key] - a)
        order = np.argsort(th)
        q = np.array_split(order, 10)
        rec[h] = {"share_gt_1e-5": float((d > 1e-5).mean()), "share_gt_1e-3": float((d > 1e-3).mean()),
                  "median": float(np.median(d)), "max": float(d.max()),
                  "share_gt_1e-5_by_tenth_of_benchmark": [round(float((d[i] > 1e-5).mean()), 3) for i in q],
                  "first_differing_th": int(th[d > 1e-5].min()) if (d > 1e-5).any() else None}
    out[u] = rec
print(json.dumps(out, indent=1))
