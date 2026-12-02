#!/usr/bin/env python
"""EX04 gate distributions (EX03's report) (design "Reported", A1 "Reporting"): from the scorer's gate dumps (EX03_GATE_DUMP=1:
per benchmark review, the gate value a_s(x_l) of every interleaved layer step at the review's query row), the effective
multiplier 1 + a on each layer's residual, by stream and layer, overall and by EX01's slices: mean, quantiles, and the
share below 0 (the layer's residual contribution reversed). Magnitude is not importance.
usage: ex03_gates_report.py --dump DIR --data DATA --out J
"""
import argparse
import json
from pathlib import Path

import numpy as np

LABEL = "sm118-e26-dec2ep32k-t91s2_w8+s8@e2s-query"
STREAMS = ["card", "deck", "note", "preset", "user"]
SLICES = {"same_day": "same-day re-reviews", "after_lapse": "review right after a lapse", "first3": "a card's first 3 reviews",
          "long128": "cards that eventually accumulate 128+ answers"}


def masks(data, user, th):
    import pandas as pd
    df = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}", columns=["card_id", "rating", "elapsed_days"])
    ans = df.groupby("card_id").cumcount().to_numpy() + 1
    total = df.groupby("card_id")["card_id"].transform("size").to_numpy()
    prev = df.groupby("card_id")["rating"].shift(1).to_numpy()
    i = th - 1
    return {"same_day": df["elapsed_days"].to_numpy()[i] == 0, "after_lapse": prev[i] == 1, "first3": ans[i] <= 3,
            "long128": total[i] >= 128}


def summary(m):
    """m: multipliers 1 + a, one column per step."""
    q = np.percentile(m, [1, 5, 25, 50, 75, 95, 99], axis=0)
    return [{"mean": round(float(m[:, k].mean()), 5), "quantiles_1_5_25_50_75_95_99": [round(float(v), 5) for v in q[:, k]],
             "share_below_0": round(float((m[:, k] < 0).mean()), 6)} for k in range(m.shape[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--sample", type=int, default=0, help="reviews per user kept for quantiles (0 = all)")
    a = ap.parse_args()
    files = sorted(Path(a.dump).glob(f"*_{LABEL}_gates.npz"))
    allm, sl = [], {k: [] for k in SLICES}
    steps = None
    for f in files:
        z = np.load(f)
        user = int(f.name.split("_")[0])
        m = 1.0 + z["a"].astype(np.float64)
        steps = z["steps"].tolist() if steps is None else steps
        if z["steps"].tolist() != steps:
            raise SystemExit(f"{f.name}: different layer steps")
        mk = masks(a.data, user, z["review_th"])
        allm.append(m)
        for k in SLICES:
            sl[k].append(m[mk[k]])
    M = np.concatenate(allm)
    names = [f"{STREAMS[i]}{layer}" for i, layer in steps]
    out = {"users": len(files), "reviews": int(len(M)), "steps": names, "overall": dict(zip(names, summary(M))),
           "by_slice": {SLICES[k]: dict(zip(names, summary(np.concatenate(v)))) for k, v in sl.items() if sum(len(x) for x in v)},
           "note": "multiplier 1 + a_s(x_l) on layer l's residual (y_l - x_l) of stream s at the review's query row; "
                   "below 0 = that layer's residual reversed; magnitude is not importance"}
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({n: (v["mean"], v["share_below_0"]) for n, v in out["overall"].items()}))


if __name__ == "__main__":
    main()
