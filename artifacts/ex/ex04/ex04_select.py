#!/usr/bin/env python
"""EX04: the pre-registered configuration selection on the internal validation users (artifacts/ex/ex04/design.md
"Selection"), from the scorer rows of A0, the 4 configurations and the zero-gate control Z (w8+s8, show-time inputs,
GPU 0). Z (peak lr 0) is not a candidate; its rows must equal A0's in every non-metadata field (P5). Review-weighted benchmark LogLoss = sum_u size_u * LogLoss_u / sum_u size_u.
  1. Feasible: curve LogLoss <= A0's * (1 + 0.0005).
  2. Among feasible ones, the best binary instant LogLoss; tie set = feasible configurations within 1e-4 relative of the best;
     choose the smaller peak learning rate, then the larger lam.
  3. No feasible configuration: the arm is unsuccessful (the guard is not relaxed).
usage: ex03_select.py --rows-dir D --out selection.json   (D/rows-A0.jsonl, D/rows-<folder>.jsonl)
"""
import argparse
import json
import re
from pathlib import Path

FEASIBLE, TIE = 5e-4, 1e-4


def weighted(path):
    rows = [r for r in map(json.loads, open(path)) if "benchmark" in r and r["benchmark"].get("size")]
    users = sorted(r["user_id"] for r in rows)
    out = {"users": len(rows), "user_ids": users}
    for head, key in (("curve", "ahead"), ("instant", "instant")):
        n = sum(r["benchmark"][key]["size"] for r in rows)
        out[head] = sum(r["benchmark"][key]["size"] * r["benchmark"][key]["LogLoss"] for r in rows) / n
        out[f"{head}_reviews"] = n
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = Path(a.rows_dir)
    a0 = weighted(d / "rows-A0.jsonl")
    configs = {}
    for f in sorted(d.glob("rows-ex04-*.jsonl")):
        name = f.name[len("rows-"):-len(".jsonl")]
        m = re.match(r"ex04-(g1)-lr([0-9.e-]+)-lam([0-9.e-]+)$", name)
        w = weighted(f)
        if w["user_ids"] != a0["user_ids"]:
            raise SystemExit(f"{name}: scored users differ from A0's")
        configs[name] = {"arm": m.group(1).upper(), "peak_lr": float(m.group(2)), "lam": float(m.group(3)),
                         "curve": w["curve"], "instant": w["instant"],
                         "curve_rel_vs_A0": w["curve"] / a0["curve"] - 1, "instant_rel_vs_A0": w["instant"] / a0["instant"] - 1}
    res = {"rule": __doc__.split("\n\n")[0], "A0": {k: a0[k] for k in ("users", "curve", "instant", "curve_reviews")},
           "configurations": configs, "selected": {}}
    META = {"checkpoint", "model_seconds", "parameters", "prepare_seconds", "provenance_commit", "provenance_dirty",
            "scorer", "weight_bytes"}
    rows = lambda p: {r["user_id"]: r for r in map(json.loads, open(p)) if "user_id" in r}
    a0r, zr = rows(d / "rows-A0.jsonl"), rows(d / "rows-ex04-g1-lr0-lam0.jsonl")
    zdiff = sorted({k for u in a0r for k in set(a0r[u]) | set(zr.get(u, {})) if k not in META and a0r[u].get(k) != zr.get(u, {}).get(k)})
    res["P5_Z_equals_A0_rows"] = {"users": len(zr), "differing_fields": zdiff, "pass": sorted(a0r) == sorted(zr) and not zdiff}
    configs = {k: v for k, v in configs.items() if v["peak_lr"] > 0}
    res["configurations"] = configs
    for arm in ("G1",):
        cand = {k: v for k, v in configs.items() if v["arm"] == arm}
        if len(cand) != 4:
            raise SystemExit(f"{arm}: {len(cand)} configurations scored, expected 4")
        feasible = {k: v for k, v in cand.items() if v["curve"] <= a0["curve"] * (1 + FEASIBLE)}
        if not feasible:
            res["selected"][arm] = {"status": "unsuccessful: no feasible configuration", "feasible": []}
            continue
        best = min(v["instant"] for v in feasible.values())
        ties = {k: v for k, v in feasible.items() if (v["instant"] - best) / best <= TIE}
        pick = sorted(ties, key=lambda k: (ties[k]["peak_lr"], -ties[k]["lam"]))[0]
        res["selected"][arm] = {"status": "selected", "folder": pick, "peak_lr": ties[pick]["peak_lr"], "lam": ties[pick]["lam"],
                                "feasible": sorted(feasible), "tie_set": sorted(ties)}
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["selected"], indent=1), json.dumps(res["P5_Z_equals_A0_rows"]))
    if not res["P5_Z_equals_A0_rows"]["pass"]:
        raise SystemExit("P5 failed: Z's validation rows differ from A0's")


if __name__ == "__main__":
    main()
