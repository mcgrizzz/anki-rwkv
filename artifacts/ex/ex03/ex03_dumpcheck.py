"""EX03 review check 2: is scoring with EX03_GATE_DUMP=1 identical to scoring without it?
Compares, for G1 and G2, the screen run (dump on; screen/rows-*.jsonl, dumps/ex03/screen-*) with the rescoring without
the flag (checks/dump-off/rows-*.jsonl, dumps/ex03/dumpoff-*): every non-metadata row field (exact JSON equality) and
every per-review prediction array (review_th, y, p_ahead, p_instant) bitwise, for all users."""
import argparse
import json
from pathlib import Path
import numpy as np

W = Path("/mnt/bulk/ML/anki-rwkv-work"); E = W / "wt/ex03/artifacts/ex/ex03"
LABEL = "sm118-e26-dec2ep32k-t91s2_w8+s8@e2s-query"
META = {"checkpoint", "model_seconds", "parameters", "prepare_seconds", "provenance_commit", "provenance_dirty", "scorer",
        "weight_bytes", "dump"}
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
rows = lambda p: {r["user_id"]: r for r in map(json.loads, open(p)) if "user_id" in r}
res = {"rule": "rows: every field except " + ", ".join(sorted(META)) + " equal; per-review arrays bitwise equal"}
for arm in ("G1", "G2"):
    on, off = rows(E / f"screen/rows-{arm}.jsonl"), rows(E / f"checks/dump-off/rows-{arm}.jsonl")
    fields = sorted({k for u in on for k in set(on[u]) | set(off.get(u, {})) if k not in META and on[u].get(k) != off.get(u, {}).get(k)})
    fon = {p.name: p for p in (W / f"dumps/ex03/screen-{arm}").glob(f"*_{LABEL}.npz")}
    foff = {p.name: p for p in (W / f"dumps/ex03/dumpoff-{arm}").glob(f"*_{LABEL}.npz")}
    arr_bad, n_rev, maxdiff = [], 0, 0.0
    for name in sorted(set(fon) & set(foff)):
        x, y = np.load(fon[name]), np.load(foff[name])
        for k in ("review_th", "y", "p_ahead", "p_instant"):
            if not np.array_equal(x[k], y[k]):
                arr_bad.append(f"{name}:{k}")
                if x[k].shape == y[k].shape:
                    maxdiff = max(maxdiff, float(np.abs(x[k].astype(np.float64) - y[k].astype(np.float64)).max()))
        n_rev += len(x["review_th"])
    ms = lambda r: round(sum(v.get("model_seconds", 0) for v in r.values()), 1)
    res[arm] = {"users_dump_on": len(on), "users_dump_off": len(off), "same_users": sorted(on) == sorted(off),
                "differing_row_fields": fields, "npz_files_compared": len(set(fon) & set(foff)),
                "npz_files_on_only": len(set(fon) - set(foff)), "npz_files_off_only": len(set(foff) - set(fon)),
                "benchmark_reviews_compared": n_rev, "arrays_differing": arr_bad[:20], "arrays_differing_count": len(arr_bad),
                "max_abs_difference": maxdiff, "model_seconds_dump_on": ms(on), "model_seconds_dump_off": ms(off),
                "pass": sorted(on) == sorted(off) and not fields and not arr_bad and not (set(fon) ^ set(foff))}
res["ALL PASS"] = res["G1"]["pass"] and res["G2"]["pass"]
Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
