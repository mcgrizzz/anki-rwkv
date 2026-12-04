#!/usr/bin/env python
"""EX08 fork parity and cost: collect the identity, parity and cost outputs into one JSON (no per-review data).
usage: ex08_fork_summary.py SCRATCH_FORK_DIR OUT.json"""
import filecmp
import json
import statistics as st
import sys
from pathlib import Path

S, out = Path(sys.argv[1]), Path(sys.argv[2])
res = {"identity_step_zero": {}, "parity_fixture_random_nonzero": {}, "parity_trained": {}, "cost": {}}
# step-zero identity: pristine next-family build vs branch (no adapter, AF / AT with fc2 = 0), replay outputs bitwise
for u in (9793, 9394):
    for c in ("none", "af0", "at0"):
        res["identity_step_zero"][f"{u} {c}"] = {
            f: filecmp.cmp(S / "id" / f"{u}-pristine" / f, S / "id" / f"{u}-{c}" / f, shallow=False)
            for f in ("live-cache.bin", "bulk.bin", "bulk-cache.bin")}
ident = S / "identity-live.json"
if ident.exists():
    for k, v in json.loads(ident.read_text()).items():
        if k.startswith("_"):
            res["identity_step_zero"]["live_note"] = v
        else:
            res["identity_step_zero"][k]["live.bin"] = v
fx = {}
for name in ("vec-af0", "vec-at0"):
    a = json.loads((S / "vec-none" / "vectors.json").read_text())["rows"]
    b = json.loads((S / name / "vectors.json").read_text())["rows"]
    fx[name] = a == b
res["identity_step_zero"]["fixture_rows_equal_to_no_adapter"] = fx
for f in sorted((S / "ref").glob("*.json")):
    res["parity_fixture_random_nonzero"][f.stem] = json.loads(f.read_text())
for f in sorted((S / "parity").glob("*.json")):
    res["parity_trained"][f.stem] = json.loads(f.read_text())
runs = {}
for d in sorted((S / "cost").glob("*")):
    m = d / "measure.json"
    if not m.exists():
        continue
    u, c, _ = d.name.split("-")
    runs.setdefault((u, c), []).append(json.loads(m.read_text()))
for (u, c), ms in sorted(runs.items()):
    res["cost"][f"{u} {c}"] = {
        "runs": len(ms), "rows": ms[0]["rows"], "adapter_taps": ms[0]["adapter_taps"],
        "show_time_query_median_us": st.median(m["live_show_time_query"]["median_us"] for m in ms),
        "show_time_query_mean_us": st.median(m["live_show_time_query"]["mean_us"] for m in ms),
        "answer_median_us": st.median(m["live_answer"]["median_us"] for m in ms),
        "answer_mean_us": st.median(m["live_answer"]["mean_us"] for m in ms),
        "bulk_rebuild_seconds": st.median(m["bulk_rebuild_seconds"] for m in ms),
        "per_run_query_median_us": [round(m["live_show_time_query"]["median_us"], 1) for m in ms],
        "curve_bytes_per_card": ms[0]["bulk_curve_bytes_per_card"],
        "runtime_cache_blob_bytes": ms[0]["bulk_runtime_cache_blob_bytes"],
        "feature_state_bytes": ms[0]["bulk_feature_state_bytes"]}
out.write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res["cost"], indent=1))
