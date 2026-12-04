#!/usr/bin/env python
"""EX08 amendment A2, report only: AF vs C1, AT vs C1, AT vs AF at fp32+lr2.16.4q6x8 (statistic of ex08_report.py).
usage: ex08_appfmt_report.py --rows DIR --out JSON"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex08_report import compare, rows_of, MIN_USERS   # noqa: E402
V = "fp32+lr2.16.4q6x8"
ap = argparse.ArgumentParser(); ap.add_argument("--rows", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = {}
for f in sorted(Path(a.rows).glob("rows-*.jsonl")):
    for tag, d in rows_of(f).items():
        rows.setdefault(tag, {}).update(d)
res = {"format": V, "note": "report only (amendment A2): the app's float32 weights with the shipped low-rank int6 state", "comparisons": {}}
for x, y in (("af", "c1"), ("at", "c1"), ("at", "af")):
    c, _ = compare(rows.get(f"{x}/{V}", {}), rows.get(f"{y}/{V}", {}), MIN_USERS)
    res["comparisons"][f"{x.upper()} vs {y.upper()}"] = c
Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: {h: v.get(h) for h in ("rule_users", "pending", "curve", "instant")} for k, v in res["comparisons"].items()}, indent=1))
