"""EX01 check 2: scorer rows with the dump option off vs on must be identical in every field except wall times and
provenance (timing and the commit/dirty flags of the process). usage: ex01_check_rows.py --a off.jsonl --b on.jsonl [--out f]"""
import argparse
import json
from pathlib import Path

SKIP = {"prepare_seconds", "model_seconds", "provenance_commit", "provenance_dirty", "seconds", "wall_seconds"}


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        rows[(r.get("user_id"), r.get("label"))] = r
    return rows


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in SKIP}
    if isinstance(o, list):
        return [strip(v) for v in o]
    return o


ap = argparse.ArgumentParser(); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--out")
a = ap.parse_args()
A, B = load(a.a), load(a.b)
diffs = [str(k) for k in sorted(set(A) | set(B), key=str) if strip(A.get(k)) != strip(B.get(k))]
out = {"check": "EX01 check 2: rows identical with EX01_DUMP_CURVE off vs on (all fields but timing/provenance)",
       "rows_a": len(A), "rows_b": len(B), "differing": diffs, "skipped_fields": sorted(SKIP), "pass": bool(A) and not diffs and set(A) == set(B)}
print(json.dumps(out))
if a.out:
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
raise SystemExit(0 if out["pass"] else 1)
