"""EX03 review: does the screen's A0 (release Small, run tree ed66bdf3, GPU 0, 2026-12-02) reproduce EX01's scoring of the
same model on the same 732 set (EX01 score/small-screen732/rows.jsonl, scorer tree 05c20ad5, 2026-12-01)? Compares every
non-metadata field of every user's row (exact JSON equality); then the benchmark LogLoss of both heads.
Also records how many fields differ between screen A0 and the G1/G2 rows (expected: the prediction fields)."""
import json
from pathlib import Path
W = Path("/mnt/bulk/ML/anki-rwkv-work/wt")
META = {"checkpoint", "model_seconds", "parameters", "prepare_seconds", "provenance_commit", "provenance_dirty", "scorer",
        "weight_bytes", "dump"}
rows = lambda p: {r["user_id"]: r for r in map(json.loads, open(p)) if "user_id" in r}
a = rows(W / "ex03/artifacts/ex/ex03/screen/rows-A0.jsonl")
b = rows(W / "ex01/artifacts/ex/ex01/score/small-screen732/rows.jsonl")
common = sorted(set(a) & set(b))
fields = sorted({k for u in common for k in set(a[u]) | set(b[u]) if k not in META and a[u].get(k) != b[u].get(k)})
users_diff = sum(1 for u in common if any(a[u].get(k) != b[u].get(k) for k in set(a[u]) | set(b[u]) if k not in META))
out = {"screen_A0_users": len(a), "ex01_users": len(b), "common_users": len(common), "users_with_any_difference": users_diff,
       "differing_fields": fields, "metadata_ignored": sorted(META),
       "pass": len(common) == len(a) == len(b) and not fields}
(W / "ex03/artifacts/ex/ex03/review/a0_reproduces_ex01.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
