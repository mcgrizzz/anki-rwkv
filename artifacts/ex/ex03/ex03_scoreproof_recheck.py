"""EX03 review: re-compare the scoring-path proof rows now on disk (checks/score-proofs/rows-*.jsonl, written 21:30-21:31
by the run after commit ba8b5817) with the same rule as summary.json (every field except metadata equal to stock).
Writes checks/score-proofs/recheck.json; summary.json (21:27) was computed from the previous rows of the same files."""
import json
from pathlib import Path
O = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex03/artifacts/ex/ex03/checks/score-proofs")
META = {"checkpoint", "model_seconds", "parameters", "prepare_seconds", "provenance_commit", "provenance_dirty", "scorer", "weight_bytes"}
rows = lambda n: {r["user_id"]: r for r in map(json.loads, open(O / f"rows-{n}.jsonl"))}
stock = rows("stock")
res = {"rule": "every field except " + ", ".join(sorted(META)) + " equal to the stock scorer's row (exact JSON equality)",
       "files_mtime_utc": {n: __import__("datetime").datetime.utcfromtimestamp((O / f"rows-{n}.jsonl").stat().st_mtime).isoformat()
                            for n in ("stock", "off", "G1", "G2")}}
for n in ("off", "G1", "G2"):
    other = rows(n)
    diff = sorted({k for u in stock for k in set(stock[u]) | set(other.get(u, {})) if k not in META and stock[u].get(k) != other.get(u, {}).get(k)})
    res[n] = {"users": len(other), "same_users": sorted(other) == sorted(stock), "differing_fields": diff,
              "pass": sorted(other) == sorted(stock) and not diff}
res["ALL PASS"] = all(res[n]["pass"] for n in ("off", "G1", "G2"))
(O / "recheck.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps(res, indent=1))
