#!/usr/bin/env python
"""EX05 cohort audit (CPU, reads user lists only; no scores or results are read).

Counts, for the release Small / Tiny / Big two-head models, which users of the 8k split are
  - sealed (final_test_users),
  - training users of the model (per the pool rules in scripts/eval_pools.py and the EX01 design),
  - already examined by an EX experiment or by a recorded upstream decision set,
and what remains eligible as an untouched evaluation cohort.
usage: python ex05_cohort_audit.py --out J
"""
import argparse
import json
import sys
from pathlib import Path

W = Path("/mnt/bulk/ML/anki-rwkv-work")
TREE = W / "wt/ex04-run"
sys.path.insert(0, str(TREE))
SPLIT = W / "anki-rwkv/artifacts/full-run/run-8k-20261013/run.json"
EX = {
    "ex01_screen_732": W / "wt/ex01/artifacts/ex/ex01/eval-users-732-fit.json",
    "ex01_heldout_small_tiny_765": W / "wt/ex01/artifacts/ex/ex01/users-heldout-small-tiny.json",
    "ex01_heldout_big_765": W / "wt/ex01/artifacts/ex/ex01/users-heldout-big.json",
    "ex01_check_small": W / "wt/ex01/artifacts/ex/ex01/users-check-small.json",
    "ex01_check_tiny": W / "wt/ex01/artifacts/ex/ex01/users-check-tiny.json",
    "ex01_check_big": W / "wt/ex01/artifacts/ex/ex01/users-check-big.json",
    "ex01_gpuval_long_small": W / "wt/ex01/artifacts/ex/ex01/users-gpuval-long-small.json",
    "ex01_gpuval_long_big": W / "wt/ex01/artifacts/ex/ex01/users-gpuval-long-big.json",
    "ex02_pilot_200": W / "wt/ex02/artifacts/ex/ex02/users-pilot.json",
    "ex03_val_100": W / "wt/ex03/artifacts/ex/ex03/users-val-ex03.json",
}


def ids(path):
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        for k in ("users", "user_ids", "eval_users", "decisive_users"):
            if k in d:
                d = d[k]
                break
    return {int(u["user_id"] if isinstance(u, dict) else u) for u in d}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    split = json.loads(SPLIT.read_text())
    train, val, final = set(split["train_users"]), set(split["validation_users"]), set(split["final_test_users"])
    counts = {int(k): v for k, v in split["review_counts"].items()}
    from scripts.eval_pools import gate_train_users
    gate, rest = gate_train_users(split)
    sets = {k: ids(p) for k, p in EX.items() if p.exists()}
    missing = [k for k, p in EX.items() if not p.exists()]
    examined_any = set().union(*sets.values())
    out = {"split": str(SPLIT), "train": len(train), "validation": len(val), "final_test_sealed": len(final),
           "val_final_overlap": len(val & final), "lists_missing": missing,
           "lists": {k: {"users": len(v), "in_train": len(v & train), "in_val": len(v & val), "in_final": len(v & final),
                         "id_lt_5000": sum(u < 5000 for u in v)} for k, v in sets.items()}}
    # Small / Tiny: trained on the split's train users (final tier); validation is held out from every small model.
    val_ok = val - final
    out["small_tiny"] = {
        "assumed_training_users": "split train_users (8,000; final tier). To verify per release model before use.",
        "validation_not_sealed": len(val_ok),
        "validation_unexamined_by_any_EX_list": len(val_ok - examined_any),
        "validation_unexamined_users": sorted(val_ok - examined_any),
        "their_reviews": {u: counts.get(u) for u in sorted(val_ok - examined_any)},
    }
    # Big: trained on dataset users 5000-10000 (EX01 design; SM187 decision). Candidates: id < 5000, not sealed.
    big_cand = {u for u in (train | val) if u < 5000} - final
    out["big"] = {
        "assumed_training_users": "dataset ids 5000-9999 (EX01 design, D-SM187). To verify against Big's training run before use.",
        "id_lt_5000_not_sealed": len(big_cand),
        "of_which_validation": len(big_cand & val), "of_which_train_gate_tier": len(big_cand & gate),
        "of_which_train_rest": len(big_cand & rest),
        "unexamined_by_any_EX_list": len(big_cand - examined_any),
        "unexamined_gate_tier": len((big_cand - examined_any) & gate),
        "unexamined_rest": len((big_cand - examined_any) & rest),
        "unexamined_reviews_total": sum(counts.get(u, 0) for u in big_cand - examined_any),
    }
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "small_tiny"} | {"small_tiny": {
        k: v for k, v in out["small_tiny"].items() if k not in ("validation_unexamined_users", "their_reviews")}}, indent=1))
    print("small/tiny unexamined validation users:", out["small_tiny"]["their_reviews"])


if __name__ == "__main__":
    main()
