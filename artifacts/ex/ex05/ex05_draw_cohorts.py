#!/usr/bin/env python
"""EX05: draw the Big selection (S) and confirmation (C) cohorts from the audit's eligible users.
Reads user ids and review counts only (no scores, dumps or results).

Eligible (design.md "Cohorts"): split users with id < 5000 (never trained on by Big, which used dataset users 5000-9999),
not in final_test_users (sealed), not validation users (the whole 732 pool was used upstream), not in any EX01-EX04 list
(ex05_cohort_audit.py), and with at most 650,000 reviews (EX01's held-out cap).
Draw: sort by (review count, id); 10 strata of equal size; within each stratum shuffle with random.Random(5 * 1000 + stratum)
and take the first round(n_stratum * 500 / N) as S and the next round(n_stratum * 765 / N) as C, then trim or fill from
the largest strata, in stratum order, to exactly 500 and 765.
usage: python ex05_draw_cohorts.py --out-dir D
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ex05_cohort_audit import EX, SPLIT, ids   # noqa: E402

CAP, NS, NC, SEED = 650_000, 500, 765, 5


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out-dir", required=True); a = ap.parse_args()
    split = json.loads(SPLIT.read_text())
    counts = {int(k): v for k, v in split["review_counts"].items()}
    examined = set().union(*(ids(p) for p in EX.values()))
    pool = (set(split["train_users"]) | set(split["validation_users"])) - set(split["final_test_users"])
    elig = sorted((u for u in pool if u < 5000 and u not in set(split["validation_users"]) and u not in examined
                   and counts[u] <= CAP), key=lambda u: (counts[u], u))
    n = len(elig)
    strata = [elig[i * n // 10:(i + 1) * n // 10] for i in range(10)]
    S, C = [], []
    for i, st in enumerate(strata):
        st = list(st); random.Random(SEED * 1000 + i).shuffle(st)
        s = round(len(st) * NS / n); c = round(len(st) * NC / n)
        S.append(st[:s]); C.append(st[s:s + c]); strata[i] = st[s + c:]
    for target, part in ((NS, S), (NC, C)):
        order = sorted(range(10), key=lambda i: -len(strata[i]))
        while sum(map(len, part)) > target:
            i = max(range(10), key=lambda i: len(part[i])); part[i].pop()
        k = 0
        while sum(map(len, part)) < target:
            i = order[k % 10]; part[i].append(strata[i].pop()); k += 1
    S = sorted(u for p in S for u in p); C = sorted(u for p in C for u in p)
    assert len(S) == NS and len(C) == NC and not set(S) & set(C) and not (set(S) | set(C)) & examined
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for name, us in (("users-select-big.json", S), ("users-confirm-big.json", C)):
        doc = {"note": "EX05 fresh Big cohort (public benchmark user ids). Drawn by ex05_draw_cohorts.py from user ids and "
                       "review counts only, before any EX05 result.",
               "rule": __doc__.split("usage:")[0].strip(), "split": str(SPLIT),
               "split_sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest(), "eligible": n,
               "users_count": len(us), "reviews_total": sum(counts[u] for u in us), "users": us}
        (out / name).write_text(json.dumps(doc, indent=1) + "\n")
        print(name, len(us), sum(counts[u] for u in us), hashlib.sha256((out / name).read_bytes()).hexdigest())
    print("eligible", n)


if __name__ == "__main__":
    main()
