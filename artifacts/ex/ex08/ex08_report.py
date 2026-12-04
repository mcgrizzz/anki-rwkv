#!/usr/bin/env python
"""EX08 screen read-out (design.md section 7). Exit 0 = decided, 2 = pending.

Statistic = SM195's (sm195_report.py, branch sm195; rows_of / finite / boot / compare copied verbatim): per head,
% = 100 x (sum over rule users of LogLoss x reviews of the arm / the same of the comparator - 1), benchmark rows,
paired user bootstrap 2,000 draws default_rng(0), 95% percentile CI. Rule users: a finite row for both models on both
heads and equal instant benchmark sizes.

usage: ex08_report.py --rows DIR --dumps DIR --data REVLOG_DATA --committed SM195_ROWS --out-dir DIR
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"
HEADS = {"instant": "instant", "curve": "ahead"}
BAR = 0.05
MIN_USERS = 720
ARMS = {"C1": "c1", "AF": "af", "AT": "at"}


# ---- SM195 sm195_report.py, verbatim ----
def rows_of(path):
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        if "benchmark" in r:
            out.setdefault(r["label"].split("@")[0], {})[r["user_id"]] = r
    return out


def ll_n(r, head):
    b = r["benchmark"][HEADS[head]]
    return b["LogLoss"], b["size"]


def finite(r):
    return all(ll_n(r, h)[0] is not None and math.isfinite(ll_n(r, h)[0]) and ll_n(r, h)[1] > 0 for h in HEADS)


def boot(a_sum, c_sum):
    a_sum, c_sum = np.asarray(a_sum, float), np.asarray(c_sum, float)
    point = 100 * (a_sum.sum() / c_sum.sum() - 1)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a_sum), size=(2000, len(a_sum)))
    d = 100 * (a_sum[idx].sum(1) / c_sum[idx].sum(1) - 1)
    return {"pct": round(float(point), 4), "ci": [round(float(np.percentile(d, 2.5)), 4),
                                                   round(float(np.percentile(d, 97.5)), 4)]}


def compare(A, C, need):
    users = sorted(u for u in set(A) & set(C) if finite(A[u]) and finite(C[u])
                   and ll_n(A[u], "instant")[1] == ll_n(C[u], "instant")[1])
    nonfinite = sorted(u for u in set(A) | set(C) if (u in A and not finite(A[u])) or (u in C and not finite(C[u])))
    out = {"rule_users": len(users), "nonfinite_users": nonfinite, "pending": len(users) < need or bool(nonfinite)}
    if not users:
        return out, users
    for head in HEADS:
        a = [ll_n(A[u], head)[0] * ll_n(A[u], head)[1] for u in users]
        c = [ll_n(C[u], head)[0] * ll_n(C[u], head)[1] for u in users]
        n = sum(ll_n(A[u], head)[1] for u in users)
        h = boot(a, c)
        h["arm_logloss"], h["comparator_logloss"] = round(sum(a) / n, 6), round(sum(c) / n, 6)
        h["users_better"] = int(sum(1 for x, y in zip(a, c) if x < y))
        out[head] = h
    return out, users
# ---- end of SM195's code ----


def rules(cmp_ref, cmp_f6):
    def passes(c):
        return c["curve"]["pct"] <= -BAR and c["curve"]["ci"][1] < 0
    curve = passes(cmp_ref) and passes(cmp_f6)
    guard = cmp_ref["instant"]["ci"][1] <= BAR and cmp_f6["instant"]["ci"][1] <= BAR
    return {"curve_passes": curve, "instant_guard_holds": guard, "passes_screen": curve and guard}


def slices(dumps, data, tag_a, tag_c, users):
    """Report only: curve Delta% by slice from the REF dumps (--dump-scope all): elapsed (revlog elapsed_seconds of the
    labelled review), post-lapse (the card's previous rating was Again), card answer count before the review."""
    import pandas as pd
    names = ["elapsed < 1 h", "same day (1-24 h)", "1-7 d", "7-30 d", "> 30 d", "post-lapse", "other",
             "answers 1-3", "answers 4-16", "answers 17-127", "answers 128+"]
    sums = {n: [[], []] for n in names}
    used = 0
    for u in users:
        fa = Path(dumps) / f"{u}_{tag_a}_{REF}.npz".replace("/", "_")
        fc = Path(dumps) / f"{u}_{tag_c}_{REF}.npz".replace("/", "_")
        fa, fc = Path(dumps) / f"{u}_{tag_a}_{REF}.npz", Path(dumps) / f"{u}_{tag_c}_{REF}.npz"
        if not (fa.exists() and fc.exists()):
            continue
        da, dc = np.load(fa), np.load(fc)
        if not np.array_equal(da["ahead_th"], dc["ahead_th"]) or not len(da["ahead_th"]):
            continue
        rev = pd.read_parquet(Path(data) / "revlogs" / f"user_id={u}", columns=["card_id", "rating", "elapsed_seconds"])
        cid, rat, el = rev["card_id"].to_numpy(), rev["rating"].to_numpy(), rev["elapsed_seconds"].to_numpy()
        prev_rating = pd.Series(rat).groupby(cid).shift(1).to_numpy()
        count = pd.Series(np.ones(len(cid))).groupby(cid).cumcount().to_numpy()
        th = da["ahead_th"]
        y = (rat[th - 1] > 1).astype(float)
        pa, pc = np.clip(da["ahead_p"], 1e-5, 1 - 1e-5), np.clip(dc["ahead_p"], 1e-5, 1 - 1e-5)
        la = -(y * np.log(pa) + (1 - y) * np.log(1 - pa))
        lc = -(y * np.log(pc) + (1 - y) * np.log(1 - pc))
        e, lapse, k = el[th - 1], prev_rating[th - 1] == 1, count[th - 1]
        masks = {"elapsed < 1 h": e < 3600, "same day (1-24 h)": (e >= 3600) & (e < 86400),
                 "1-7 d": (e >= 86400) & (e < 7 * 86400), "7-30 d": (e >= 7 * 86400) & (e < 30 * 86400),
                 "> 30 d": e >= 30 * 86400, "post-lapse": lapse, "other": ~lapse,
                 "answers 1-3": (k >= 1) & (k <= 3), "answers 4-16": (k >= 4) & (k <= 16),
                 "answers 17-127": (k >= 17) & (k <= 127), "answers 128+": k >= 128}
        for n, m in masks.items():
            sums[n][0].append(float(la[m].sum())); sums[n][1].append(float(lc[m].sum()))
        used += 1
    out = {"users": used}
    for n, (a, c) in sums.items():
        if a and sum(c) > 0:
            out[n] = boot(a, c)
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("rows", "dumps", "data", "committed", "out-dir"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    R = Path(a.rows)
    rows = {}
    for f in sorted(R.glob("rows-*.jsonl")):
        for tag, d in rows_of(f).items():
            rows.setdefault(tag, {}).update(d)
    lab = lambda arm, v: f"{ARMS[arm]}/{v}"
    res = {"bar_pct": BAR, "formats": {"REF": REF, "F6": F6}, "comparisons": {}}
    pending = False
    users_ref = {}
    for x, y in (("AF", "C1"), ("AT", "C1"), ("AT", "AF")):
        for fmt, v in (("REF", REF), ("F6", F6)):
            c, us = compare(rows.get(lab(x, v), {}), rows.get(lab(y, v), {}), MIN_USERS)
            res["comparisons"][f"{x} vs {y} @ {fmt}"] = c
            pending |= c["pending"]
            if fmt == "REF":
                users_ref[(x, y)] = us
    if pending:
        res["status"] = "pending"
    else:
        C = res["comparisons"]
        res["rules"] = {x: rules(C[f"{x} vs C1 @ REF"], C[f"{x} vs C1 @ F6"]) for x in ("AF", "AT")}
        pair_ref, pair_f6 = C["AT vs AF @ REF"]["curve"], C["AT vs AF @ F6"]["curve"]
        inter = (res["rules"]["AT"]["passes_screen"] and pair_ref["pct"] <= -BAR and pair_ref["ci"][1] < 0
                 and pair_f6["ci"][1] < 0)
        res["intermediate_access_supported"] = inter
        af, at = res["rules"]["AF"]["passes_screen"], res["rules"]["AT"]["passes_screen"]
        res["arm_to_pursue"] = ("AT" if inter else "AF") if (af and at) else "AF" if af else "AT" if at else None
        res["status"] = "decided"
    # report only: against the base (SM195's committed th-ctl rows) and slices
    base = rows_of(Path(a.committed))
    res["vs_base_committed"] = {}
    for x in ARMS:
        for fmt, v in (("REF", REF), ("F6", F6)):
            c, _ = compare(rows.get(lab(x, v), {}), base.get(f"th-ctl/{v}", {}), MIN_USERS)
            res["vs_base_committed"][f"{x} vs SM195 th-ctl @ {fmt}"] = c
    res["slices_ref"] = {f"{x} vs {y}": slices(a.dumps, a.data, lab(x, REF).replace("/", "_"),
                                                lab(y, REF).replace("/", "_"), users_ref.get((x, y), []))
                         for x, y in (("AF", "C1"), ("AT", "C1"), ("AT", "AF"))}
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "ex08-screen.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res.get(k) for k in ("status", "rules", "intermediate_access_supported", "arm_to_pursue")},
                     indent=1))
    raise SystemExit(0 if res["status"] == "decided" else 2)


if __name__ == "__main__":
    main()
