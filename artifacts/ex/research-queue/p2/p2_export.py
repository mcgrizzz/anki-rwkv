#!/usr/bin/env python
"""Prompt 2 Step 2: write the SM11 replay format (scripts/sm11_replay_export.py layout, read by
scripts/expertium_options.ReplayTargets) from p2_teacher.py's fp32 SM188 outputs, as Rao-Blackwell targets:

  row review_th - 1, column 0 "curve_logit" = logit(clamp(1 - p4[Again], 1e-5, 1 - 1e-5)) of THAT review's SM188 instant
  query prediction (not the teacher's curve); columns 1-4 = SM188's 4-way rating probabilities of that review.

ReplayTargets looks every labelled row up by its label_review_th. A curve (update) row of card c at review k is labelled
by c's next review k+1, so it reads p_imm_SM188 of k+1: exactly the brief's alignment. A query row reads its own review.
Rows without a teacher query prediction stay NaN (ReplayTargets fails loudly if a labelled row hits one).
Temperature T (Step 1: 1.0) divides log p4 before renormalising.
usage: p2_export.py --teacher-out DIR --teacher-ckpt PTH --data DATA --out DIR [--T 1.0]
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ("teacher-out", "teacher-ckpt", "data", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--T", type=float, default=1.0)
    a = ap.parse_args()
    import pandas as pd
    out = Path(a.out); (out / "users").mkdir(parents=True, exist_ok=True)
    tsha = sha256(a.teacher_ckpt)
    manifest = {"format": 1, "kind": "sm11-full-history-replay", "teacher": str(Path(a.teacher_ckpt).resolve()),
                "teacher_sha256": tsha,
                "teacher_precision": "float32 weights, float32 state (p2_teacher.py: the scorer's compress_quant fork path)",
                "dataset_path": str(Path(a.data).resolve()), "dataset_revision": None,
                "layout": {"file": "users/<user>.npz", "array": "targets", "dtype": "float16",
                           "columns": ["curve_logit", "p_again", "p_hard", "p_good", "p_easy"], "row": "review_th - 1",
                           "missing": "NaN", "curve_clamp": 1e-5},
                "deleted_cards": "neighbour", "inputs": "e2s-query",
                "p2": {"curve_logit_column": "logit(p_imm) of the same review's SM188 instant query (Rao-Blackwell target), "
                                             "not the teacher's curve", "temperature": a.T}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    stats = {"users": 0, "rows": 0, "targets": 0}
    for f in sorted(Path(a.teacher_out).glob("*.npz")):
        user = int(f.stem)
        t = np.load(f)
        n = len(pd.read_parquet(Path(a.data) / "revlogs" / f"user_id={user}", columns=["rating"]))
        p4 = t["q_p4"].astype(np.float64)
        if a.T != 1.0:
            lp = np.log(np.clip(p4, 1e-12, 1)) / a.T
            p4 = np.exp(lp - lp.max(1, keepdims=True)); p4 /= p4.sum(1, keepdims=True)
        p = np.clip(1 - p4[:, 0], 1e-5, 1 - 1e-5)
        table = np.full((n, 5), np.nan, dtype=np.float16)
        idx = t["q_th"] - 1
        if idx.min() < 0 or idx.max() >= n:
            raise SystemExit(f"user {user}: review_th outside 1..{n}")
        table[idx, 0] = (np.log(p) - np.log1p(-p)).astype(np.float16)
        table[idx, 1:] = p4.astype(np.float16)
        meta = {"user_id": user, "reviews": n, "curve_targets": int(len(idx)), "rating_targets": int(len(idx)),
                "teacher_sha256": tsha, "p2": True}
        tmp = out / "users" / f"{user}.npz.tmp"
        with open(tmp, "wb") as fh:
            np.savez(fh, targets=table, meta=np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8))
        os.replace(tmp, out / "users" / f"{user}.npz")
        stats["users"] += 1; stats["rows"] += n; stats["targets"] += int(len(idx))
    (out / "export-stats.json").write_text(json.dumps(stats) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
