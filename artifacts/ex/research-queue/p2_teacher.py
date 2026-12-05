#!/usr/bin/env python
"""Prompt 2 teacher pass: per labelled query row (instant) and per labelled update row (curve), the fp32 predictions of
a Big fork checkpoint, using the scorer's own batch builder (LeakBatches: show-time e2s-query inputs, deleted cards
neighbour, seed 2025 + user) and the scorer's own model loader (compress_quant.load_model, reference WKV on, as
small_model_heldout.make_model does for fork models) and forward (model.get_loss). No label DB is needed: the batch
carries its labels. Run inside the scorer tree with SM179_INPUTS=session, SM179_TIME_DATA, RWKV_MAIN_CHECKOUT,
RWKV_SPLIT_JSON set (as the scorer runs).

Per user it writes <out>/<user>.npz:
  q_th  (int64)   review_th of each labelled query row (last occurrence, as the scorer's collect_arrays)
  q_p4  (float32) the 4-way rating probabilities [Again, Hard, Good, Easy] at that row (p_imm_all)
  q_rating (int8) the label rating (1..4)
  c_th  (int64)   review_th of each labelled update (curve) row = the labelled NEXT review of the card
  c_p   (float32) the curve probability at that row (p_curve, residual included)
usage: p2_teacher.py --ckpt PTH --users JSON --out DIR [--device cuda]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch


def last_by_key(keys, values):
    order = np.argsort(keys, kind="stable")
    sk = keys[order]
    last = np.ones(len(sk), dtype=bool)
    last[:-1] = sk[1:] != sk[:-1]
    return sk[last], values[order][last]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--users", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    sys.path.insert(0, ".")
    from scripts import compress_quant as cq
    from scripts import compress_common as cc
    from scripts.compress_score_heldout import first
    from scripts.small_model_heldout import LeakBatches
    run = cc.run_info()                         # as small_model_heldout.main
    counts = run["review_counts"]
    users = json.loads(Path(a.users).read_text())
    users = users["users"] if isinstance(users, dict) else users
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    todo = [u for u in users if not (out / f"{u}.npz").exists()]
    if a.device != "cpu":                       # as small_model_heldout.main: the CUDA WKV kernels and their self-test
        from scripts import compress_wkv_cuda, small_model_wkv
        compress_wkv_cuda.register_cuda()
        errors = {**{f"fork/bits{b}": e for b, e in compress_wkv_cuda.self_test().items()}, **small_model_wkv.self_test()}
        print(f"[teacher] CUDA WKV self-test {errors}", flush=True)
    base = {k: v.float() for k, v in torch.load(a.ckpt, map_location="cpu", weights_only=True).items()}
    model = cq.load_model(state=base, reference_wkv=a.device == "cpu")
    for module in model.rwkv_modules:          # as small_model_heldout.make_model for fork models
        for block in module.blocks:
            block.time_mixer.use_reference_wkv = True
    model = model.to(a.device).eval()
    ds = LeakBatches(todo, cc.data_path(run), counts, "neighbour", 0, "e2s-query")
    loader = torch.utils.data.DataLoader(ds, batch_size=1, num_workers=a.workers, collate_fn=first,
                                         prefetch_factor=1 if a.workers else None)
    t0 = time.time(); done = 0
    for user, batch, error, _ in loader:
        if batch is None:
            print(f"[teacher] user {user} ERROR {error}", flush=True); continue
        with torch.no_grad():
            stats = model.get_loss(batch.to(a.device))
        hl = stats.has_label.bool().reshape(-1).cpu().numpy(); iq = stats.is_query.bool().reshape(-1).cpu().numpy()
        th = stats.label_review_th.reshape(-1).cpu().numpy().astype(np.int64)
        p4 = stats.p_imm_all.float().reshape(-1, 4).cpu().numpy()
        pc = stats.p_curve.float().reshape(-1).cpu().numpy()
        rt = stats.label_rating.reshape(-1).cpu().numpy()
        qi = np.flatnonzero(hl & iq); ci = np.flatnonzero(hl & ~iq)
        q_th, q_p4 = last_by_key(th[qi], p4[qi]); _, q_rt = last_by_key(th[qi], rt[qi])
        c_th, c_p = last_by_key(th[ci], pc[ci])
        np.savez(out / f"{user}.npz", q_th=q_th, q_p4=q_p4.astype(np.float32), q_rating=(q_rt + 1).astype(np.int8),
                 c_th=c_th, c_p=c_p.astype(np.float32))
        done += 1
        if done % 25 == 0:
            print(f"[teacher] {done}/{len(todo)} users {time.time() - t0:.0f}s", flush=True)
    print(f"[teacher] done {done}/{len(todo)} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
