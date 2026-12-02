#!/usr/bin/env python
"""EX03 review check 1, part A: trainer forward vs scorer forward with NON-ZERO gates, matched conditions.

Same method as the release's scripts/check_state_carry_lane1.py "D1", applied to the selected EX03 checkpoints:
  - inputs: the trainer's own batch construction (scripts/gpu_r01_prefetch.training_batches) with the EX03 folder's
    training options (show-time inputs, deleted cards neighbour, one lane = batch_chunks 1), the user's whole history;
  - precision: float32 weights and activations on both sides, CPU eager (RWKV_NO_JIT=1); carried state table float32
    ("precision": "fp32"), not the deploy int8/fp16 of training (that is the intended training regime, not a path
    difference);
  - dropout: off on both sides (eval);
  - starting state: zero at the user's first review on both sides;
  - TRAINER path: CatchUp.loss with the strided one-lane state carry (scripts/state_carry_train.StateCarry, the path
    the trainer runs, gate applied in StateCarry.streams), window by window, every window after the first starting
    from the carried end state of the previous window (W = 2,048 for many boundaries, and the production 32,768);
  - SCORER path: one forward over the user's whole history through model.get_loss (VariantSrsRWKV._interleaved_streams,
    gate applied there), the function the scorer calls (scripts/heldout_fast_metrics.evaluate_with_arrays).
Both sides' predictions are extracted with the scorer's own collect_arrays (per review_th, 'instant' = p_imm on query
rows, 'ahead' = p_curve on curve rows) and compared on every review. Models: A0 (release, no gates), the selected G1
and G2 checkpoints. Pass: max |dp| < 1e-4 on every review for every model (the release D1 tolerance).
Also saves the scorer-path predictions for part B (comparison with the scorer pipeline itself).
usage: python ex03_path_check.py --out DIR [--users 1174,3416,1505] [--windows 2048,32768]
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

W_ROOT = Path("/mnt/bulk/ML/anki-rwkv-work")
RT = W_ROOT / "wt/ex03-run"
SM = RT / "artifacts/small-model"
REL = W_ROOT / "weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth"
MODELS = {"A0": ("", REL),
          "G1": ("G1", SM / "ex03-g1-lr0.0003-lam0.001/expertium/E89-F65e-F77a/master.pth"),
          "G2": ("G2", SM / "ex03-g2-lr0.0003-lam0.001/expertium/E89-F65e-F77a/master.pth")}

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--users", default="1174,3416,1505")
ap.add_argument("--windows", default="2048,32768")
ap.add_argument("--threads", type=int, default=16)
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RT)); os.chdir(RT)
protocol = json.loads((SM / "ex03-g1-lr0.0003-lam0.001/protocol.json").read_text())
os.environ["RWKV_NO_JIT"] = "1"
os.environ["GPU_BATCH1_DATA_PATH"] = protocol["dataset_path"]
os.environ["RWKV_DELETED_CARDS"] = "neighbour"
import numpy as np  # noqa: E402
import torch  # noqa: E402
torch.set_num_threads(args.threads)
from concurrent.futures import ThreadPoolExecutor  # noqa: E402
from expertium.variants import build  # noqa: E402
from scripts.expertium_options import CatchUp  # noqa: E402
from scripts.gpu_r01_prefetch import training_batches  # noqa: E402
from scripts.heldout_fast_metrics import collect_arrays  # noqa: E402

base = json.loads((SM / "ex03-g1-lr0.0003-lam0.001/decay.json").read_text())["options"]
base = {k: v for k, v in base.items() if k not in ("packed_ipc", "distillation")}
counts = json.loads((W_ROOT / "anki-rwkv/artifacts/full-run/run-8k-20261013/run.json").read_text())["review_counts"]
users = [int(u) for u in args.users.split(",")]
rows = {u: {"user_id": u, "available_reviews": counts[str(u)], "train_range": [0, counts[str(u)]],
            "validation_range": [0, counts[str(u)]]} for u in users}
SPEC = {"precision": "fp32", "lanes": "strided"}


def opts(chunk):
    return dict(base, batch_chunks=1, chunk_reviews=chunk, state_carry=dict(SPEC))


def items(row, chunk):
    with ThreadPoolExecutor(max_workers=1) as pool:
        prepared = list(training_batches([row], chunk, base["training_seed"], pool, opts(chunk), None, 2))
    return [(item, item.batch.to(torch.device("cpu"))) for _, item in prepared]


def model_for(name):
    gates, path = MODELS[name]
    if gates:
        os.environ["EX03_GATES"] = gates
    else:
        os.environ.pop("EX03_GATES", None)
    m = build("w64").float()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    assert m.ex03_mode == gates
    return m.eval()


def as_maps(pred):
    return {h: pred.heads[h] for h in ("instant", "ahead")}


def merge(parts):
    out = {}
    for h in ("instant", "ahead"):
        k = np.concatenate([p[h][0] for p in parts]); v = np.concatenate([p[h][1] for p in parts])
        if len(np.unique(k)) != len(k):
            raise RuntimeError(f"{h}: a review_th occurs in two windows")
        o = np.argsort(k); out[h] = (k[o], v[o])
    return out


started = time.perf_counter()
report = {"method": __doc__.split("\n\n")[0], "users": users, "windows": [int(w) for w in args.windows.split(",")],
          "tolerance": 1e-4, "results": []}
for u in users:
    row = rows[u]
    reviews = row["available_reviews"]
    full_batch = items(row, reviews)
    assert len(full_batch) == 1, "the full history must be one window"
    windowed = {w: items(row, w) for w in report["windows"] if w < reviews}
    for name in MODELS:
        model = model_for(name)
        with torch.no_grad():
            full = as_maps(collect_arrays(model.get_loss(full_batch[0][1])))
        np.savez(OUT / f"full_{name}_{u}.npz", **{f"{h}_{x}": full[h][i] for h in full for i, x in enumerate(("th", "p"))})
        for w, its in windowed.items():
            cu = CatchUp(opts(w), {}, [row])
            parts, first_keys, t0 = [], None, time.perf_counter()
            for item, batch in its:
                cu.carry.attach(item, batch, u)
                with torch.no_grad():
                    p = as_maps(collect_arrays(cu.loss(model, batch, 0)))
                parts.append(p)
                if first_keys is None:
                    first_keys = {h: set(p[h][0].tolist()) for h in p}
            carry = merge(parts)
            rec = {"user": u, "reviews": reviews, "model": name, "window": w, "windows": len(its),
                   "seconds": round(time.perf_counter() - t0, 1)}
            for h in ("instant", "ahead"):
                (kf, vf), (kc, vc) = full[h], carry[h]
                same_keys = np.array_equal(kf, kc)
                common, i_f, i_c = np.intersect1d(kf, kc, return_indices=True)
                d = np.abs(vf[i_f] - vc[i_c])
                later = np.array([k not in first_keys[h] for k in common])
                rec[h] = {"reviews": int(len(common)), "same_review_set": bool(same_keys),
                          "max_abs_dp": float(d.max()) if len(d) else None,
                          "max_abs_dp_windows_after_first": float(d[later].max()) if later.any() else None,
                          "mean_abs_dp": float(d.mean()) if len(d) else None}
            rec["pass"] = all(rec[h]["same_review_set"] and rec[h]["max_abs_dp"] is not None and rec[h]["max_abs_dp"] < 1e-4
                              for h in ("instant", "ahead")) and rec["windows"] > 1
            report["results"].append(rec)
            print(json.dumps(rec), flush=True)
        # gate effect agreement: (G - A0) on the scorer path vs on the trainer path is implied by the per-model bounds
report["ALL PASS"] = all(r["pass"] for r in report["results"])
report["seconds"] = round(time.perf_counter() - started, 1)
(OUT / "part-a.json").write_text(json.dumps(report, indent=1) + "\n")
print("ALL PASS" if report["ALL PASS"] else "FAILED")
