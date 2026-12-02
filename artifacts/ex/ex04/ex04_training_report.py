#!/usr/bin/env python
"""EX04 training report (design "Matched zero-gate control" and "Reported regardless of outcome"), CPU only.

For each configuration run R and the zero-gate control Z (peak lr 0; same batches; dropout off, so no seed dependence):
  - alignment: R's and Z's updates have the same (user, offset, reviews) at every step;
  - data loss of R at update u = logged loss - the L2 term logged by the runner hook for that update (ex04-gates.jsonl);
    Z's logged loss is the zero-gate (A0) training loss of the same batch, Z carrying its own state;
  - paired difference R - Z per update: mean overall and by tenth of the run, relative to Z (%), with a paired user
    bootstrap (2,000, seed 0) of the overall relative difference;
  - gate values at every tenth, lr at each tenth, gradient-norm quantiles and clipping counts (norm > 0.5);
  - P5: Z's update 1 loss equals every run's update 1 loss bitwise (all start from zero gates), Z's gates are exactly 0
    at every update and in its final master; every final master's non-gate tensors equal the release master bitwise.
usage: python ex04_training_report.py --out J
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

W = Path("/mnt/bulk/ML/anki-rwkv-work")
SM = W / "wt/ex04-run/artifacts/small-model"
REL = W / "weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth"
TRACK = "E89-F65e-F77a"
Z = "ex04-g1-lr0-lam0"
STREAMS = ["card", "deck", "note", "preset", "user"]


def load(folder):
    case = SM / folder / "expertium" / TRACK
    upd = [json.loads(l) for l in open(case / "updates.jsonl")]
    gates = [json.loads(l) for l in open(SM / folder / "ex04-gates.jsonl")]
    extra = len(gates) - len(upd)   # a discarded primer forward, if the trainer runs one through CatchUp.loss, comes first
    if 0 < extra <= 2:
        gates = gates[extra:]
    if len(gates) != len(upd) or any((g["user"], g["offset"]) != (u["user_id"], u["offset"]) for g, u in zip(gates, upd)):
        raise SystemExit(f"{folder}: ex04-gates.jsonl does not align with updates.jsonl")
    return upd, gates


def frozen(folder):
    rel = torch.load(REL, map_location="cpu", weights_only=True)
    fin = torch.load(SM / folder / "expertium" / TRACK / "master.pth", map_location="cpu", weights_only=True)
    other = {k: v for k, v in fin.items() if "ex03_gate" not in k}
    changed = sorted(k for k in other if k not in rel or not torch.equal(other[k].to(rel[k].dtype), rel[k]))
    return {"tensors": len(other), "changed_or_extra": changed, "missing": sorted(set(rel) - set(other)),
            "pass": not changed and set(rel) == set(other)}, fin["ex03_gate_c"].float().tolist()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    folders = sorted(p.name for p in SM.glob("ex04-g1-lr*-lam*"))
    zu, zg = load(Z)
    zfin = frozen(Z)
    out = {"method": __doc__.split("usage:")[0], "Z": {
        "updates": len(zu), "gates_exactly_zero_every_update": all(all(v == 0.0 for v in g["c"]) for g in zg),
        "final_master_gates": zfin[1], "final_gates_exactly_zero": all(v == 0.0 for v in zfin[1]),
        "frozen_backbone": zfin[0]}, "runs": {}}
    z = np.array([u["loss"] for u in zu]); users = [u["user_id"] for u in zu]
    uniq = sorted(set(users)); ui = np.array([uniq.index(x) for x in users])
    idx = np.random.default_rng(0).integers(0, len(uniq), size=(2000, len(uniq)))
    for f in folders:
        if f == Z:
            continue
        ru, rg = load(f)
        if [(u["user_id"], u["offset"], u["reviews"]) for u in ru] != [(u["user_id"], u["offset"], u["reviews"]) for u in zu]:
            raise SystemExit(f"{f}: updates do not align with Z")
        logged = np.array([u["loss"] for u in ru]); l2 = np.array([g["l2_term"] for g in rg])
        data = logged - l2
        d = data - z
        tenths = np.array_split(np.arange(len(d)), 10)
        du = np.bincount(ui, weights=d, minlength=len(uniq)); zu_sum = np.bincount(ui, weights=z, minlength=len(uniq))
        bs = 100 * du[idx].sum(1) / zu_sum[idx].sum(1)
        g = np.array([u["gradient_norm"] for u in ru]); lr = np.array([u["lr"] for u in ru])
        c = np.array([x["c"] for x in rg])
        fz = frozen(f)
        out["runs"][f] = {
            "updates": len(ru),
            "update1_loss_equals_Z_bitwise": ru[0]["loss"] == zu[0]["loss"],
            "data_loss_minus_Z_mean": float(d.mean()),
            "data_loss_minus_Z_pct_of_Z": [float(100 * d.sum() / z.sum())] + [float(x) for x in np.percentile(bs, [2.5, 97.5])],
            "data_loss_minus_Z_pct_by_tenth": [round(float(100 * d[i].sum() / z[i].sum()), 5) for i in tenths],
            "updates_with_data_loss_below_Z_share": float((d < 0).mean()),
            "l2_term_mean": float(l2.mean()),
            "lr_share_of_peak_by_tenth_end": [round(float(lr[i[-1]] / lr.max()), 4) for i in tenths] if lr.max() > 0 else None,
            "gates_by_tenth_end": [dict(zip(STREAMS, [round(float(v), 6) for v in c[i[-1]]])) for i in tenths],
            "final_master_gates": dict(zip(STREAMS, [round(v, 6) for v in fz[1]])),
            "gradient_norm_quantiles_0_50_90_99_100": [float(x) for x in np.percentile(g, [0, 50, 90, 99, 100])],
            "updates_clipped_norm_gt_0.5": int((g > 0.5).sum()),
            "nonfinite_loss": int((~np.isfinite(logged)).sum()),
            "frozen_backbone": fz[0]}
    out["P5_pass"] = (out["Z"]["gates_exactly_zero_every_update"] and out["Z"]["final_gates_exactly_zero"]
                      and out["Z"]["frozen_backbone"]["pass"]
                      and all(r["update1_loss_equals_Z_bitwise"] and r["frozen_backbone"]["pass"] for r in out["runs"].values()))
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"P5_pass": out["P5_pass"], **{f: (r["data_loss_minus_Z_pct_of_Z"], r["final_master_gates"])
                                                       for f, r in out["runs"].items()}}, indent=1))


if __name__ == "__main__":
    main()
