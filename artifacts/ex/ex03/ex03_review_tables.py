#!/usr/bin/env python
"""EX03 review package: machine-readable tables from the existing artifacts only (no training, no scoring).

Writes artifacts/ex/ex03/review/*.json:
  provenance.json   hashes of the release / teacher / start checkpoints and user lists; per-run trainer provenance
  checkpoints.json  per run: final gate values, G2 weight norms, gate trajectory over the trainer's snapshots, and a
                    frozen-backbone check (every non-gate tensor of the final master equals the release master bitwise)
  training.json     per run: per-update loss and gradient-norm summaries by tenth of the run, clipping, lr; and paired
                    per-update loss differences between configurations of an arm (same batches, same seeds)
  validation.json   the selection reproduced independently from the validation rows, plus (supplementary, not part of
                    the registered rule) paired user-bootstrap intervals of every configuration vs A0
  gates_extended.json  from the screen gate dumps: per layer step mean, sd, min, max, 0.1/99.9 percentiles, share < 0,
                    share outside [0.9, 1.1], overall and by EX01's slices; plus a G1 dump-vs-checkpoint consistency check
  costs.json        training and scoring times, sizes
usage: python ex03_review_tables.py   (on the server, CPU only)
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

W = Path("/mnt/bulk/ML/anki-rwkv-work")
E = W / "wt/ex03/artifacts/ex/ex03"
RT = W / "wt/ex03-run"
SM = RT / "artifacts/small-model"
TRACK = "E89-F65e-F77a"
OUT = E / "review"
REL = W / "weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head/master.pth"
TEACHER = W / "weights/rwkv-family-2026-11-28/rwkv-big-two-head/rwkv-big-two-head/master.pth"
DATA = W / "anki-rwkv/data/anki-revlogs-10k"
FOLDERS = sorted(p.name for p in SM.glob("ex03-g*-lr*-lam*"))
STREAMS = ["card", "deck", "note", "preset", "user"]
B, SEED = 2000, 0


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def state(p):
    s = torch.load(p, map_location="cpu", weights_only=False)
    for key in ("model", "state_dict", "master"):
        if isinstance(s, dict) and key in s and isinstance(s[key], dict):
            s = s[key]
    return {k: v for k, v in s.items() if torch.is_tensor(v)}


def r6(x):
    return [round(float(v), 6) for v in np.atleast_1d(x)]


def provenance():
    out = {"release_small_master": {"path": str(REL), "sha256": sha(REL)},
           "teacher_big_master": {"path": str(TEACHER), "sha256": sha(TEACHER)},
           "start_masters": {g: sha(SM / "ex03-start" / g / "master.pth") for g in ("G1", "G2")},
           "user_lists": {}, "runs": {}}
    for name in ("users-train-sm171.json", "users-val-ex03.json"):
        u = json.loads((E / name).read_text())
        users = u["users"] if isinstance(u, dict) else u
        out["user_lists"][name] = {"users": len(users), "sha256": sha(E / name)}
    for name, p in (("eval-users-732-fit.json", W / "wt/ex01/artifacts/ex/ex01/eval-users-732-fit.json"),
                    ("users-heldout-small-tiny.json", W / "wt/ex01/artifacts/ex/ex01/users-heldout-small-tiny.json")):
        u = json.loads(p.read_text())
        users = u["users"] if isinstance(u, dict) else u
        out["user_lists"][name] = {"users": len(users), "sha256": sha(p)}
    for f in FOLDERS:
        r = json.loads((SM / f / "expertium" / TRACK / "result.json").read_text())
        d = json.loads((SM / f / "decay.json").read_text())
        out["runs"][f] = {"arm": d["ex03"]["arm"], "peak_lr": d["ex03"]["peak_lr"], "lam": d["ex03"]["lam"],
                          "git_commit": r["provenance"]["git_commit"], "git_dirty": r["provenance"]["git_dirty"],
                          "source_tree_sha256": r["provenance"]["source_tree_sha256"],
                          "implementation_sha256": r["implementation_sha256"],
                          "start_master_sha256": d["start_master_sha256"], "release_master_sha256_recorded": d["release_master_sha256"],
                          "initial_parameter_sha256": r["initial_parameter_sha256"],
                          "trained_parameter_sha256": r["trained_parameter_sha256"],
                          "final_master_sha256": sha(SM / f / "expertium" / TRACK / "master.pth"),
                          "status": r["status"], "updates": r["updates"], "review_presentations": r["review_presentations"],
                          "training_dropout": r.get("training_dropout"), "master_dtype": r.get("master_dtype"),
                          "child_dtype": r["config"].get("DTYPE"), "lr_schedule": r["expertium_catch_up"]["lr_schedule"],
                          "distillation": {k: r["expertium_catch_up"]["distillation"].get(k) for k in
                                           ("alpha", "decay_alpha", "kd_source", "teacher_sha256", "replay_manifest_sha256",
                                            "replay_teacher_precision")},
                          "state_carry": {k: v for k, v in r["expertium_catch_up"]["state_carry"].items() if k != "stats"},
                          "deleted_cards": r["expertium_catch_up"].get("deleted_cards"),
                          "started_utc": r["started_utc"], "training_seconds": round(r["training_seconds"], 1)}
    return out


def checkpoints():
    rel = state(REL)
    out = {}
    for f in FOLDERS:
        run = SM / f / "expertium" / TRACK
        fin = state(run / "master.pth")
        gate_keys = sorted(k for k in fin if "ex03_gate" in k)
        other = [k for k in fin if "ex03_gate" not in k]
        missing = sorted(set(rel) - set(other))
        changed = sorted(k for k in other if k in rel and not torch.equal(fin[k].to(rel[k].dtype), rel[k]))
        extra = sorted(k for k in other if k not in rel)
        c_key = [k for k in gate_keys if k.endswith("ex03_gate_c")][0]
        rec = {"gate_tensors": {k: list(fin[k].shape) for k in gate_keys},
               "frozen_backbone": {"tensors_compared": len(other), "changed_vs_release": changed,
                                   "missing_vs_release": missing, "extra_vs_release": extra,
                                   "pass": not changed and not missing and not extra},
               "final_c": dict(zip(STREAMS, r6(fin[c_key].float().numpy()))),
               "final_multiplier_G1_form_1_plus_c": dict(zip(STREAMS, r6(1 + fin[c_key].float().numpy())))}
        w_key = [k for k in gate_keys if k.endswith("ex03_gate_w")]
        if w_key:
            w = fin[w_key[0]].float().numpy()
            rec["final_w"] = {"l2_norm": dict(zip(STREAMS, r6(np.linalg.norm(w, axis=1)))),
                              "max_abs": dict(zip(STREAMS, r6(np.abs(w).max(axis=1))))}
        traj = []
        for snap in sorted((run / "snapshots").glob("users-*")):
            if not (snap / "master.pth").exists():
                continue
            s = state(snap / "master.pth")
            meta = json.loads((snap / "snapshot.json").read_text())
            t = {"progress_users": meta["progress_users"], "updates": meta["updates"],
                 "c": dict(zip(STREAMS, r6(s[c_key].float().numpy())))}
            if w_key:
                t["w_l2_norm"] = dict(zip(STREAMS, r6(np.linalg.norm(s[w_key[0]].float().numpy(), axis=1))))
            traj.append(t)
        t = {"progress_users": 944, "updates": json.loads((run / "result.json").read_text())["updates"],
             "c": rec["final_c"]}
        if w_key:
            t["w_l2_norm"] = rec["final_w"]["l2_norm"]
        rec["trajectory"] = traj + [t]
        out[f] = rec
    return out


def training():
    U = {}
    for f in FOLDERS:
        rows = [json.loads(l) for l in open(SM / f / "expertium" / TRACK / "updates.jsonl")]
        U[f] = rows
    out = {"note": "loss = the trainer's logged per-update mean training loss (0.5 curve + 1.0 instant soft-target CE + "
                   "0.5 raw curve + small regularisers, KD-mixed targets, plus the EX03 L2 term when lam > 0), "
                   "on dropout-active forward passes; gradient_norm = total norm of the trainable (gate) master "
                   "gradients before clipping at 0.5", "runs": {}, "paired_within_arm": {}}
    for f, rows in U.items():
        loss = np.array([r["loss"] for r in rows]); g = np.array([r["gradient_norm"] for r in rows])
        lr = np.array([r["lr"] for r in rows])
        tenths = np.array_split(np.arange(len(rows)), 10)
        out["runs"][f] = {"updates": len(rows), "peak_lr_logged": float(lr.max()),
                          "final_lr_logged": float(lr[-1]),
                          "loss_mean_by_tenth": [round(float(loss[i].mean()), 6) for i in tenths],
                          "gradient_norm_median_by_tenth": [round(float(np.median(g[i])), 6) for i in tenths],
                          "gradient_norm_quantiles_0_50_90_99_100": r6(np.percentile(g, [0, 50, 90, 99, 100])),
                          "updates_clipped_norm_gt_0.5": int((g > 0.5).sum()),
                          "nonfinite_loss": int((~np.isfinite(loss)).sum()),
                          "first_update_loss": float(loss[0])}
    for arm in ("g1", "g2"):
        fs = [f for f in FOLDERS if f.startswith(f"ex03-{arm}-")]
        ref = f"ex03-{arm}-lr0.0003-lam0.001"
        for f in fs:
            if f == ref:
                continue
            a, b = U[f], U[ref]
            same = all((x["user_id"], x["offset"], x["seed"]) == (y["user_id"], y["offset"], y["seed"]) for x, y in zip(a, b))
            d = np.array([x["loss"] - y["loss"] for x, y in zip(a, b)])
            tenths = np.array_split(np.arange(len(d)), 10)
            out["paired_within_arm"][f"{f} minus {ref}"] = {
                "same_batches_and_seeds": bool(same and len(a) == len(b)),
                "first_update_difference": float(d[0]),
                "mean_difference_by_tenth": [round(float(d[i].mean()), 7) for i in tenths],
                "mean_difference_all": round(float(d.mean()), 7)}
    return out


def weighted_rows(path):
    rows = [r for r in map(json.loads, open(path)) if "benchmark" in r and r["benchmark"].get("size")]
    return {r["user_id"]: {h: (r["benchmark"][k]["size"], r["benchmark"][k]["LogLoss"])
                           for h, k in (("curve", "ahead"), ("instant", "instant"))} for r in rows}


def validation():
    vd = E / "validation"
    a0 = weighted_rows(vd / "rows-A0.jsonl")
    users = sorted(a0)
    idx = np.random.default_rng(SEED).integers(0, len(users), size=(B, len(users)))
    agg = lambda rows, h: sum(rows[u][h][0] * rows[u][h][1] for u in users) / sum(rows[u][h][0] for u in users)
    out = {"A0": {"users": len(users), "curve": agg(a0, "curve"), "instant": agg(a0, "instant")}, "configurations": {}}
    for f in FOLDERS:
        rows = weighted_rows(vd / f"rows-{f}.jsonl")
        assert sorted(rows) == users, f
        rec = {}
        for h in ("curve", "instant"):
            n = np.array([rows[u][h][0] for u in users], dtype=np.float64)
            assert np.array_equal(n, np.array([a0[u][h][0] for u in users], dtype=np.float64)), (f, h)
            L = n * np.array([rows[u][h][1] for u in users]); L0 = n * np.array([a0[u][h][1] for u in users])
            bs = 100 * (L - L0)[idx].sum(1) / L0[idx].sum(1)
            rec[h] = {"logloss": agg(rows, h), "delta_pct": round(float(100 * (L.sum() - L0.sum()) / L0.sum()), 5),
                      "delta_pct_ci95_supplementary": r6(np.percentile(bs, [2.5, 97.5])),
                      "users_improved_share": round(float((L < L0).mean()), 3)}
        out["configurations"][f] = rec
    sel = {}
    for arm in ("g1", "g2"):
        cand = {f: out["configurations"][f] for f in FOLDERS if f.startswith(f"ex03-{arm}-")}
        feas = {f: v for f, v in cand.items() if v["curve"]["logloss"] <= out["A0"]["curve"] * (1 + 5e-4)}
        best = min(v["instant"]["logloss"] for v in feas.values())
        ties = {f: v for f, v in feas.items() if (v["instant"]["logloss"] - best) / best <= 1e-4}
        key = lambda f: (float(re.search(r"lr([0-9.e-]+)-", f).group(1)), -float(re.search(r"lam([0-9.e-]+)$", f).group(1)))
        sel[arm.upper()] = {"feasible": sorted(feas), "best_instant": min(feas, key=lambda f: feas[f]["instant"]["logloss"]),
                            "tie_set": sorted(ties),
                            "tie_rel_gap_vs_best": {f: (v["instant"]["logloss"] - best) / best for f, v in feas.items()},
                            "curve_rel_vs_A0": {f: v["curve"]["logloss"] / out["A0"]["curve"] - 1 for f, v in cand.items()},
                            "selected": sorted(ties, key=key)[0],
                            "A0_instant_better_than_every_configuration": all(v["instant"]["logloss"] > out["A0"]["instant"] for v in cand.values())}
    out["selection_reproduced"] = sel
    committed = json.loads((E / "selection.json").read_text())["selected"]
    out["matches_committed_selection"] = all(committed[a]["folder"] == sel[a]["selected"] and committed[a]["tie_set"] == sel[a]["tie_set"]
                                             and committed[a]["feasible"] == sel[a]["feasible"] for a in ("G1", "G2"))
    return out


def gate_masks(user, th):
    import pandas as pd
    df = pd.read_parquet(DATA / "revlogs" / f"user_id={user}", columns=["card_id", "rating", "elapsed_days"])
    ans = df.groupby("card_id").cumcount().to_numpy() + 1
    total = df.groupby("card_id")["card_id"].transform("size").to_numpy()
    prev = df.groupby("card_id")["rating"].shift(1).to_numpy()
    i = th - 1
    return {"same-day re-reviews": df["elapsed_days"].to_numpy()[i] == 0, "review right after a lapse": prev[i] == 1,
            "a card's first 3 reviews": ans[i] <= 3, "cards that eventually accumulate 128+ answers": total[i] >= 128}


class Acc:
    """Streaming moments, extremes, threshold shares and a fixed-grid histogram (bin 1e-4) for percentiles."""
    LO, HI, STEP = -1.0, 3.0, 1e-4

    def __init__(self, k):
        self.n = 0; self.s = np.zeros(k); self.ss = np.zeros(k)
        self.mn = np.full(k, np.inf); self.mx = np.full(k, -np.inf)
        self.neg = np.zeros(k); self.out10 = np.zeros(k)
        self.h = np.zeros((k, int((self.HI - self.LO) / self.STEP) + 2), dtype=np.int64)

    def add(self, m):
        if not len(m):
            return
        self.n += len(m); self.s += m.sum(0); self.ss += (m * m).sum(0)
        self.mn = np.minimum(self.mn, m.min(0)); self.mx = np.maximum(self.mx, m.max(0))
        self.neg += (m < 0).sum(0); self.out10 += ((m < 0.9) | (m > 1.1)).sum(0)
        b = np.clip(((m - self.LO) / self.STEP).astype(np.int64) + 1, 0, self.h.shape[1] - 1)
        for k in range(m.shape[1]):
            self.h[k] += np.bincount(b[:, k], minlength=self.h.shape[1])

    def pct(self, k, q):
        c = np.cumsum(self.h[k]); j = int(np.searchsorted(c, q / 100 * c[-1]))
        return self.LO + (j - 0.5) * self.STEP

    def summary(self, names):
        mean = self.s / self.n; sd = np.sqrt(np.maximum(self.ss / self.n - mean ** 2, 0))
        return {n: {"mean": round(float(mean[k]), 5), "sd": round(float(sd[k]), 5), "min": round(float(self.mn[k]), 5),
                    "p0.1": round(self.pct(k, 0.1), 4), "p99.9": round(self.pct(k, 99.9), 4), "max": round(float(self.mx[k]), 5),
                    "share_below_0": round(float(self.neg[k] / self.n), 7),
                    "share_outside_0.9_1.1": round(float(self.out10[k] / self.n), 5)} for k, n in enumerate(names)}


def gates_extended(ck):
    out = {"note": "effective multiplier 1 + a_s(x_l) on layer l's residual at the benchmark review's query row; "
                   "percentiles from a 1e-4-bin histogram; magnitude is not importance"}
    sel = json.loads((E / "selection.json").read_text())["selected"]
    label = "sm118-e26-dec2ep32k-t91s2_w8+s8@e2s-query"
    for arm in ("G1", "G2"):
        files = sorted((W / "dumps/ex03" / f"screen-{arm}").glob(f"*_{label}_gates.npz"))
        acc, sl, names = None, {}, None
        g1_max_dev = 0.0
        for f in files:
            z = np.load(f)
            m = 1.0 + z["a"].astype(np.float64)
            if names is None:
                names = [f"{STREAMS[i]}{layer}" for i, layer in z["steps"].tolist()]
                acc = Acc(m.shape[1])
                streams_of = [i for i, _ in z["steps"].tolist()]
            acc.add(m)
            for k, v in gate_masks(int(f.name.split("_")[0]), z["review_th"]).items():
                sl.setdefault(k, Acc(m.shape[1])).add(m[v])
            if arm == "G1":
                c = np.array([ck[sel[arm]["folder"]]["final_c"][s] for s in STREAMS])
                g1_max_dev = max(g1_max_dev, float(np.abs(m - (1 + c[streams_of])).max()))
        out[arm] = {"folder": sel[arm]["folder"], "users": len(files), "reviews": acc.n, "overall": acc.summary(names),
                    "by_slice": {k: {"reviews": a.n, "steps": a.summary(names)} for k, a in sl.items()}}
        if arm == "G1":
            out[arm]["dump_vs_checkpoint_max_abs_difference"] = g1_max_dev
    return out


def costs(prov):
    out = {"training": {}, "scoring": {}, "sizes": {}}
    for f, r in prov["runs"].items():
        res = json.loads((SM / f / "expertium" / TRACK / "result.json").read_text())
        out["training"][f] = {"training_seconds": r["training_seconds"], "reviews_per_second": round(res["reviews_per_second"], 1),
                              "peak_allocated_mib": round(res["peak_allocated_mib"], 1)}
    out["training"]["total_gpu_hours"] = round(sum(v["training_seconds"] for v in out["training"].values()) / 3600, 2)
    for stage in ("validation", "screen"):
        for p in sorted((E / stage).glob("rows-*.jsonl")):
            rows = [json.loads(l) for l in open(p)]
            rows = [r for r in rows if "model_seconds" in r]
            out["scoring"][f"{stage}/{p.stem[5:]}"] = {"users": len(rows),
                                                       "model_seconds": round(sum(r["model_seconds"] for r in rows), 1),
                                                       "prepare_seconds": round(sum(r.get("prepare_seconds", 0) for r in rows), 1),
                                                       "parameters": rows[0].get("parameters"), "weight_bytes": rows[0].get("weight_bytes")}
    for g in ("G1", "G2"):
        out["sizes"][f"gate_parameters_{g}"] = 5 if g == "G1" else 5 * 65
        out["sizes"][f"gate_bytes_float32_{g}"] = 4 * out["sizes"][f"gate_parameters_{g}"]
    out["sizes"]["added_state_bytes"] = 0
    return out


def main():
    OUT.mkdir(exist_ok=True)
    prov = provenance(); (OUT / "provenance.json").write_text(json.dumps(prov, indent=1) + "\n"); print("provenance", flush=True)
    ck = checkpoints(); (OUT / "checkpoints.json").write_text(json.dumps(ck, indent=1) + "\n"); print("checkpoints", flush=True)
    tr = training(); (OUT / "training.json").write_text(json.dumps(tr, indent=1) + "\n"); print("training", flush=True)
    va = validation(); (OUT / "validation.json").write_text(json.dumps(va, indent=1) + "\n"); print("validation", flush=True)
    co = costs(prov); (OUT / "costs.json").write_text(json.dumps(co, indent=1) + "\n"); print("costs", flush=True)
    ge = gates_extended(ck); (OUT / "gates_extended.json").write_text(json.dumps(ge, indent=1) + "\n"); print("gates", flush=True)
    print("done")


if __name__ == "__main__":
    main()
