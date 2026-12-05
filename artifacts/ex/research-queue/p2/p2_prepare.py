#!/usr/bin/env python
"""Prompt 2: prepare the three training folders in the run tree (wt/p2-run), replicating SM187's sm187_prepare.py p1
(arm "ses") from SM91s2's committed decay.json + protocol.untrimmed.json:
  - protocol.json = protocol.untrimmed.json with decay.json's 27 "trimmed_unlabelled_tails" applied exactly as
    scripts/sm72_label_windows.py --trim does (train_range end = trim_to), dataset_path / init_master as POSIX paths;
    must total decay.json's training_reviews_after_trims (370,292,439);
  - start = SM72 (sha256 ac7f0d8a...) with 6 zero columns inserted at input index 24 of features2card.0.weight;
  - decay.json = SM91s2's, plus "p2" info; arms add options.distillation (replay of p2_export.py, alpha = decay_alpha =
    lam0, anneal_reviews = the epoch's reviews, missing_users_hard).
Folders: p2-big-ctl (control, no distillation), p2-big-rb (Arm 2A; train with P2_KD_RATING=0), p2-big-rbi (Arm 2B).
usage: p2_prepare.py --root RUN_TREE --source-decay F --source-protocol F --sm72 PTH --data DATA --teacher PTH
                     --replay DIR --lam0 0.5
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

START_SHA = "ac7f0d8a96cbc086eb17307ee13c67cf8e4a68e9b3d70dd5657eaa9957d9d240"
N, AT, WEIGHT = 6, 24, "features2card.0.weight"
ARMS = {"ctl": None, "rb": "2A: curve-only Rao-Blackwell (train with P2_KD_RATING=0)",
        "rbi": "2B: curve + 4-way instant distillation (P2_KD_RATING unset)"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def widen(t):
    if t.dim() != 2 or t.shape[1] != 92:
        raise ValueError(f"expected (rows, 92), got {tuple(t.shape)}")
    return torch.cat([t[:, :AT], torch.zeros(t.shape[0], N, dtype=t.dtype), t[:, AT:]], 1).contiguous()


def main():
    ap = argparse.ArgumentParser()
    for k in ("root", "source-decay", "source-protocol", "sm72", "data", "teacher", "replay"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--lam0", type=float, required=True)
    a = ap.parse_args()
    root = Path(a.root).resolve()
    decay = json.loads(Path(a.source_decay).read_text())
    protocol = json.loads(Path(a.source_protocol).read_text())
    if sha256(a.sm72) != START_SHA or decay["source_sha256"] != START_SHA:
        raise SystemExit("SM72 start sha256 mismatch")
    trims = {t["user_id"]: t["trim_to"] for t in decay["trimmed_unlabelled_tails"]}
    rows = []
    for r in protocol["rows"]:
        r = dict(r)
        if r["user_id"] in trims:
            r["train_range"] = [r["train_range"][0], trims[r["user_id"]]]
        rows.append(r)
    total = sum(r["train_range"][1] - r["train_range"][0] for r in rows)
    if total != decay["training_reviews_after_trims"] or len(trims) != 27:
        raise SystemExit(f"trimmed reviews {total} != {decay['training_reviews_after_trims']}")
    for arm, what in ARMS.items():
        out = root / "artifacts" / "small-model" / f"p2-big-{arm}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        (out / "start").mkdir(parents=True)
        master = torch.load(a.sm72, map_location="cpu", weights_only=True)
        master[WEIGHT] = widen(master[WEIGHT])
        torch.save(master, out / "start" / "master.pth")
        full_run = dict(protocol["full_run"], init_master=str((out / "start" / "master.pth").resolve()),
                        control_dir=(out / "control").relative_to(root).as_posix())
        prot = dict(protocol, rows=rows, dataset_path=str(Path(a.data).resolve()), full_run=full_run)
        d = json.loads(json.dumps(decay))
        d["created_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        d["p2"] = {"arm": arm, "what": what or "matched control: SM187's epoch (hard labels)",
                   "source": "SM91s2 decay.json + protocol.untrimmed.json with decay's 27 trims (= SM187's protocol)",
                   "start_master_sha256": sha256(out / "start" / "master.pth"), "inputs": "session"}
        if what:
            d["options"]["distillation"] = {"teacher": str(Path(a.teacher).resolve()), "kd_source": "replay",
                                            "replay": str(Path(a.replay).resolve()), "alpha": a.lam0,
                                            "decay_alpha": a.lam0, "anneal_reviews": total, "missing_users_hard": True}
        (out / "decay.json").write_text(json.dumps(d, indent=1) + "\n")
        (out / "protocol.json").write_text(json.dumps(prot, indent=1) + "\n")
        print(f"[p2-prepare] {out.name}: {len(rows)} users, {total:,} reviews, start {d['p2']['start_master_sha256'][:12]}")


if __name__ == "__main__":
    main()
