#!/usr/bin/env python
"""EX04: prepare the gate-training folders (artifacts/ex/ex04/design.md "Training recipe").

Same 944 users, order and release Small options as EX03, changed only where the EX04 design says:
  - start: EX03's G1 start (release master.pth + 5 zero gates), copied and hash-checked; backbone frozen (EX03_GATES=G1);
  - no distillation (the "distillation" option is removed: no teacher targets); the loss is EX04_LOSS=binary_instant;
  - dropout off and the L2 term: ex04_run.py; optimizer: fresh AdamW over the gates, weight_decay 0 (ex04_run.py);
  - learning rate: 0 -> PEAK over 64 updates, then one_minus_sin to 0; PEAK 0 = the matched zero-gate control Z.

  python ex04_prepare.py start  --root <run tree>
  python ex04_prepare.py config --root <run tree> --lr 3e-4 --lam 0
  python ex04_prepare.py pair   --root <run tree>     (all folders differ only by peak lr and lam)
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

W = Path("/mnt/bulk/ML/anki-rwkv-work")
M = W / "anki-rwkv"
RELEASE = W / "weights/rwkv-family-2026-11-28/rwkv-small-two-head/rwkv-small-two-head"
RELEASE_SHA = "b4fe1175d25a7e6abff70e87ac0af1f4d76db9622d54f7cb53196fbf35117eb6"
TEACHER = W / "weights/rwkv-family-2026-11-28/rwkv-big-two-head/rwkv-big-two-head/master.pth"
EX03_START = W / "wt/ex03-run/artifacts/small-model/ex03-start/G1/master.pth"
EX03_START_SHA = "b54bad7c75dc544baffbd7c8f9e43431964d0ed5f9d95c0132f51eef6b0bd55e"
RUN8K = M / "artifacts/full-run/run-8k-20261013/run.json"
DATA = M / "data/anki-revlogs-10k"
USERS_FILE = W / "wt/ex03/artifacts/ex/ex03/users-train-sm171.json"
TRACK = "E89-F65e-F77a"
SEED, BUDGET, WARMUP, SNAPSHOT_USERS = 171, 1 << 26, 64, 100
GATES = ("ex03_gate_c",)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tmp.replace(path)


def users_in_order():
    run = json.loads(RUN8K.read_text())
    counts = run["review_counts"]
    order = sorted(run["train_users"])
    random.Random(SEED).shuffle(order)
    out, total = [], 0
    for user in order:
        if total >= BUDGET:
            break
        out.append(user)
        total += counts[str(user)]
    want = set(json.loads(USERS_FILE.read_text())["users"])
    if set(out) != want:
        raise SystemExit("the 944-user subset does not reproduce users-train-sm171.json")
    return out, counts, run


def start(args):
    import shutil
    root = Path(args.root).resolve()
    if sha256(EX03_START) != EX03_START_SHA:
        raise SystemExit("EX03 G1 start master.pth sha256 mismatch")
    out = root / "artifacts/small-model/ex04-start/G1"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(EX03_START, out / "master.pth")
    if sha256(out / "master.pth") != EX03_START_SHA:
        raise SystemExit("copy mismatch")
    print(f"[ex04-prepare] start G1: {out / 'master.pth'} sha256 {EX03_START_SHA[:12]}")
    return 0


def folder_name(lr, lam):
    return f"ex04-g1-lr{lr:g}-lam{lam:g}"


def config(args):
    root = Path(args.root).resolve()
    users, counts, run = users_in_order()
    manifest = json.loads((RELEASE / "manifest.json").read_text())
    options = dict(manifest["training"]["checkpoint_folder_result"]["options"])
    if options.get("architecture") != "w64":
        raise SystemExit("release options are not the w64 Small's")
    options.pop("distillation")   # EX04: no teacher targets
    if options.get("optimizer") == "muon-iter53":   # the report's name of the trainer option (SM118 extra-options.json)
        options["optimizer"] = "expertium-iter53"
    out = root / "artifacts/small-model" / folder_name(args.lr, args.lam)
    if out.exists():
        raise SystemExit(f"{out} exists")
    start_master = root / "artifacts/small-model/ex04-start/G1/master.pth"
    rows = [{"user_id": u, "available_reviews": counts[str(u)], "train_range": [0, counts[str(u)]],
             "validation_range": [0, counts[str(u)]]} for u in users]
    reviews = sum(r["train_range"][1] for r in rows)
    full_run = {"epoch": 0, "evaluate": False, "init_master": start_master.as_posix(),
                "optimizer_state": "fresh (EX04: AdamW over the 5 G1 gates only, weight_decay 0; ex04_run.py)",
                "update_offset": 0,
                "lr_schedule": {"peak": args.lr, "warmup_updates": WARMUP, "decay_start": 0.0, "decay_end": 1.0,
                                "shape": "one_minus_sin", "final": 0.0},
                "evaluation_set": "none", "snapshot_users": SNAPSHOT_USERS,
                "control_dir": (out / "control").relative_to(root).as_posix()}
    protocol = {"rows": rows, "evaluation_rows": [], "dataset_path": DATA.as_posix(),
                "dataset_revision": run["dataset_revision"],
                "training": {"epochs": 1, "chunk_reviews": options["chunk_reviews"],
                             "gpu_memory_fraction": options.get("gpu_memory_fraction", 0.8)},
                "execution_mode": {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}, "full_run": full_run}
    lr_text = f"0 -> {args.lr:g} over {WARMUP} updates, then one_minus_sin to 0 over the users' reviews"
    decay = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "model": "expertium", "track": TRACK,
             "options": options, "training_users": len(rows), "training_reviews": reviews,
             "training_reviews_after_trims": reviews, "lr": lr_text,
             "source": "release rwkv-small-two-head (SM118) manifest.json options without distillation; start = release master.pth + 5 zero gates (EX03 G1 start)",
             "start_master_sha256": sha256(start_master), "release_master_sha256": RELEASE_SHA,
             "ex04": {"arm": "G1", "gates": list(GATES), "peak_lr": args.lr, "lam": args.lam,
                      "role": "zero-gate control Z (peak lr 0)" if args.lr == 0 else "configuration",
                      "loss": "EX04_LOSS=binary_instant: hard-label binary instant LogLoss only (no curve, four-rating or distillation term)",
                      "dropout": "off: every training forward in eval mode (ex04_run.py hook)",
                      "optimizer": {"kind": "AdamW", "weight_decay": 0.0, "parameters": "gates only (backbone frozen)"},
                      "l2": "lam * sum(gate^2) / 2 added to every update's mean loss",
                      "users": len(rows), "user_order": f"random.Random({SEED}).shuffle of the 8k split's sorted training users",
                      "lr": lr_text}}
    out.mkdir(parents=True)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[ex04-prepare] {out.name}: {len(rows):,} users, {reviews:,} reviews, peak {args.lr:g}, lam {args.lam:g}")
    return 0


def pair(args):
    root = Path(args.root).resolve()
    folders = sorted((root / "artifacts/small-model").glob("ex04-g1-lr*-lam*"))
    problems, base = [], None
    for f in folders:
        d = json.loads((f / "decay.json").read_text()); p = json.loads((f / "protocol.json").read_text())
        fr = dict(p["full_run"]); fr.pop("control_dir"); sched = dict(fr.pop("lr_schedule")); sched.pop("peak")
        key = json.dumps([p["rows"], fr, sched, {k: v for k, v in p.items() if k not in ("rows", "full_run")},
                          d["options"], d.get("trimmed_unlabelled_tails")], sort_keys=True)
        if base is None:
            base = key
        elif key != base:
            problems.append(f"{f.name} differs beyond peak lr / lam")
    print(json.dumps({"folders": [f.name for f in folders], "ok": not problems, "problems": problems}))
    return 0 if not problems else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start"); p.add_argument("--root", required=True)
    p = sub.add_parser("config"); p.add_argument("--root", required=True)
    p.add_argument("--lr", type=float, required=True); p.add_argument("--lam", type=float, required=True)
    p = sub.add_parser("pair"); p.add_argument("--root", required=True)
    a = ap.parse_args()
    return {"start": start, "config": config, "pair": pair}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
