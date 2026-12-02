#!/usr/bin/env python
"""EX03: prepare the gate-training folders (artifacts/ex/ex03/design.md "Training", A1-A3).

Every configuration trains the same 944 users (SM171's subset: random.Random(171).shuffle of the 8k split's 8,000
training users sorted by id, whole users until 2^26 reviews), in that order, one pass, with the release Small
two-head's own training options (rwkv-small-two-head manifest.json "training.checkpoint_folder_result.options"),
changed only where the design says so:
  - start: the release master.pth (sha256 b4fe1175...) plus the arm's gate parameters at zero (ex03_gate_c, and
    ex03_gate_w for G2); every other parameter frozen (EX03_GATES in the model, ex03_run.py checks it);
  - optimizer: fresh AdamW over the gate parameters only, weight_decay 0 (ex03_run.py; the options' "optimizer"
    entry is left as recorded and overridden by the runner);
  - learning rate: 0 -> PEAK over 64 updates, then one_minus_sin to 0 over the 944 users' reviews;
  - L2 toward 0 on the gate parameters, lam * sum(theta^2) / 2 added to every update's loss (ex03_run.py);
  - KD replay targets: this machine's export of the release recipe's definition (A2, A3).

  python ex03_prepare.py start  --root <run tree>                     (start checkpoints for G1 and G2)
  python ex03_prepare.py config --root <run tree> --arm G1 --lr 3e-4 --lam 0
  python ex03_prepare.py pair   --root <run tree>                     (all prepared configurations differ only by
                                                                        arm, peak learning rate and lam)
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
REPLAY = W / "cache/kd-replay/sm91s2-big-showtime-ex03-944-neighbour-e2s"
RUN8K = M / "artifacts/full-run/run-8k-20261013/run.json"
DATA = M / "data/anki-revlogs-10k"
USERS_FILE = W / "wt/ex03/artifacts/ex/ex03/users-train-sm171.json"
TRACK = "E89-F65e-F77a"
SEED, BUDGET, WARMUP, SNAPSHOT_USERS = 171, 1 << 26, 64, 100
ARMS = {"G1": ("ex03_gate_c",), "G2": ("ex03_gate_c", "ex03_gate_w")}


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
    import torch
    root = Path(args.root).resolve()
    if sha256(RELEASE / "master.pth") != RELEASE_SHA:
        raise SystemExit("release master.pth sha256 mismatch")
    state = torch.load(RELEASE / "master.pth", map_location="cpu", weights_only=True)
    for arm in ARMS:
        out = root / "artifacts/small-model/ex03-start" / arm
        out.mkdir(parents=True, exist_ok=True)
        s = dict(state)
        s["ex03_gate_c"] = torch.zeros(5)
        if arm == "G2":
            s["ex03_gate_w"] = torch.zeros(5, 64)
        torch.save(s, out / "master.pth")
        print(f"[ex03-prepare] start {arm}: {out / 'master.pth'} sha256 {sha256(out / 'master.pth')[:12]}")
    return 0


def folder_name(arm, lr, lam):
    return f"ex03-{arm.lower()}-lr{lr:g}-lam{lam:g}"


def config(args):
    root = Path(args.root).resolve()
    users, counts, run = users_in_order()
    manifest = json.loads((RELEASE / "manifest.json").read_text())
    options = dict(manifest["training"]["checkpoint_folder_result"]["options"])
    if options.get("architecture") != "w64":
        raise SystemExit("release options are not the w64 Small's")
    options["distillation"] = dict(options["distillation"], teacher=TEACHER.as_posix(), replay=REPLAY.as_posix())
    if options.get("optimizer") == "muon-iter53":   # the report's name of the trainer option (SM118 extra-options.json)
        options["optimizer"] = "expertium-iter53"
    out = root / "artifacts/small-model" / folder_name(args.arm, args.lr, args.lam)
    if out.exists():
        raise SystemExit(f"{out} exists")
    start_master = root / "artifacts/small-model/ex03-start" / args.arm / "master.pth"
    rows = [{"user_id": u, "available_reviews": counts[str(u)], "train_range": [0, counts[str(u)]],
             "validation_range": [0, counts[str(u)]]} for u in users]
    reviews = sum(r["train_range"][1] for r in rows)
    full_run = {"epoch": 0, "evaluate": False, "init_master": start_master.as_posix(),
                "optimizer_state": "fresh (EX03: AdamW over the gate parameters only, weight_decay 0; ex03_run.py)",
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
             "source": "release rwkv-small-two-head (SM118) manifest.json options; start = release master.pth + zero gates",
             "start_master_sha256": sha256(start_master), "release_master_sha256": RELEASE_SHA,
             "ex03": {"arm": args.arm, "gates": list(ARMS[args.arm]), "peak_lr": args.lr, "lam": args.lam,
                      "optimizer": {"kind": "AdamW", "weight_decay": 0.0, "parameters": "gates only (backbone frozen)"},
                      "l2": "lam * sum(gate^2) / 2 added to every update's mean loss",
                      "users": len(rows), "user_order": f"random.Random({SEED}).shuffle of the 8k split's sorted training users",
                      "teacher_replay": REPLAY.as_posix(), "lr": lr_text}}
    out.mkdir(parents=True)
    atomic_json(out / "decay.json", decay)
    atomic_json(out / "protocol.json", protocol)
    print(f"[ex03-prepare] {out.name}: {len(rows):,} users, {reviews:,} reviews, peak {args.lr:g}, lam {args.lam:g}")
    return 0


def pair(args):
    root = Path(args.root).resolve()
    folders = sorted((root / "artifacts/small-model").glob("ex03-g*-lr*-lam*"))
    problems, base = [], None
    for f in folders:
        d = json.loads((f / "decay.json").read_text()); p = json.loads((f / "protocol.json").read_text())
        fr = dict(p["full_run"]); fr.pop("control_dir"); fr.pop("init_master"); sched = dict(fr.pop("lr_schedule")); sched.pop("peak")
        key = json.dumps([p["rows"], fr, sched, {k: v for k, v in p.items() if k not in ("rows", "full_run")},
                          d["options"], d.get("trimmed_unlabelled_tails")], sort_keys=True)
        if base is None:
            base = key
        elif key != base:
            problems.append(f"{f.name} differs beyond arm / peak lr / lam")
    print(json.dumps({"folders": [f.name for f in folders], "ok": not problems, "problems": problems}))
    return 0 if not problems else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("start"); p.add_argument("--root", required=True)
    p = sub.add_parser("config"); p.add_argument("--root", required=True); p.add_argument("--arm", choices=tuple(ARMS), required=True)
    p.add_argument("--lr", type=float, required=True); p.add_argument("--lam", type=float, required=True)
    p = sub.add_parser("pair"); p.add_argument("--root", required=True)
    a = ap.parse_args()
    return {"start": start, "config": config, "pair": pair}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
