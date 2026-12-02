#!/usr/bin/env python
"""EX03 review diagnostic (v2): matched zero-gate (A0) vs selected-gate training loss, forward only, on training users.
v2 fixes v1's shared train/eval carry (each model x mode has its own carried-state context) and validates the loop.

Mirrors the trainer's update forward (scripts/gpu_r01_training.run_case) without the backward/optimizer step:
  model     master float32 -> bf16 child (CatchUp.models + copy_downcast_, gates float32), nvrtc kernels, GPU;
  inputs    the trainer's batches (training_batches with the EX03 folder's decay.json options and protocol rows, one
            lane, 32,768-review windows), checked against the run's updates.jsonl (user, offset, reviews, seed);
  dropout   train mode, torch.manual_seed(item.seed) before each window (the trainer's per-update seed), so every
            model sees the same dropout masks; also an eval-mode (no dropout) pass;
  state     each model carries its OWN state across the user's windows (deploy precision, detached, as in training):
            a user's first window starts from zero, later windows from that model's previous end state;
  targets   the run's KD replay targets (SM91s2, alpha 0.5 from decay_alpha), via CatchUp.loss (the original method,
            so the logged loss excludes the EX03 L2 term, which is reported separately).
Models: A0 = the G1 start checkpoint (release + zero gates, EX03_GATES=G1; bitwise the release model, proof P2),
G1 and G2 = the selected final checkpoints. Per window and model: every loss component of get_loss (mean over its own
mask, with the mask's count), plus hard-label metrics on the same rows (binary instant LogLoss of p_imm vs the 0/1
recall label on query rows; curve BCE of p_curve vs the 0/1 label on curve rows).
Harness validation (before any comparison is read): (1) A0 on update 1 (user 7112, offset 0) must reproduce the
logged loss of every run's update 1 bitwise; (2) the snapshot master after N users must reproduce the logged loss of
update N+1 (a non-zero-gate first window) bitwise, for each selected run; (3) the final user's (7122) 12 windows with
the final gates vs the logged losses (gates still moved by lr <= 1.1e-8 per update there, so not bitwise).
usage: python ex03_zero_gate_diag.py --out DIR [--per-decile 10] [--seed 2026]
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

W_ROOT = Path("/mnt/bulk/ML/anki-rwkv-work")
RT = W_ROOT / "wt/ex03-run"
SM = RT / "artifacts/small-model"
TRACK = "E89-F65e-F77a"
SEL = {"G1": "ex03-g1-lr0.0003-lam0.001", "G2": "ex03-g2-lr0.0003-lam0.001"}
LAM = 1e-3

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--per-decile", type=int, default=10)
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--validate-only", action="store_true")
ap.add_argument("--ref", default="", help="USER:LOSS: the trainer's logged zero-gate loss of USER's first window")
ap.add_argument("--probe-only", action="store_true", help="validation (3) and the perturbation probe only")
ap.add_argument("--jit-probe", action="store_true", help="repeat the validation windows 6 times each (TorchScript warm-up)")
args = ap.parse_args()
OUT = Path(args.out); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(RT)); os.chdir(RT)
FOLDER = SM / SEL["G1"]
protocol = json.loads((FOLDER / "protocol.json").read_text())
os.environ["GPU_BATCH1_DATA_PATH"] = protocol["dataset_path"]
os.environ["CUBLAS_WORKSPACE_CONFIG"] = protocol["execution_mode"]["CUBLAS_WORKSPACE_CONFIG"]
os.environ["RWKV_DELETED_CARDS"] = "neighbour"
import numpy as np  # noqa: E402
import torch  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

options = {k: v for k, v in json.loads((FOLDER / "decay.json").read_text())["options"].items() if k != "packed_ipc"}
CHUNK = options["chunk_reviews"]
device = torch.device("cuda")
from rwkv.model import exact_index, nvrtc  # noqa: E402
torch.set_num_threads(4)
nvrtc.register()
nvrtc.set_checkpoint_length(32)
nvrtc.set_raw_pointer_launch(options.get("dynamic_graphs", False))
nvrtc.set_stream_launch(options.get("stream_launches", False))
nvrtc.set_driver_launch(options.get("driver_launch", False))
exact_index.set_shared_orders(options.get("shared_shift_orders", False))
exact_index.set_prefetch_rows(options.get("prefetch_rows", False))
exact_index.set_prefetch_shift(options.get("prefetch_shift", False))
nvrtc.set_max_timesteps(4 * CHUNK)
from scripts.expertium_options import CatchUp  # noqa: E402
from scripts.gpu_r01_prefetch import training_batches  # noqa: E402

ROWS = protocol["rows"]
for r in ROWS:   # the trainer's trim of user 5599's unlabelled tail (label-windows.json)
    if r["user_id"] == 5599:
        r["train_range"] = [r["train_range"][0], r["train_range"][0] + 32768]
BY_USER = {r["user_id"]: r for r in ROWS}
CONFIG = {"MODEL": "expertium", "DTYPE": "bfloat16", "WKV_BACKEND": "nvrtc", "SEED": options["training_seed"]}
LOGGED = {arm: [json.loads(l) for l in open(SM / f / "expertium" / TRACK / "updates.jsonl")] for arm, f in SEL.items()}


class Model:
    """One model (master + bf16 child) with INDEPENDENT carried-state contexts: every context (e.g. "train", "eval",
    "single") is its own CatchUp with its own state table, advanced exactly once per window it processes.
    (v2: v1 shared one context between the train and eval passes of a window; see SUPERSEDED.md.)"""

    def __init__(self, name, gates, path):
        os.environ["EX03_GATES"] = gates
        self.name = name
        self.ctx, self.trace = {}, {}
        builder = CatchUp(options, protocol["full_run"], ROWS)
        self.master, self.base, self.dtype = builder.models(CONFIG, device)
        self.load(path)

    def load(self, path):
        self.master.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.base.copy_downcast_(self.master, self.dtype)
        with torch.no_grad():
            self.gate_l2 = 0.5 * LAM * float(sum((p.float() ** 2).sum() for n, p in self.master.named_parameters()
                                                 if n.startswith("ex03_gate")))

    def fresh_carry(self):
        """Drop every carried-state context: the next window of any context starts from an empty table."""
        self.ctx, self.trace = {}, {}

    def context(self, key):
        if key not in self.ctx:
            cu = CatchUp(options, protocol["full_run"], ROWS)
            cu.load_teacher(device, self.dtype)
            self.ctx[key], self.trace[key] = cu, []
        return self.ctx[key]

    def window(self, item, batch, cpu_labels, user, train, ctx="single"):
        cu = self.context(ctx)
        self.trace[ctx].append((user, item.offset))   # each context's windows, in the order it advanced
        torch.manual_seed(item.seed)
        self.base.train() if train else self.base.eval()
        cu.carry.attach(item, batch, user)
        stats = cu.loss(self.base, batch, 0, (user, item.offset, item.reviews, item.seed), cpu_labels)
        lab = batch.labels.float()
        y, has, query = lab[:, :, 2], lab[:, :, 4], lab[:, :, 6]
        ahead, imm = (1 - query) * has, query * has
        n_a, n_i = float(ahead.sum()), float(imm.sum())
        p_i = stats.p_imm.float().clamp(1e-5, 1 - 1e-5)
        p_c = stats.p_curve.float().clamp(1e-7, 1 - 1e-7)
        hard_i = float((-(y * torch.log(p_i) + (1 - y) * torch.log(1 - p_i)) * imm).sum())
        hard_c = float((-(y * torch.log(p_c) + (1 - y) * torch.log(1 - p_c)) * ahead).sum())
        return {"loss": float(stats.average_loss), "loss_hex": float(stats.average_loss).hex(),
                "curve_kd_bce_sum": float(stats.ahead_avg) * n_a, "curve_raw_kd_bce_sum": float(stats.ahead_raw_avg) * n_a,
                "instant_kd_softce_sum": float(stats.imm_avg) * n_i, "w_loss_sum": float(stats.w_loss_avg) * n_a,
                "hard_instant_binary_ll_sum": hard_i, "hard_curve_bce_sum": hard_c, "n_curve": n_a, "n_instant": n_i}


def move(item):
    """The trainer's transfer (scripts/gpu_batch1.transfer_batches): batch to the GPU, start features to bf16."""
    batch = item.batch.to(device)
    batch.start = batch.start.to(torch.bfloat16)
    return batch


def items_for(users):
    rows = [BY_USER[u] for u in users]
    with ThreadPoolExecutor(max_workers=1) as pool:
        for row, item in training_batches(rows, CHUNK, options["training_seed"], pool, options, None, 2):
            yield row["user_id"], item


def logged_key(arm):
    return {(r["user_id"], r["offset"]): r for r in LOGGED[arm]}


started = time.perf_counter()
report = {"method": __doc__.split("usage:")[0], "selected": SEL, "lam": LAM, "validation": {}}
A0_PATH = SM / "ex03-start/G1/master.pth"
models = {"A0": Model("A0", "G1", A0_PATH),
          "G1": Model("G1", "G1", SM / SEL["G1"] / "expertium" / TRACK / "master.pth"),
          "G2": Model("G2", "G2", SM / SEL["G2"] / "expertium" / TRACK / "master.pth")}
keys = {arm: logged_key(arm) for arm in SEL}

if args.ref:   # harness A0 (zero gates) on a user's first window vs a trainer-logged zero-gate reference
    ru, rl = args.ref.split(":")
    for user, item in items_for([int(ru)]):
        got = models["A0"].window(item, move(item), item.batch.labels, user, True)
        out = {"user": user, "offset": item.offset, "harness_zero_gates": got["loss"], "trainer_zero_gates": float(rl),
               "bitwise": got["loss"] == float(rl)}
        print(json.dumps(out)); (OUT / f"ref-{ru}.json").write_text(json.dumps(out, indent=1) + "\n")
        break
    sys.exit(0)

if args.jit_probe:   # does the loss of the SAME window change as TorchScript's profiling executor warms up?
    probe = {}
    u0 = LOGGED["G1"][0]["user_id"]
    for user, item in items_for([u0]):
        b = move(item)
        probe["A0_update1"] = {"logged": LOGGED["G1"][0]["loss"],
                               "repeats": [(models["A0"].fresh_carry(), models["A0"].window(item, b, item.batch.labels, user, True)["loss"])[1] for _ in range(6)]}
        break
    for arm, folder in SEL.items():
        snap = sorted((SM / folder / "expertium" / TRACK / "snapshots").glob("users-*"))[-1]
        meta = json.loads((snap / "snapshot.json").read_text()); nxt = LOGGED[arm][meta["updates"]]
        m = Model(f"{arm}-snapshot", arm, snap / "master.pth")
        for user, item in items_for([nxt["user_id"]]):
            b = move(item)
            probe[f"snapshot_{arm}"] = {"logged": nxt["loss"],
                                        "repeats": [(m.fresh_carry(), m.window(item, b, item.batch.labels, user, True)["loss"])[1] for _ in range(6)]}
            break
    (OUT / "jit-probe.json").write_text(json.dumps(probe, indent=1) + "\n")
    print(json.dumps(probe, indent=1)); sys.exit(0)

if args.probe_only:
    report["validation"] = {}
# --- validation (1): update 1 with zero gates
u0 = LOGGED["G1"][0]["user_id"]
for user, item in ([] if args.probe_only else items_for([u0])):
    if item.offset != 0:
        continue
    batch, cpu_labels = move(item), item.batch.labels
    got = models["A0"].window(item, batch, cpu_labels, user, True)
    want = {arm: LOGGED[arm][0]["loss"] for arm in SEL}
    report["validation"]["update1_zero_gates"] = {"user": user, "seed_matches": item.seed == LOGGED["G1"][0]["seed"],
                                                  "harness": got["loss"], "logged": want,
                                                  "bitwise": all(got["loss"] == v for v in want.values())}
    break
print(json.dumps(report["validation"]), flush=True)

# --- validation (2): snapshot master after N users -> logged update N+1 (first window of a user, non-zero gates)
for arm, folder in ({} if args.probe_only else SEL).items():
    snap = sorted((SM / folder / "expertium" / TRACK / "snapshots").glob("users-*"))[-1]
    meta = json.loads((snap / "snapshot.json").read_text())
    nxt = LOGGED[arm][meta["updates"]]          # update N+1 (0-based index N)
    assert nxt["offset"] == 0, nxt
    m = Model(f"{arm}-snapshot", arm, snap / "master.pth")
    for user, item in items_for([nxt["user_id"]]):
        got = m.window(item, move(item), item.batch.labels, user, True)
        with_l2 = float(torch.tensor(got["loss"], dtype=torch.float32) + torch.tensor(m.gate_l2, dtype=torch.float32))
        report["validation"][f"snapshot_{arm}"] = {"snapshot": snap.name, "update": meta["updates"] + 1, "user": user,
                                                   "seed_matches": item.seed == nxt["seed"], "harness_data_loss": got["loss"],
                                                   "gate_l2_term": m.gate_l2, "harness_plus_l2": with_l2,
                                                   "logged": nxt["loss"], "abs_difference": abs(with_l2 - nxt["loss"]),
                                                   "bitwise": with_l2 == nxt["loss"]}
        break
    del m
print(json.dumps(report["validation"]), flush=True)

# --- validation (3): the final user with the final gates, every window (carried state), vs logged
last = LOGGED["G1"][-1]["user_id"]
diffs = {arm: [] for arm in SEL}
for user, item in items_for([last]):
    batch, cpu_labels = move(item), item.batch.labels
    for arm in SEL:
        got = models[arm].window(item, batch, cpu_labels, user, True)
        diffs[arm].append(abs(got["loss"] + models[arm].gate_l2 - keys[arm][(user, item.offset)]["loss"]))
report["validation"]["final_user_final_gates"] = {"user": last, "windows": len(diffs["G1"]),
                                                  "note": "final gates vs the gates in use at each window (moved by lr <= 1.1e-8 "
                                                          "per update); later windows also start from int8/fp16 carried "
                                                          "state, whose rounding can flip under tiny upstream changes",
                                                  "abs_difference_by_window": diffs,
                                                  "max_abs_loss_difference": {a: max(d) for a, d in diffs.items()},
                                                  "last_window_abs_difference": {a: d[-1] for a, d in diffs.items()}}
# perturbation probe: how much does the first window's loss move when the final G1 gates change by 1e-7?
# (the gates in use at user 7122's windows differ from the final ones by ~1e-8..1e-7)
for user, item in items_for([last]):
    batch, cpu_labels = move(item), item.batch.labels
    m = models["G1"]
    m.fresh_carry()   # the same user was just processed: attach() does not reset the table for the same user
    base_loss = m.window(item, batch, cpu_labels, user, True)["loss"]
    with torch.no_grad():
        c = m.master.ex03_gate_c; saved = c.detach().clone(); c.add_(1e-7); m.base.copy_downcast_(m.master, m.dtype)
    m.fresh_carry()
    moved = m.window(item, batch, cpu_labels, user, True)["loss"]
    with torch.no_grad():
        c.copy_(saved); m.base.copy_downcast_(m.master, m.dtype)
    m.fresh_carry()
    report["validation"]["perturbation_probe_G1"] = {"user": user, "offset": item.offset, "gate_change": 1e-7,
                                                     "loss_change": moved - base_loss}
    break
print(json.dumps(report["validation"]["final_user_final_gates"]), json.dumps(report["validation"]["perturbation_probe_G1"]), flush=True)
(OUT / ("probe.json" if args.probe_only else "diagnostic.json")).write_text(json.dumps(report, indent=1) + "\n")
if args.validate_only or args.probe_only:
    sys.exit(0)
if not (report["validation"]["update1_zero_gates"]["bitwise"]
        and all(report["validation"][f"snapshot_{a}"]["abs_difference"] < 1e-7 for a in SEL)):
    print("HARNESS VALIDATION FAILED: comparison not run"); sys.exit(1)

MODES = (("train", True), ("eval", False))


def compare_window(item, batch, cpu_labels, user, order=("train", "eval")):
    """The comparison step for one window: every model x mode, each in its own carried-state context."""
    rec = {"user": user, "offset": item.offset, "reviews": item.reviews, "seed": item.seed}
    for mode in order:
        for name, m in models.items():
            rec[f"{mode}:{name}"] = m.window(item, batch, cpu_labels, user, mode == "train", ctx=mode)
    return rec


def chronological(trace):
    """Each user's windows once each, offsets increasing from 0, users not revisited."""
    seen, last = set(), None
    for user, offset in trace:
        if user != (last[0] if last else None):
            if user in seen or offset != 0:
                return False
            seen.add(user)
        elif offset <= last[1]:
            return False
        last = (user, offset)
    return True


# --- validation (4): the ACTUAL comparison loop on a multi-window user
vu = 7112   # 6 windows (the first update's user)
vitems = [(user, item) for user, item in items_for([vu])]
runs = {}
for order in (("train", "eval"), ("eval", "train")):
    for m in models.values():
        m.fresh_carry()
    recs = [compare_window(item, move(item), item.batch.labels, user, order) for user, item in vitems]
    runs[order] = recs
    calls_ok = all(len(m.trace[mode]) == len(vitems) and chronological(m.trace[mode]) for m in models.values() for mode, _ in MODES)
    runs[(order, "calls_ok")] = calls_ok
independent = {}
for name, m in models.items():
    for mode, train in MODES:
        m.fresh_carry()
        independent[(name, mode)] = [m.window(item, move(item), item.batch.labels, user, train, ctx=mode)["loss"]
                                     for user, item in vitems]
te, et = runs[("train", "eval")], runs[("eval", "train")]
loop_val = {"user": vu, "windows": len(vitems)}
for name in models:
    for mode, _ in MODES:
        a = [r[f"{mode}:{name}"]["loss"] for r in te]; b = [r[f"{mode}:{name}"]["loss"] for r in et]
        loop_val[f"{name}:{mode}"] = {"loop_train_then_eval": a, "order_invariant_bitwise": a == b,
                                      "equals_independent_run_bitwise": a == independent[(name, mode)]}
loop_val["each_context_advanced_once_per_window_in_order"] = runs[(("train", "eval"), "calls_ok")] and runs[(("eval", "train"), "calls_ok")]
loop_val["pass"] = loop_val["each_context_advanced_once_per_window_in_order"] and all(
    v["order_invariant_bitwise"] and v["equals_independent_run_bitwise"] for k, v in loop_val.items() if ":" in k)
report["validation"]["comparison_loop"] = loop_val
(OUT / "diagnostic.json").write_text(json.dumps(report, indent=1) + "\n")
print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "loop_train_then_eval"})
                  for k, v in loop_val.items()}), flush=True)
if not loop_val["pass"]:
    print("COMPARISON LOOP VALIDATION FAILED: comparison not run"); sys.exit(1)

# --- the comparison: stratified training users (history-length deciles), every window
counts = sorted((r["train_range"][1] - r["train_range"][0], r["user_id"]) for r in ROWS)
deciles = [counts[len(counts) * d // 10: len(counts) * (d + 1) // 10] for d in range(10)]
rng = random.Random(args.seed)
sample = sorted(u for dec in deciles for _, u in rng.sample(dec, args.per_decile))
report["sample"] = {"rule": f"random.Random({args.seed}).sample of {args.per_decile} users per history-length decile of "
                            "the 944 training users", "users": sample,
                    "reviews": sum(BY_USER[u]["train_range"][1] - BY_USER[u]["train_range"][0] for u in sample)}
for m in models.values():
    m.fresh_carry()
rows_out = open(OUT / "windows.jsonl", "w")
seed_mismatch = 0
for user, item in items_for(sample):
    batch, cpu_labels = move(item), item.batch.labels
    logged = keys["G1"].get((user, item.offset))
    seed_mismatch += int(logged is None or logged["seed"] != item.seed or logged["reviews"] != item.reviews)
    rec = compare_window(item, batch, cpu_labels, user)
    rows_out.write(json.dumps(rec) + "\n"); rows_out.flush()
rows_out.close()
report["sample"]["contexts_chronological_once_per_window"] = all(
    chronological(m.trace[mode]) and len(m.trace[mode]) == len(set(m.trace[mode])) for m in models.values() for mode, _ in MODES)
report["sample"]["windows_not_matching_the_logged_updates"] = seed_mismatch
report["gate_l2_terms"] = {n: m.gate_l2 for n, m in models.items()}
report["seconds"] = round(time.perf_counter() - started, 1)
(OUT / "diagnostic.json").write_text(json.dumps(report, indent=1) + "\n")
print("done", report["seconds"])
