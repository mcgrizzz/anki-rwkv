#!/usr/bin/env python
"""EX04 proofs (artifacts/ex/ex04/design.md P1-P5), from EX03's harness ex03_updates.py, plus:
  --runner-hooks LAM   install ex04_run.install(LAM): the runner's own CatchUp.loss hook (eval-mode forward = dropout off,
                       L2 term); without it the forward is in train mode (dropout on), as the stock trainer;
  --seed-offset N      the dropout seed of every update is item.seed + N (P3: dropout off => loss independent of N);
  per update also: the binary instant LogLoss recomputed (float64) from the forward's p_imm and the labels (P2), and the
  model's training flag after the loss.

EX03 identity and gradient proofs (design "Identity and gradient proofs", A1): a few real training updates of the
release Small two-head on one GPU, inside one code tree (--tree), through the trainer's path for these options
(CatchUp: strided-lane state carry, show-time inputs, replay KD targets; the release options of the EX03 folder).

  [EX03_GATES=G1|G2] python ex03_updates.py --tree T --folder F --master M --users 4745,2308 --chunk 256 --steps 3
      [--optimizer stock|gates] [--per-step] --out J

Per update: loss (float hex), sha256 of the batch's model input and of every parameter gradient (in name order),
the gradient norm, and with gates the gate gradients. --optimizer stock: the folder's optimizer (Muon, fresh) on all
parameters (flag-off proof); gates: AdamW over the gate parameters (the runner's). --per-step (eager mode only,
RWKV_NO_JIT=1; wraps expertium.model.variant_model.ex03_gate): the gradient of the loss with respect to each (stream, layer) step's gate value a, step 0.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

p = argparse.ArgumentParser()
for k in ("tree", "folder", "master", "out"):
    p.add_argument(f"--{k}", required=True)
p.add_argument("--users", default="4745,2308")
p.add_argument("--chunk", type=int, default=256)
p.add_argument("--steps", type=int, default=3)
p.add_argument("--lr", type=float, default=3e-3)
p.add_argument("--optimizer", choices=("stock", "gates"), default="stock")
p.add_argument("--per-step", action="store_true")
p.add_argument("--device", default="cuda")
p.add_argument("--runner-hooks", type=float, default=None)
p.add_argument("--seed-offset", type=int, default=0)
p.add_argument("--force-eval", action="store_true", help="explicit eval-mode forward (P3 reference)")
args = p.parse_args()

TREE = Path(args.tree).resolve()
FOLDER = Path(args.folder).resolve()
sys.path.insert(0, str(TREE))
os.chdir(TREE)
protocol = json.loads((FOLDER / "protocol.json").read_text())
os.environ["GPU_BATCH1_DATA_PATH"] = protocol["dataset_path"]
os.environ["CUBLAS_WORKSPACE_CONFIG"] = protocol["execution_mode"]["CUBLAS_WORKSPACE_CONFIG"]
import torch  # noqa: E402

torch.use_deterministic_algorithms(True)


def sha(t):
    return hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()[:16]


def main():
    from concurrent.futures import ThreadPoolExecutor
    from expertium.variants import build
    from scripts.expertium_options import CatchUp
    from scripts.gpu_r01_prefetch import training_batches
    from rwkv.train_rwkv import ADAMW_BETAS, ADAMW_EPS, CLIP
    device = torch.device(args.device)
    options = json.loads((FOLDER / "decay.json").read_text())["options"]
    options = {k: v for k, v in options.items() if k not in ("packed_ipc",)}
    options["chunk_reviews"] = args.chunk
    if device.type == "cuda":   # the trainer's kernel setup (scripts/gpu_r01_training.run_case)
        from rwkv.model import exact_index, nvrtc
        torch.set_num_threads(4)
        nvrtc.register()
        nvrtc.set_checkpoint_length(32)
        nvrtc.set_raw_pointer_launch(False)
        nvrtc.set_stream_launch(options.get("stream_launches", False))
        nvrtc.set_driver_launch(options.get("driver_launch", False))
        exact_index.set_shared_orders(options.get("shared_shift_orders", False))
        nvrtc.set_max_timesteps(4 * args.chunk)
    users = [int(u) for u in args.users.split(",")]
    rows = [{"user_id": u, "available_reviews": r["available_reviews"], "train_range": r["train_range"],
             "validation_range": r["validation_range"]} for u in users
            for r in [next(x for x in protocol["rows"] if x["user_id"] == u)]] if all(
        any(x["user_id"] == u for x in protocol["rows"]) for u in users) else None
    if rows is None:
        counts = json.loads(Path("/mnt/bulk/ML/anki-rwkv-work/anki-rwkv/artifacts/full-run/run-8k-20261013/run.json").read_text())["review_counts"]
        rows = [{"user_id": u, "available_reviews": counts[str(u)], "train_range": [0, counts[str(u)]],
                 "validation_range": [0, counts[str(u)]]} for u in users]
    with ThreadPoolExecutor(max_workers=1) as pool:
        items = list(training_batches(rows, args.chunk, options["training_seed"], pool, options, None, 2))
    model = build(options["architecture"]).float()
    model.load_state_dict(torch.load(args.master, map_location="cpu", weights_only=True), strict=True)
    model = model.to(device)
    catch_up = CatchUp(options, {"lr_schedule": {"peak": args.lr, "warmup_updates": 1, "decay_start": 1.0,
                                                "decay_end": 1.0}}, rows)
    catch_up.load_teacher(device, torch.float32)
    gates = [n for n, _ in model.named_parameters() if n.startswith("ex03_gate")]
    if args.optimizer == "stock":
        optimizer = catch_up.optimizer(model)
    else:
        params = [q for n, q in model.named_parameters() if q.requires_grad]
        if sorted(n for n, q in model.named_parameters() if q.requires_grad) != sorted(gates):
            raise SystemExit("trainable parameters are not exactly the gates")
        optimizer = torch.optim.AdamW(params, lr=args.lr, betas=ADAMW_BETAS, eps=ADAMW_EPS, weight_decay=0.0)
    trace = []
    if args.per_step:
        if not os.environ.get("RWKV_NO_JIT"):
            raise SystemExit("--per-step needs RWKV_NO_JIT=1 (eager modules)")
        from expertium.model import variant_model

        def traced(m, i, x_in, x_out):
            a = m.ex03_gate_c[i] * 1.0
            if m.ex03_mode == "G2":
                a = a + torch.matmul(x_in.float(), m.ex03_gate_w[i])
                a.retain_grad(); trace.append((i, a)); a_use = a.unsqueeze(-1)
            else:
                a.retain_grad(); trace.append((i, a)); a_use = a
            y = x_out.float()
            return (y + a_use * (y - x_in.float())).to(x_out.dtype)
        variant_model.ex03_gate = traced
    if args.runner_hooks is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import ex04_run
        ex04_run.install(args.runner_hooks)
    names = [n for n, _ in model.named_parameters()]
    steps, per_user, done = [], {}, 0
    for row, item in items:
        u = row["user_id"]
        per_user[u] = per_user.get(u, 0) + 1
        if per_user[u] > args.steps:
            continue
        batch = item.batch.to(device)
        model.eval() if args.force_eval else model.train()
        model.zero_grad(set_to_none=True)
        trace.clear()
        torch.manual_seed(item.seed + args.seed_offset)
        catch_up.carry.attach(item, batch, u)
        t0 = time.perf_counter()
        stats = catch_up.loss(model, batch, done, (u, item.offset, item.reviews, item.seed), batch.labels)
        training_after = bool(model.training)
        with torch.no_grad():
            lab = batch.labels.double(); y = lab[:, :, 2]; imm = lab[:, :, 6] * lab[:, :, 4]
            p_imm = stats.p_imm.double().clamp(1e-5, 1 - 1e-5)
            recomputed = float(((-(y * torch.log(p_imm) + (1 - y) * torch.log(1 - p_imm))) * imm).sum() / imm.sum())
        stats.average_loss.backward()
        params = dict(model.named_parameters())
        h = hashlib.sha256()
        with_grad = 0
        for n in names:
            if params[n].grad is not None:
                h.update(params[n].grad.detach().contiguous().cpu().numpy().tobytes())
                with_grad += 1
        record = {"user": u, "offset": item.offset, "reviews": item.reviews,
                  "loss": float(stats.average_loss.detach()), "loss_hex": float(stats.average_loss.detach()).hex(),
                  "start_sha256": sha(batch.start), "grad_sha256": h.hexdigest()[:16], "params_with_grad": with_grad,
                  "recomputed_binary_ll": recomputed, "training_flag_after_loss": training_after, "seed_offset": args.seed_offset}
        if gates:
            record["gate_grads"] = {n: params[n].grad.detach().cpu().flatten().tolist() if params[n].grad is not None else None
                                    for n in gates}
            record["gate_grads_finite"] = all(params[n].grad is not None and bool(torch.isfinite(params[n].grad).all()) for n in gates)
        if trace:
            steps_seen, per_step, last = [], [], None
            for i, a in trace:   # consecutive calls of one stream = the splits of one layer step (streams alternate)
                if i != last:
                    steps_seen.append(i); per_step.append(0.0); last = i
                per_step[-1] += float(a.grad.abs().sum()) if a.grad is not None else 0.0
            layers = [layer for _, layer in model.layer_steps]
            record["per_layer_step_abs_grad"] = [{"stream": s, "layer": layers[k] if k < len(layers) else None, "abs_grad_a": g}
                                                 for k, (s, g) in enumerate(zip(steps_seen, per_step))]
            record["layer_steps"] = [list(x) for x in model.layer_steps]
        norm = torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], CLIP)
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        optimizer.step()
        done += item.reviews
        record.update(grad_norm=float(norm), seconds=round(time.perf_counter() - t0, 2),
                      weights_finite=all(bool(torch.isfinite(q).all()) for q in model.parameters()))
        steps.append(record)
    out = {"tree": str(TREE), "gates": os.environ.get("EX03_GATES", "(unset)"), "ex04_loss": os.environ.get("EX04_LOSS", "(unset)"),
           "runner_hooks": args.runner_hooks, "seed_offset": args.seed_offset, "force_eval": args.force_eval, "jit": not os.environ.get("RWKV_NO_JIT"),
           "master": args.master, "users": users, "chunk": args.chunk, "optimizer": args.optimizer, "device": str(device),
           "steps": steps}
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"gates": out["gates"], "steps": len(steps), "first_loss_hex": steps[0]["loss_hex"] if steps else None}))


if __name__ == "__main__":
    main()
