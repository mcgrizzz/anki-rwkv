#!/usr/bin/env python
"""EX08 CPU proofs P1-P8 (artifacts/ex/ex08/design.md section 6). CPU only.

  probe   (run inside a tree)  head outputs, loss and gradients of the trainer's model for given users (eval and train
          mode, fixed seeds) -> .pt
  cpu     orchestrates P1-P8 and writes check-cpu.json

usage: ex08_check.py cpu --base MASTER --run TREE --stock TREE --users U1,U2 --eval-user U --data-out DIR --out J
"""
import argparse
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

PY = sys.executable
HERE = Path(__file__).resolve()


def batch_for(root, user, max_reviews, seed):
    sys.path.insert(0, str(root))
    from scripts.sm195_train import load_user   # SM189's worker, verbatim in both trees
    _, batch, n = load_user((user, max_reviews, seed))
    return batch


def build(root, builder, base, arm, arch):
    sys.path.insert(0, str(root))
    import torch
    if builder == "sm195":
        from scripts.sm195_train import build as b
        master, model, _ = b(base, "ctl", torch.device("cpu"), arch)
    else:
        from scripts.ex08_train import build as b
        master, model, _ = b(base, arm, torch.device("cpu"), arch)
    return master, model


def run_model(model, batch, mode, seed=777):
    import torch
    batch = dataclasses.replace(batch, start=batch.start.to(model.features2card[0].weight.dtype))
    model.train() if mode == "train" else model.eval()
    torch.manual_seed(seed)
    outs = model.forward_batch_variant(batch.start, batch.sub_gather, batch.sub_gather_lens, batch.time_shift_selects,
                                       batch.skips, batch.num_data)
    outs = [o.detach().float().clone() for o in outs]
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed)
    st = model.get_loss(batch)
    st.average_loss.backward()
    grads = {k: p.grad.detach().float().clone() for k, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    return {"outs": outs, "loss": float(st.average_loss.detach()), "ahead": float(st.ahead_avg.detach()),
            "imm": float(st.imm_avg.detach()), "grads": grads}


def cmd_probe(a):
    import torch
    root = Path(a.root)
    os.chdir(root)
    res = {}
    for u in [int(x) for x in a.users.split(",")]:
        batch = batch_for(root, u, a.max_reviews, 2025)
        for mode in ("eval", "train"):
            master, model = build(root, a.builder, a.base, a.arm, a.arch)
            res[(u, mode)] = run_model(model, batch, mode)
    torch.save(res, a.out)


def same(x, y):
    import torch
    return x.shape == y.shape and torch.equal(x, y)


def compare(ra, rb, base_only=True):
    """Bitwise: outputs, losses, gradients of the base parameters (those present in both)."""
    out = {}
    for key in ra:
        a_, b_ = ra[key], rb[key]
        g = [k for k in a_["grads"] if k in b_["grads"]] if base_only else list(a_["grads"])
        out[f"{key[0]}/{key[1]}"] = {
            "outputs_equal": all(same(x, y) for x, y in zip(a_["outs"], b_["outs"])),
            "loss_equal": a_["loss"] == b_["loss"] and a_["ahead"] == b_["ahead"] and a_["imm"] == b_["imm"],
            "grads_equal": all(same(a_["grads"][k], b_["grads"][k]) for k in g) and len(g) > 0,
            "grads_compared": len(g)}
    out["pass"] = all(v["outputs_equal"] and v["loss_equal"] and v["grads_equal"] for v in out.values()
                      if isinstance(v, dict))
    return out


def probe(tree, builder, arm, arch, a, name):
    path = Path(a.data_out) / f"probe-{name}.pt"
    import torch
    if path.exists():   # a completed probe of this run (CPU, deterministic) is reused
        return torch.load(path, weights_only=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", SM179_INPUTS="session", PYTORCH_JIT="0", RWKV_NO_JIT="1")
    subprocess.run([PY, str(HERE), "probe", "--root", tree, "--builder", builder, "--arm", arm, "--arch", arch,
                    "--base", a.base, "--users", a.users, "--max-reviews", str(a.max_reviews), "--out", str(path)],
                   check=True, env=env, cwd=tree)
    import torch
    return torch.load(path, weights_only=False)


def fp32_model(arch, base, fc2_seed=None):
    import torch
    from expertium import variants
    m = variants.build(arch)
    sd = torch.load(base, map_location="cpu", weights_only=True)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith("ex08_adapter.") for k in missing)
    if fc2_seed is not None:
        g = torch.Generator().manual_seed(fc2_seed)
        with torch.no_grad():
            m.ex08_adapter.fc2.weight.copy_(torch.randn(m.ex08_adapter.fc2.weight.shape, generator=g) * 0.05)
            m.ex08_adapter.fc2.bias.copy_(torch.randn(m.ex08_adapter.fc2.bias.shape, generator=g) * 0.05)
    return m.eval()


def recompute_steps(m, x, b):
    """Independent per-step recomputation (SM117 Capture's non-exact loop, verbatim, snapshot after every step)."""
    import torch
    cur = torch.arange(x.size(0), dtype=torch.long)
    gathers, positions, targets = [], [], []
    for splits in b.sub_gather:
        sg, sp, stg, parts = [], [], [], []
        for split in splits:
            index = split.long()
            canonical = torch.where(index >= 0, cur.index_select(0, index.clamp(min=0)), torch.full_like(index, -1))
            keep = torch.nonzero(canonical >= 0).squeeze(-1)
            sg.append(canonical); sp.append(keep); stg.append(canonical.index_select(0, keep)); parts.append(canonical)
        gathers.append(sg); positions.append(sp); targets.append(stg)
        cur = torch.cat(parts)
    fg, fs, fp, ft = [], [], [], []
    for i in range(len(gathers)):
        sizes = [c.numel() for c in gathers[i]]
        offsets = [0]
        for s in sizes[:-1]:
            offsets.append(offsets[-1] + s)
        fg.append(torch.cat(gathers[i]).clamp(min=0)); fs.append(sizes)
        fp.append(torch.cat([k + o for k, o in zip(positions[i], offsets)])); ft.append(torch.cat(targets[i]))
    v0s = [[None] * len(s) for s in b.sub_gather]
    snaps = []
    for k, (i, layer) in enumerate(m.layer_steps):
        block = getattr(getattr(m.rwkv_modules, str(i)).blocks, str(layer))
        inputs = x.index_select(0, fg[i]).split(fs[i])
        outs = []
        for s, xs in enumerate(inputs):
            length = b.sub_gather_lens[i][s]
            x_in = xs.view(-1, length, m.d_model)
            v0_in = torch.empty_like(x_in) if layer == 0 else v0s[i][s]
            x_out, v0s[i][s] = block.forward(x_in, v0_in, b.time_shift_selects[i][s].view(-1, length),
                                             b.skips[i][s].view(-1, length))
            outs.append(x_out.reshape(-1, m.d_model))
        x = x.index_copy(0, ft[i], torch.cat(outs).index_select(0, fp[i]))
        snaps.append(x)
    return snaps


def x0_of(m, b):
    import torch
    start = b.start.float()
    if m.zero_features_on:
        start = start.index_fill(-1, torch.tensor(m.zero_features, dtype=torch.long), 0.0)
    return m.features2card(start)


def cmd_cpu(a):
    import torch
    rep = {"base": a.base, "users": a.users, "max_reviews": a.max_reviews}
    Path(a.data_out).mkdir(parents=True, exist_ok=True)
    # P1 flag off = stock (the unmodified run tree vs the EX08 run tree, same builder)
    stock = probe(a.stock, "sm195", "ctl", "w64", a, "stock-w64")
    run = probe(a.run, "sm195", "ctl", "w64", a, "run-w64")
    rep["P1_flag_off_equals_stock"] = compare(stock, run, base_only=False)
    # P2 step zero = base (EX08 builder: ctl, fin, tap)
    ctl = probe(a.run, "ex08", "ctl", "w64", a, "ex08-ctl")
    rep["P2_ctl_builder_equals_stock"] = compare(stock, ctl, base_only=False)
    for arm in ("fin", "tap"):
        r = probe(a.run, "ex08", arm, "w64", a, f"ex08-{arm}")
        c = compare(ctl, r)
        adapter_grads = {k: float(v.abs().max()) for k, v in r[next(iter(r))]["grads"].items() if k.startswith("ex08_")}
        c["adapter_grad_absmax_first_key"] = adapter_grads
        rep[f"P2_step_zero_{arm}_equals_ctl"] = c
    # in-process checks on the EX08 run tree (fp32, eval)
    sys.path.insert(0, a.run); os.chdir(a.run)
    from expertium import variants
    states = {}
    for arch in ("w64", "w64-ex08f", "w64-ex08t"):   # same seed -> the RNG state after building must not depend on EX08
        torch.manual_seed(2025)
        variants.build(arch)
        states[arch] = torch.random.get_rng_state()
    rep["P2_build_leaves_global_rng"] = all(torch.equal(states["w64"], states[k]) for k in ("w64-ex08f", "w64-ex08t"))
    u = int(a.users.split(",")[0])
    b = batch_for(Path(a.run), u, a.max_reviews, 2025)
    # P3 taps
    p3 = {}
    for arch in ("w64-ex08f", "w64-ex08t"):
        m = fp32_model(arch, a.base)
        with torch.no_grad():
            x0 = x0_of(m, b)
            xf = m._interleaved_streams(x0, b.sub_gather, b.sub_gather_lens, b.time_shift_selects, b.skips)
            store = dict(m._ex08_store); m._ex08_store.clear()
            snaps = recompute_steps(m, x0, b)
        last = {s: k for k, (s, _) in enumerate(m.layer_steps)}
        p3[arch] = {"taps": m.ex08_tap_steps, "layer_steps": [list(m.layer_steps[k]) for k in m.ex08_tap_steps],
                    "each_tap_is_last_step_of_its_stream": all(last[m.layer_steps[k][0]] == k for k in m.ex08_tap_steps),
                    "taps_equal_recomputation": all(torch.equal(store[k], snaps[k]) for k in m.ex08_tap_steps),
                    "final_equals_recomputation": torch.equal(xf, snaps[-1]),
                    "stored": sorted(store)}
    p3["pass"] = all(v["each_tap_is_last_step_of_its_stream"] and v["taps_equal_recomputation"]
                     and v["final_equals_recomputation"] and v["stored"] == sorted(v["taps"]) for v in p3.values())
    rep["P3_taps"] = p3

    def fwd(m, start=None):
        with torch.no_grad():
            return [o.clone() for o in m.forward_batch_variant(b.start if start is None else start, b.sub_gather,
                                                                 b.sub_gather_lens, b.time_shift_selects, b.skips,
                                                                 b.num_data)]
    # P4 curve only; P5 causality
    p4, p5 = {}, {}
    for arch in ("w64-ex08f", "w64-ex08t"):
        z, nz = fp32_model(arch, a.base), fp32_model(arch, a.base, fc2_seed=11)
        oz, on = fwd(z), fwd(nz)
        names = ["ahead_logits", "w", "w_log_p", "p_logits", "s_raw", "d_raw"]
        p4[arch] = {n: {"equal": torch.equal(x, y), "max_abs_diff": float((x - y).abs().max())}
                    for n, x, y in zip(names, oz, on)}
        p4[arch]["pass"] = (p4[arch]["p_logits"]["equal"] and not p4[arch]["w"]["equal"]
                            and not p4[arch]["s_raw"]["equal"] and not p4[arch]["d_raw"]["equal"])
        n = b.start.shape[1] if b.start.dim() == 3 else b.start.shape[0]
        cut = n // 2
        g = torch.Generator().manual_seed(5)
        pert = b.start.clone().float()
        if pert.dim() == 3:
            pert[:, cut:] += torch.randn(pert[:, cut:].shape, generator=g)
        else:
            pert[cut:] += torch.randn(pert[cut:].shape, generator=g)
        op = fwd(nz, pert)
        p5[arch] = {"rows": n, "cut": cut,
                    "before_cut_equal": all(torch.equal(x.reshape(-1, *x.shape[2:])[:cut] if x.dim() > 2 else x,
                                                         y.reshape(-1, *y.shape[2:])[:cut] if y.dim() > 2 else y)
                                            for x, y in zip(on, op) if x.dim() > 1),
                    "after_cut_changed": not torch.equal(on[1], op[1])}
        p5[arch]["pass"] = p5[arch]["before_cut_equal"] and p5[arch]["after_cut_changed"]
    p4["pass"] = all(v["pass"] for v in p4.values() if isinstance(v, dict) and "pass" in v)
    p5["pass"] = all(v["pass"] for v in p5.values() if isinstance(v, dict))
    rep["P4_curve_only"] = p4
    rep["P5_causality"] = p5
    # P6 row alignment: curve-labelled rows are update rows (is_query 0); their label time is the labelled review's
    # show-time elapsed floor(max(elapsed_seconds - duration / 1000, 0)) from the revlog; where the labelled review has a
    # query row (in the batch window), that query row comes after the curve row. (Query rows carry no label time.)
    import math
    import pandas as pd
    from scripts import compress_common as cc
    rev = pd.read_parquet(cc.data_path() / "revlogs" / f"user_id={u}", columns=["elapsed_seconds", "duration"])
    lab = b.labels.reshape(-1, b.labels.shape[-1]).float()
    th = b.label_review_th.reshape(-1).long()
    curve_rows = torch.nonzero((lab[:, 4] == 1) & (lab[:, 6] == 0)).squeeze(-1).tolist()
    query_rows = torch.nonzero((lab[:, 4] == 1) & (lab[:, 6] == 1)).squeeze(-1).tolist()
    qpos = {int(th[r]): r for r in query_rows}
    es, du = rev["elapsed_seconds"].to_numpy(), rev["duration"].to_numpy()
    want = lambda L: float(math.floor(max(es[L - 1] - du[L - 1] / 1000.0, 0)))
    time_ok = sum(1 for r in curve_rows if float(lab[r, 0]) == want(int(th[r])))
    with_q = [r for r in curve_rows if int(th[r]) in qpos]
    rep["P6_row_alignment"] = {
        "curve_rows": len(curve_rows), "query_rows": len(query_rows),
        "curve_label_time_equals_show_time_elapsed": time_ok,
        "curve_rows_whose_labelled_review_has_a_query_row": len(with_q),
        "query_row_after_curve_row": sum(1 for r in with_q if qpos[int(th[r])] > r),
        "pass": time_ok == len(curve_rows) and all(qpos[int(th[r])] > r for r in with_q) and len(with_q) == len(query_rows)}
    # P8 scorer: w8 names include the adapter; CPU fp32 scorer row = model loss, non-zero adapter
    from scripts import compress_quant as cq
    p8 = {}
    for arch, tag in (("w64-ex08f", "af"), ("w64-ex08t", "at")):
        m = fp32_model(arch, a.base, fc2_seed=11)
        path = Path(a.data_out) / f"p8-{tag}.pth"
        torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, path)
        names = cq.linear_weight_names(m.state_dict())
        rows = Path(a.data_out) / f"p8-{tag}-rows.jsonl"
        rows.unlink(missing_ok=True)
        uf = Path(a.data_out) / "p8-user.json"; uf.write_text(json.dumps({"users": [a.eval_user]}))
        # the scorer's WKV kernels need CUDA even at fp32: the scorer runs on the GPU of the ticket (EX_GPU)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("EX08_SCORER_GPU", "0"), SM179_INPUTS="session",
                   PYTORCH_JIT="0")
        for k in ("RWKV_DELETED_CARDS", "EXPERTIUM_END_TO_START", "SM11_INPUTS", "SM189_ZERO_GATE", "SM189_WRITERS"):
            env.pop(k, None)
        subprocess.run([PY, "-X", "utf8", "scripts/small_model_heldout.py", "--pool", "732", "--users-file", str(uf),
                        "--model", f"{tag}=expertium:{arch}:{path}", "--only", f"{tag}/fp32", "--inputs", "e2s-query",
                        "--split-existing", "--deleted-cards", "neighbour", "--nonfinite-rows", "--time-limit", "1800",
                        "--out", str(rows)], check=True, env=env, cwd=a.run,
                       stdout=open(Path(a.data_out) / f"p8-{tag}.log", "w"), stderr=subprocess.STDOUT)
        row = [json.loads(l) for l in open(rows) if "curve_log_loss" in l][0]
        eb = batch_for(Path(a.run), a.eval_user, 0, 2025)
        r = run_model(m, eb, "eval")
        p8[arch] = {"adapter_weights_quantized_by_w8": [n for n in names if n.startswith("ex08_adapter.")],
                    "scorer_curve_log_loss": row["curve_log_loss"], "model_curve_loss": r["ahead"],
                    "scorer_rating_ce": row["instant_rating_cross_entropy"], "model_instant_ce": r["imm"],
                    "curve_abs_diff": abs(row["curve_log_loss"] - r["ahead"]),
                    "instant_abs_diff": abs(row["instant_rating_cross_entropy"] - r["imm"])}
        p8[arch]["pass"] = (len(p8[arch]["adapter_weights_quantized_by_w8"]) == 2 and p8[arch]["curve_abs_diff"] <= 1e-6
                            and p8[arch]["instant_abs_diff"] <= 1e-6)
        p8[arch]["note"] = "scorer on the GPU (fp32 weights and state), model loss on the CPU (fp32)"
    p8["pass"] = all(v["pass"] for v in p8.values() if isinstance(v, dict))
    rep["P8_scorer"] = p8
    rep["pass_P1_P6_P8"] = all(rep[k]["pass"] for k in rep if k.startswith(("P1", "P2_ctl", "P2_step", "P3", "P4", "P5",
                                                                            "P6", "P8"))) and rep["P2_build_leaves_global_rng"]
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({k: (v.get("pass") if isinstance(v, dict) else v) for k, v in rep.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("probe")
    for k in ("root", "builder", "arm", "arch", "base", "users", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--max-reviews", type=int, default=3000)
    p = sub.add_parser("cpu")
    for k in ("base", "run", "stock", "users", "data-out", "out"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--eval-user", type=int, default=4676)
    p.add_argument("--max-reviews", type=int, default=3000)
    a = ap.parse_args()
    {"probe": cmd_probe, "cpu": cmd_cpu}[a.cmd](a)


if __name__ == "__main__":
    main()
