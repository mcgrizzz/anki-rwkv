#!/usr/bin/env python
"""EX08 report only: adapter output size |delta| / |h| on the curve rows of training users (eval mode, fp32), and the
training-loss trajectories of the three arms (last 10% of phase B). usage: ex08_adapter_stats.py --train DIR --gpu-dir DIR --out J"""
import argparse, json, os, sys
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("--train", required=True); ap.add_argument("--gpu-dir", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--users", default="5944,9348"); a = ap.parse_args()
RUN = "/mnt/bulk/ML/anki-rwkv-work/wt/ex08-run"; sys.path.insert(0, RUN); os.chdir(RUN)
import torch
from expertium import variants
from scripts.sm195_train import load_user
res = {"adapter_output": {}, "training_loss_last_10pct_phase_b": {}}
for arm, arch in (("fin", "w64-ex08f"), ("tap", "w64-ex08t")):
    m = variants.build(arch); m.load_state_dict(torch.load(f"{a.train}/ex08-{arm}/master.pth", weights_only=True)); m.eval()
    ratios = []
    for u in [int(x) for x in a.users.split(",")]:
        _, b, _ = load_user((u, 40960, 2025))
        lab = b.labels.reshape(-1, b.labels.shape[-1]).float()
        rows = torch.nonzero((lab[:, 4] == 1) & (lab[:, 6] == 0)).squeeze(-1)
        with torch.no_grad():
            start = b.start.float()
            if m.zero_features_on:
                start = start.index_fill(-1, torch.tensor(m.zero_features), 0.0)
            x = m._interleaved_streams(m.features2card(start), b.sub_gather, b.sub_gather_lens, b.time_shift_selects, b.skips)
            taps = [m._ex08_store.pop(k) for k in m.ex08_tap_steps]; m._ex08_store.clear()
            h = m.prehead_norm(x)
            d = m.ex08_adapter(taps)
            ratios.append((d[rows].norm(dim=-1) / h[rows].norm(dim=-1)))
    r = torch.cat(ratios)
    res["adapter_output"][arm] = {"rows": int(r.numel()), "median_ratio": float(r.median()), "p90_ratio": float(r.quantile(0.9)),
                                  "max_ratio": float(r.max()),
                                  "fc2_weight_absmax": float(m.ex08_adapter.fc2.weight.abs().max())}
for arm in ("ctl", "fin", "tap"):
    lines = [json.loads(l) for l in open(f"{a.gpu_dir}/train-ex08-{arm}.out") if l.startswith("{\"phase\": \"B\"")]
    tail = lines[int(0.9 * len(lines)):]
    res["training_loss_last_10pct_phase_b"][arm] = {"log_lines": len(tail), "instant_ce": sum(l["ce"] for l in tail) / len(tail),
                                                    "curve": sum(l["curve"] for l in tail) / len(tail)}
Path(a.out).write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps(res, indent=1))
