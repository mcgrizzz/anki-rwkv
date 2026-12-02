#!/usr/bin/env python
"""EX03: the trainer entry. `scripts/expertium_decay.py` of the run tree (EX03_CODE, branch local-ex03-run), with
two hooks installed in this process only, and no source file of the run tree edited at run time:
  - CatchUp.optimizer: a fresh AdamW over the trainable parameters, which must be exactly the arm's gate parameters
    (the model freezes everything else when EX03_GATES is set); betas and eps are the trainer's AdamW constants
    (rwkv.train_rwkv.ADAMW_BETAS, ADAMW_EPS); weight_decay 0;
  - CatchUp.loss: + lam * sum(gate^2) / 2 (float32) on every update's mean loss (decay.json "ex03.lam"; 0 = no term).
The learning rate schedule, gradient clipping (rwkv.train_rwkv.CLIP on the master gradients), KD replay targets,
state carry and every other option are the trainer's own, from the folder's decay.json / protocol.json.

  cd <run tree>; EX03_GATES=G1 python -X utf8 <this file> smoke|run|stop --out artifacts/small-model/<folder>
"""
import json
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(os.environ.get("EX03_CODE", "/mnt/bulk/ML/anki-rwkv-work/wt/ex03-run")).resolve()
GATES = {"G1": ["ex03_gate_c"], "G2": ["ex03_gate_c", "ex03_gate_w"]}


def main():
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1])
    out = out if out.is_absolute() else CODE / out
    ex03 = json.loads((out / "decay.json").read_text())["ex03"]
    arm, lam = ex03["arm"], float(ex03["lam"])
    if os.environ.get("EX03_GATES", "") != arm:
        raise SystemExit(f"EX03_GATES={os.environ.get('EX03_GATES', '')!r} but {out.name} is arm {arm}")
    dirty = subprocess.run(["git", "-C", str(CODE), "status", "--porcelain", "rwkv", "scripts", "expertium"],
                           capture_output=True, text=True).stdout.strip()
    if dirty and argv[0] != "stop":
        raise SystemExit(f"run tree has source edits:\n{dirty}")
    os.chdir(CODE)
    sys.path.insert(0, str(CODE))
    import torch
    from rwkv.train_rwkv import ADAMW_BETAS, ADAMW_EPS
    from scripts import expertium_options

    def optimizer(self, master):
        trainable = [(n, p) for n, p in master.named_parameters() if p.requires_grad]
        names = sorted(n for n, _ in trainable)
        if names != sorted(GATES[arm]):
            raise RuntimeError(f"EX03 {arm}: trainable parameters {names} are not exactly the gates {GATES[arm]}")
        print(f"[ex03] {arm}: AdamW over {names} ({sum(p.numel() for _, p in trainable)} values), "
              f"betas {ADAMW_BETAS}, eps {ADAMW_EPS}, weight_decay 0, lam {lam:g}", flush=True)
        return torch.optim.AdamW([p for _, p in trainable], lr=0.0, betas=ADAMW_BETAS, eps=ADAMW_EPS, weight_decay=0.0)

    original_loss = expertium_options.CatchUp.loss
    depth = [0]

    def loss(self, model, batch, reviews_done, key=None, labels=None):
        depth[0] += 1   # CatchUp.loss re-enters itself once under the state-carry context: add the term once
        try:
            stats = original_loss(self, model, batch, reviews_done, key, labels)
        finally:
            depth[0] -= 1
        if lam and depth[0] == 0 and stats is not None:
            reg = sum((p.float() ** 2).sum() for n, p in model.named_parameters() if n.startswith("ex03_gate"))
            stats = stats._replace(average_loss=stats.average_loss + 0.5 * lam * reg)
        return stats

    expertium_options.CatchUp.optimizer = optimizer
    expertium_options.CatchUp.loss = loss
    sys.argv = [str(CODE / "scripts" / "expertium_decay.py")] + argv
    from scripts import expertium_decay
    return expertium_decay.main()


if __name__ == "__main__":
    sys.exit(main())
