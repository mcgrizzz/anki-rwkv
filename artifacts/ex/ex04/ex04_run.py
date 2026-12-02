#!/usr/bin/env python
"""EX04: the trainer entry. `scripts/expertium_decay.py` of the run tree (EX04_CODE, branch local-ex04-run), with
hooks installed in this process only (no source file of the run tree edited at run time):
  - CatchUp.optimizer: a fresh AdamW over the trainable parameters, which must be exactly the 5 G1 gates
    (`ex03_gate_c`; the model freezes everything else when EX03_GATES=G1); betas / eps are the trainer's AdamW
    constants (rwkv.train_rwkv.ADAMW_BETAS, ADAMW_EPS); weight_decay 0. Peak lr 0 = the zero-gate control Z;
  - CatchUp.loss (install()):
      * dropout off: the model is put in eval mode before every training forward (the trainer calls train() before
        each update; in this model the training flag only switches torch.nn.Dropout);
      * + lam * sum(gate^2) / 2 (float32) on every update's mean loss (decay.json "ex04.lam"; 0 = no term);
      * one JSON line per update in <folder>/ex04-gates.jsonl: user, offset, the gate values used by that update's
        forward and its L2 term.
The loss itself is the model's EX04_LOSS=binary_instant (hard-label binary instant LogLoss); the folder has no
distillation option, so there are no teacher targets. Schedule, clipping, state carry and every other option are the
trainer's own, from the folder's decay.json / protocol.json.

  cd <run tree>; EX03_GATES=G1 EX04_LOSS=binary_instant python -X utf8 <this file> smoke|run|stop --out artifacts/small-model/<folder>
"""
import json
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(os.environ.get("EX04_CODE", "/mnt/bulk/ML/anki-rwkv-work/wt/ex04-run")).resolve()
GATES = ["ex03_gate_c"]


def install(lam, log_path=None):
    """Install the EX04 CatchUp.loss hook (also used by the proof harness ex04_updates.py)."""
    from scripts import expertium_options
    original_loss = expertium_options.CatchUp.loss
    depth = [0]
    log = open(log_path, "a") if log_path else None

    def loss(self, model, batch, reviews_done, key=None, labels=None):
        depth[0] += 1   # CatchUp.loss re-enters itself once under the state-carry context: act once, at the outer call
        try:
            if depth[0] == 1:
                model.eval()   # EX04: dropout off for every training forward
            stats = original_loss(self, model, batch, reviews_done, key, labels)
        finally:
            depth[0] -= 1
        if depth[0] == 0 and stats is not None:
            gates = [p for n, p in model.named_parameters() if n.startswith("ex03_gate")]
            reg = sum((p.float() ** 2).sum() for p in gates)
            if lam:
                stats = stats._replace(average_loss=stats.average_loss + 0.5 * lam * reg)
            if log is not None:
                log.write(json.dumps({"user": key[0] if key else None, "offset": key[1] if key else None,
                                      "c": [float(v) for v in gates[0].detach().float().cpu()],
                                      "l2_term": float(0.5 * lam * reg) if lam else 0.0}) + "\n")
                log.flush()
        return stats

    expertium_options.CatchUp.loss = loss
    return loss


def main():
    argv = sys.argv[1:]
    out = Path(argv[argv.index("--out") + 1])
    out = out if out.is_absolute() else CODE / out
    decay = json.loads((out / "decay.json").read_text())
    ex04 = decay["ex04"]
    lam = float(ex04["lam"])
    if os.environ.get("EX03_GATES", "") != "G1" or os.environ.get("EX04_LOSS", "") != "binary_instant":
        raise SystemExit("EX04 needs EX03_GATES=G1 and EX04_LOSS=binary_instant")
    if "distillation" in decay["options"]:
        raise SystemExit("EX04 folders have no distillation option")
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
        if names != GATES:
            raise RuntimeError(f"EX04: trainable parameters {names} are not exactly {GATES}")
        print(f"[ex04] G1: AdamW over {names} ({sum(p.numel() for _, p in trainable)} values), betas {ADAMW_BETAS}, "
              f"eps {ADAMW_EPS}, weight_decay 0, lam {lam:g}, peak lr {ex04['peak_lr']:g}; dropout off (eval-mode "
              f"forward); loss EX04_LOSS=binary_instant; no distillation", flush=True)
        return torch.optim.AdamW([p for _, p in trainable], lr=0.0, betas=ADAMW_BETAS, eps=ADAMW_EPS, weight_decay=0.0)

    expertium_options.CatchUp.optimizer = optimizer
    install(lam, out / ("ex04-gates-smoke.jsonl" if argv[0] == "smoke" else "ex04-gates.jsonl"))
    sys.argv = [str(CODE / "scripts" / "expertium_decay.py")] + argv
    from scripts import expertium_decay
    return expertium_decay.main()


if __name__ == "__main__":
    sys.exit(main())
