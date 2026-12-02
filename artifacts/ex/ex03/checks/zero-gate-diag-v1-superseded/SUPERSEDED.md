# SUPERSEDED: zero-gate diagnostic v1 (commit 9e9b97f6), withdrawn

The v1 comparison loop (`ex03_zero_gate_diag_v1_superseded.py`) ran train mode and then eval mode on each window, for each model, through **the same carried-state object**. `StateCarry.attach` resets the table on a user change, not on a mode change. So:
- the eval pass started from a state that had already processed the current window in train mode;
- the next window's train pass inherited that mixed train/eval history.

Found by the independent review. Every comparison in `windows.jsonl` / `summary.json` here is therefore invalid, and the conclusions drawn from it in REVIEW.md §7.3 (9e9b97f6) are **withdrawn**:
- the training-objective gains;
- the dropout-free binary instant regressions;
- the "about 600 times smaller than the decline" explanation.

Still valid: the harness validations in `diagnostic.json` that used a single mode from a fresh state (update 1 bitwise, snapshot → next update bitwise with the L2 term), `ref-7552.json`, the trainer resume tests, and `jit-probe.json` / `probe.json` (fresh state per run). They are repeated in v2.

The corrected diagnostic (v2: an independent context per model × mode, plus a loop validation) is in `../zero-gate-diag-v2/`.
