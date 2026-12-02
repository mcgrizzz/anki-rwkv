# EX04: per-stream constant gates (G1) on a frozen release Small, trained without dropout on hard-label binary instant LogLoss

Pre-registered design. It is committed before any EX04 code, training or scoring. Author: mcgrizzz (fork of JSchoreels/anki-rwkv), with an AI agent (Claude), 2026-12-02, following the owner's specification after the EX03 review.

## Question and scope

Do five per-stream constant output gates, added to the frozen release Small and trained **without dropout** on **hard-label binary instant LogLoss** (no distillation, no four-rating objective), lower held-out binary instant LogLoss by at least 0.05% without a curve-head regression?

The recipe is a **combined candidate**. It changes two things relative to EX03 at once: dropout off, and objective aligned with the evaluation metric. A difference from EX03, in either direction, therefore cannot be attributed to either change; EX04 does not test which one matters. EX03's effects under its own recipe were tiny (≤ 0.004% in-sample). They neither establish nor rule out a useful gain under this recipe.

## Model and gate (unchanged from EX03 A1 unless stated)

- **Backbone:** release Small two-head (SM118), `master.pth` sha256 `b4fe1175d25a7e6abff70e87ac0af1f4d76db9622d54f7cb53196fbf35117eb6`, **frozen**: every non-gate parameter has `requires_grad = False`, verified bitwise after training.
- **Gate (G1 only):** for every interleaved layer step l of stream s, `out_l = y_l + c_s (y_l − x_l)`. That is one scalar `c_s` per stream (card, deck, note, preset, user), shared across the stream's layer steps; 5 parameters, float32. Placement and code are EX03's (`expertium/model/variant_model.ex03_gate`, scorer and carried-state trainer paths).
- **Initialisation:** `c_s = 0`, so step zero is the release model exactly. The start checkpoint is EX03's G1 start (release + 5 zero gates, sha256 `b54bad7c75dc544baffbd7c8f9e43431964d0ed5f9d95c0132f51eef6b0bd55e`).
- **G2 is not part of EX04.**

## Training recipe

- **Path:** the release trainer path as in EX03 (`scripts/expertium_decay.py`), with the release Small manifest's options except where listed below:
  - one lane per user (`batch_chunks: 1`), 32,768-review windows;
  - **full-history forward context**: each later window starts from the previous window's carried state, at deploy precision (int8 card/note, fp16 others), detached; the gradient horizon is 32,768 reviews;
  - bf16 child with float32 master; gates kept float32;
  - show-time inputs, deleted cards `neighbour`, training seed 2025.
- **Dropout disabled throughout gate training.** Every training forward runs with the model in eval mode. In this model the training flag affects only the `torch.nn.Dropout` modules: there is no `self.training` or functional-dropout use in `expertium/model` or `rwkv/model`, and proof P3 checks this empirically.
- **Objective:**
  - The loss is the **hard-label binary instant LogLoss**: the mean, over the window's labelled query rows, of `BCE(clamp(1 − P(again), 1e-5, 1 − 1e-5), y)`, where y is the 0/1 recall label. This is the scorer's instant metric (`heldout_fast_metrics`), computed on all labelled query rows of the window.
  - There is **no** curve term, no four-rating cross-entropy and no distillation: the `distillation` option is removed, so there are no teacher targets. The curve head is guarded at selection and at the go rule only.
  - The loss is enabled by a new opt-in model flag (`EX04_LOSS=binary_instant`, read at construction). When unset, the original loss is unchanged (proof P1).
- **Regularisation:** L2 toward 0 on the gates, `lam · Σ c_s² / 2`, added to every update's mean loss. AdamW **weight_decay = 0**, fresh optimiser state, betas (0.9, 0.999), eps 1e-18 (the trainer's constants). Gradient clipping is the trainer's (norm 0.5 on the gate gradients). Clipping events are reported.
- **Schedule:** warm-up 0 → peak over 64 updates, then `one_minus_sin` to 0 over the whole pass. One pass over the users, 2,570 updates.
- **Training users:** SM171's 944 users (`users-train-sm171.json`, 67,310,673 reviews after the trainer's 14-review trim of user 5599), in `random.Random(171)` order, as in EX03. These are release-model training users (the backbone was trained on them).
- **Configurations (bounded; fixed here):** peak lr ∈ {3e-4, 3e-3} × lam ∈ {0, 1e-3}, i.e. 4 runs. Each completed run's final checkpoint is that configuration's checkpoint. There is no early stopping and no retraining.
- **Matched zero-gate control (Z), from the start:** the same configuration with **peak lr 0**, through the same trainer. The gates stay exactly 0, which is verified, and every update's loss is the zero-gate (A0) training loss on the identical batch. No dropout means no seed dependence, and the carried state is Z's own. For each configuration, the per-update paired difference (run − Z) is reported for every update along the training trajectory, with data loss and L2 term separated. The runner logs each update's gate values and L2 term.

## Identity, objective and gradient proofs (before training; GPU 0)

- **P1, flag off = stock.** With every EX04 variable unset, the EX04 run tree's training path equals the stock tree bitwise: loss, input and every gradient, on real updates (EX03's harness, 2 users × 3 updates). Scorer rows on the 8 Small check users are identical to the stock scorer.
- **P2, objective.**
  - With `EX04_LOSS=binary_instant`, the update's loss equals an independent recomputation from the same forward's `p_imm`, labels and query mask, within 1e-6 relative.
  - No teacher targets are loaded or used.
- **P3, dropout off.**
  - Under the runner's hook, the same window with two different dropout seeds gives **bitwise identical** loss and gate gradients.
  - That result equals an explicit eval-mode forward.
  - With the hook disabled (train mode), the losses differ, so the test is sensitive.
- **P4, gradients.** At step 0 (zero gates), ∂L/∂c_s is finite and non-zero for all 5 streams, and every one of the 13 layer steps' gate values gets a non-zero gradient (eager mode).
- **P5, zero control.** Z's first update loss equals A0's: both have zero gates, so it is the same computation. Z's final gates are exactly 0.
- **P6, runner smoke:** 2 users × 512 reviews per configuration type (lr > 0 and lr 0), through `ex04_run.py`.

The scoring path is EX03's: checked there for zero-gate identity, non-zero-gate trainer/scorer agreement on matched inputs, and gate-dump neutrality. `EX04_LOSS` affects only training: the scorer never sets it, and P1 covers the unset case.

## Selection (internal validation; frozen before any 732-set scoring)

- **Users:** EX03's 100 internal validation users (`artifacts/ex/ex03/users-val-ex03.json`, sha256 `9fc040c4…`, 7,062,705 reviews, separate label DB). They are release-model training users outside SM171's 944 and outside every EX evaluation set. **Previously examined:** they served for EX03's configuration selection (A0 + 8 EX03 configurations scored).
- **Scoring:** A0 (the release `master.pth`) and the 4 configurations, `w8+s8`, show-time inputs, GPU 0, EX03 scorer path.
- **Rule** (as EX03, with the metric now aligned):
  1. Feasible: review-weighted curve benchmark LogLoss ≤ A0's × (1 + 5e-4).
  2. Among feasible configurations, the best review-weighted **binary instant** benchmark LogLoss. The tie set is every feasible configuration within 1e-4 relative of it. From the tie set choose the smaller peak lr, then the larger lam.
  3. If none is feasible, EX04 is unsuccessful: no screen, no confirmation, and the guard is not relaxed.
- The selection (with all 5 validation results and Z's trajectory summary) is committed before any screen scoring.

## Evaluation and go rule (primary head: instant)

- **Screen:**
  - Set: the 732 set (`eval-users-732-fit.json`, 723 scored users).
  - **Previously examined:** EX01 screen (Small A0 and calibrations), EX03 screen (A0, G1, G2); EX02's 200-user pilot is a subset.
  - Scoring: A0 and the selected configuration, GPU 0, `w8+s8`, show-time inputs, with per-review dumps and the gate dump.
  - **Screen go:** instant Δ% CI upper < 0 **and** instant Δ% ≤ −0.05%, **and** curve Δ% point ≤ +0.05%.
- **Independent confirmation (only after a screen go; nothing refitted):**
  - Set: the held-out set `users-heldout-small-tiny.json` (765 listed, `--pool 1500`).
  - **Previously examined:** SM181/SM183/SM185 decisions (upstream), EX01 held-out confirmation and EX01 R3 replays (Small and Tiny, A0 and calibration arms).
  - It has **not** been used in any gate experiment or in any EX04 step before confirmation.
  - Scoring: A0 and the selected configuration.
  - **Confirmation go:** instant Δ% CI upper < 0 **and** instant Δ% ≤ −0.05%, **and** curve Δ% **CI upper** ≤ +0.05%.
- **Adoption candidate** = screen go **and** confirmation go. This is not an integration decision; any product integration is separate.
- **Statistics:** as EX03, review-weighted Δ%, paired user bootstrap (2,000 resamples, seed 0, 95% percentile), plus user-averaged Δ%, share of users improved, within-user AUC change, and EX01's slices.
- **Sealed:** the 500 final-test users are **not** used. They are sealed by project policy (`docs/ACCURACY_LOOP.md`).

## Reported regardless of outcome

- All 5 runs' per-update training loss, the paired run − Z differences along the trajectory (by tenth of the run and overall, data loss and L2 separated), gate trajectories, the lr at each snapshot, gradient norms and clipping counts.
- The backbone checked bitwise frozen after training.
- Validation results of all configurations vs A0.
- Effective multipliers 1 + c_s.
- Inference and storage cost (5 float32 parameters, no state).
- Limitations:
  - it is a combined recipe;
  - the training and validation users are release-training users;
  - the screen and confirmation cohorts were examined before;
  - one seed and one order;
  - training and scoring use different random id/day code draws.

## Compute (GPU 0 and GPU 1; estimate)

| Step | GPU-hours |
|---|---|
| Proofs and smokes | 0.2 |
| 5 training runs (about 44 min each; 3 rounds on 2 GPUs) | 3.7 |
| Validation scoring (A0 + 4, 100 users) | 0.2 |
| Screen (A0 + selected) | 0.45 |
| Confirmation (A0 + selected, conditional) | 0.6 |
| **Total** | **about 5.2; cap 6.5** |
