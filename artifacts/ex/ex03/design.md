# EX03: learned per-stream output gates on a frozen release backbone

Pre-registered design, committed before any EX03 code or training runs. Author: mcgrizzz (fork of JSchoreels/anki-rwkv), with an AI agent (Claude). Designed 2026-12-01 with the fork owner's review. Screen plus independent confirmation. Approved compute: at most 11.3 GPU-hours, including proofs, validation, scoring and the conditional confirmation; the context limitation below was accepted by the fork owner. Model: release Small two-head (SM118). Code: an opt-in gate module in `expertium/model/variant_model.py` (off: the original path, unchanged).

## Gate definition (from the code: a stream's output already contains its residuals, y = x + δ)

For stream s with input rows x (the rows it gathers from the previous stream's output) and output y = stream_s(x, state_s):

    out_s = y + a_s(x) · (y − x)

- **Constant gate (arm G1):** a_s(x) = c_s, one scalar per stream (5 parameters).
- **Input-dependent gate (arm G2):** a_s(x) = c_s + w_sᵀ x, one scalar per stream per row (5 × 65 parameters for d = 64).
- Initialization: c_s = 0, w_s = 0, so a_s = 0 and out_s = y + 0·(y − x) = y exactly: step zero is the release model.
- These are **output gates**: stream s still computes and still writes its own state every answered event; the gate only scales the δ that later streams and the heads see. a_s = −1 removes s's δ for that row; a_s > 0 amplifies it.
- Prediction-time information only: at a query row, x is built from the query row's features (the answer and answer duration columns are zeroed in query rows) and from earlier streams' outputs, which read states written by earlier answered events only; the current answer and its duration never reach a query-time gate input.

## Arms (all start from the release `master.pth`; same users, order, windows, schedule, seed, exposure, checkpoint rule)

- **A0, control:** the release model. With the backbone frozen and no gates, nothing trains, so the release checkpoint is the matched control (scored like the other arms). An ordinary backbone fine-tune belongs to the joint-training follow-up.
- **G1:** frozen backbone + 5 constant gates.
- **G2:** frozen backbone + 5 input-dependent gates.
- Joint backbone fine-tuning (gates + backbone, and its matched ordinary fine-tune control with the backbone trainable and no gates) is a separately specified follow-up, not part of EX03.

## Training

- Recipe: SM179's short cool-down shape run through the same trainer (`scripts/expertium_decay.py` path), on training users only (SM171's 944 users, `users-train-sm171.json`: whole users of `random.Random(171).shuffle` of the 8k split's 8,000 training users until 2^26 reviews, 67,310,687 raw reviews, 67,310,673 after the trainer's 14-review unlabelled tail of user 5599; disjoint from the 732 set and the held-out sets), one pass, `random.Random(171)` order, seed 2025, show-time inputs, deleted cards `neighbour`, the release recipe's KD replay targets (SM91s2, alpha 0.5).
- **Precision and context during training: the established training path, unchanged (option 1).** The forward/backward runs the release recipe's floating-point training recurrence (bf16 compute, float32 master weights) inside each 32,768-review window, with the strided-lane state carry of `scripts/state_carry_train.py`: the state carried between windows is stored at deploy precision (int8 card/note, fp16 others) and detached (truncated backpropagation; no gradient passes through int8 rounding). There is no simulated quantization and no surrogate gradient. Validation and evaluation use `w8+s8` (int8 weights and state) through the scorer, as for every release model; this training/evaluation precision difference is the release recipe's own and is reported. Context: windows of 32,768 reviews; a lane's first window starts from zero state, and a user with 16 or fewer windows (up to 524,288 reviews) has only lane starts, so training context is 32,768 reviews, not full history (scoring replays the full history). This is the release models' training regime; there is no reset every 128 reviews.
- Only gate parameters train: AdamW with **weight_decay = 0** (the explicit L2 term below is the only regularization), fresh state. Warm-up over 64 updates, then `one_minus_sin` to 0.
- **Autograd through the frozen backbone is required:** backbone parameters have `requires_grad = False`, but no computation or state on the path from a gate to later streams and the heads is detached, so upstream gates get gradients through everything they influence.
- **Gate precision:** gates in float32 (G1 20 bytes, G2 1,300 bytes of parameters, metadata aside); the backbone stays `w8+s8` at scoring. Gate quantization is not part of EX03.
- Data loss: the trainer's mean over the batch's labels. Regularization: L2 toward 0 (the identity) on gate parameters, `lam * Σθ² / 2` added to every update's mean loss: a fixed coefficient relative to the per-update mean loss. Cumulative regularization still grows with the number of updates, so it is not independent of training length.
- **Internal validation users:** `users-val-ex03.json`, 100 of the 8k split's training users outside SM171's 944 and outside every EX evaluation set (the 732 fit list, both held-out sets, SM143's pilot), 10 per history-length decile with `random.Random(303)`; 7,062,705 reviews. They are never used for gate optimization; the same split serves both arms.
- **Peak learning rate and lam, chosen jointly and separately for G1 and G2 on the internal validation users** (their parameter counts and conditioning differ), before any 732-set or held-out scoring:
  - Candidates (fixed here): peak learning rate {3e-4, 3e-3} × lam {0, 1e-3}: four full-length runs per arm, eight in all, with identical training users, order, seeds, exposure and schedule (only the learning rate and lam differ). The selected completed run is the arm's final checkpoint; nothing is retrained.
  - Selection on the internal validation users, scored like the evaluation (`w8+s8`, show-time inputs), A0 included:
    1. Feasibility first: a configuration is feasible if its review-weighted curve benchmark LogLoss is at most 0.05% (relative) above A0's on the validation users.
    2. Among feasible configurations, rank by review-weighted instant benchmark LogLoss. The tie set is every feasible configuration whose instant LogLoss is within 0.01% (relative: (L − L_best) / L_best ≤ 1e-4) of the best feasible one; from it choose the smaller learning rate, then the larger lam.
    3. If no configuration is feasible, the arm is reported as unsuccessful; the guard is not relaxed.
  - The selected configurations are frozen (committed) before any 732-set scoring.
- Checkpoint: the final one of the schedule for every arm (no selection on evaluation users).

## Identity and gradient proofs (before training; same GPU as scoring)

1. Flag off vs the stock tree: training-path loss, inputs and every gradient bitwise equal on real updates (SM179's C1 pattern) and scorer rows identical (EX01's check 2 pattern).
2. Flag on, gates zero: the first update's loss equals the stock loss bitwise; scorer rows on the 8 Small check users identical to the release rows (training path and recurrent scoring path on the same device).
3. Gate parameters receive finite, non-zero gradients at step zero (∂L/∂c_s = Σ ∂L/∂out_s · (y − x)).

## Evaluation and go rule

- Scoring: the EX01 scorer on GPU 0 for every arm (same device), `w8+s8`, show-time inputs.
- Screen: the 732 set (723 users). Confirmation: SM181's held-out 761/765 users, scored only for arms that pass the screen; nothing is refitted.
- **Primary head: instant** (proposal). Screen go for an arm vs A0: instant Δ% CI upper below 0 and Δ% ≤ −0.05%, and curve Δ% point ≤ +0.05%. Confirmation go: instant Δ% CI upper below 0 and Δ% ≤ −0.05%, and curve Δ% **CI upper ≤ +0.05%**. Go = screen go and confirmation go.
- Reported: both heads, within-user AUC, EX01's slices, gate distributions by slice and by stream as the effective multiplier 1 + a_s on the stream's δ, including how often it is negative (the stream's residual contribution reversed) (magnitude is not importance), inference cost (one dot product per row per stream for G2) and state cost (none added).
- A no go establishes no benefit under this frozen-backbone, short-schedule adaptation regime (32,768-review training context, as in the release recipe) only.

## Compute (estimate; GPU 0 and GPU 1, RTX PRO 6000 Blackwell Max-Q)

| Step | GPU-hours | Wall time |
|---|---|---|
| Identity and gradient proofs (GPU 0, the scoring GPU) | 0.2-0.3 | 0.3 h |
| Internal validation users' label DB (CPU) | 0 | under 0.5 h, overlaps the proofs |
| 8 training runs (2 arms × 4 configurations; 67.3M reviews each; SM118's recipe ran at 28,690 reviews/s on the RTX 5080, this card 1.1-1.8× slower: 40-65 min per run), 4 rounds of 2 runs on GPUs 0 and 1 | 5.3-8.7 | 2.7-4.3 h |
| Internal validation scoring (A0 + 8 checkpoints on 100 users, about 2-3 min each, GPU 0) | 0.3-0.5 | 0.4 h |
| 732 screen (A0, G1, G2; 16 min each, GPU 0) | 0.8 | 0.8 h |
| Confirmation on the held-out set (up to A0 + 2 arms, about 20 min each, GPU 0) | up to 1.0 | up to 1.0 h |
| **Total** | **about 7.6-11.3** | **about 5-7.3 h** |

All scoring that enters a comparison (validation, screen, confirmation) runs on GPU 0, so every arm is scored on the same device; training runs on both GPUs.

## Amendment A1 (2026-12-01, before any EX03 code): gates on Small's interleaved layer steps

Approved by the fork owner (option 1). The arms, parameter counts, learning-rate/lam grid, selection rules, go rules, internal validation users and the 11.3 GPU-hour budget are unchanged.

- **Why.** The release Small model runs its streams interleaved by layer (`expertium/variants.py` w64, `VariantSrsRWKV._interleaved_streams`): 13 layer steps, card0 deck0 note0 preset0 user0 | card1 deck1 preset1 user1 | deck2 preset2 user2 | deck3; each step gathers the stream's rows, applies one residual layer and scatters back. A stream has no single output y, so the registered `out = y + a(x)(y − x)` is applied per layer step.
- **Gate.** For every layer step l of stream s:

      y_l, v0_l = layer_s,l(x_l, ...)
      out_l = y_l + a_s(x_l) * (y_l - x_l)

  Only the representation passed onward (the rows scattered back) is gated. The layer's own state writes (WKV and token shift, from its normal computation) and the stream-local v0 handling are unchanged.
- **G1** shares one constant a_s = c_s across all layers of stream s (5 parameters). **G2** shares one affine function a_s(x) = c_s + w_sᵀ x across those layers (5 × 65 parameters); its evaluated value differs between layers because x_l differs. These gates scale individual layer residuals (each layer's δ by 1 + a_s), not one aggregate stream contribution. Sharing a gate across a stream's layers is an intentional constraint of this first experiment.
- **Paths.** The gate is applied wherever layer steps execute: the scorer's interleaved loop (`_interleaved_streams`) and the release trainer's carried-state path, which runs the interleaved schedule through `CARRY_HOOK` (`scripts/state_carry_train.py`). Off (no gate parameters), both paths are unchanged.
- **Identity and gradient checks exercise the active interleaved training and scoring paths:** flag off vs stock and gates at zero vs release, on the training path (the carried-state trainer, real updates, loss and gradients bitwise) and the scoring path (scorer rows identical), on the same GPU; gate parameters receive finite non-zero gradients at step zero, through every layer step of each stream.
- **Reporting.** Effective multipliers 1 + a_s(x_l) by stream and by layer (not only stream averages, which could hide opposing behaviour across layers), with the share below 0, under the existing slice breakdowns.

## Amendment A2 (2026-12-01, before any EX03 GPU work): teacher cache and compute cap

Approved by the fork owner. The registered distillation objective is kept: the release recipe's replay targets of the show-time Big model (SM91s2, `master.pth` 67ee8e9b...), alpha 0.5. The replay cache is not in the repository, so it is exported first, for EX03's 944 training users only, with the release tooling (`scripts/sm11_replay_export.py export --inputs e2s-query --users <the 944> --run <run.json>`, float32 teacher weights and state), and verified before training: the exporter's own recompute check on sampled users and `scripts/check_sm11_replay_targets.py` (exported targets equal the teacher's full-history scorer predictions within the float16 storage bound). The targets are computed on this machine's GPUs, not the RTX 5080 that made the release cache (see EX01 amendment A1 on cross-hardware drift). The cap becomes **12.2 GPU-hours** (was 11.3), including the export and its verification. GPU-hours count occupied-card time.

## Amendment A3 (2026-12-01, before the export starts): teacher-target provenance (a record, no change)

The teacher targets are exported with the release recipe's own definition, unchanged. Read from SM118's records (`origin/sm118: artifacts/small-model/sm118/gpu/replay-manifest.json`, `launch-sm118.sh`) and the exporter code:
- **Teacher:** SM91s2 `master.pth`, sha256 `67ee8e9b0d0169733242c40646e0d2e5637845a25775762002ffc4e6396f9590`. It matches the release Big two-head package's `master.pth` on this machine.
- **Precision and inputs:** float32 weights and float32 state (`compress_quant` fork path, state_bits 0); `--inputs e2s-query`; `RWKV_DELETED_CARDS=neighbour`; dataset revision `75299740...`; passes of up to 600,000 reviews with a 300,000-review burn-in.
- **Curve target: the Python model's `p_curve`, which includes Big's interpolated residual.** In `rwkv/model/srs_model.py` (`get_loss`), `curve_logits = log(basis / (1 - basis)) + interp(out_ahead_logits, t)` and `p_curve = sigmoid(curve_logits)`. It is clamped to [1e-5, 1 - 1e-5] and stored as a float16 logit (`scripts/sm11_replay_export.py`, `fill`). The release fork's Rust `predict_curve` leaves this residual out (reported separately to the owner, outside this experiment). EX03 keeps the recipe's residual-inclusive targets: changing the teacher to match the fork, or repairing the discrepancy here, would change the experiment.
- **Rating targets:** the teacher's 4 rating probabilities on the query rows.
- **Exporter tree:** `local-scorer-05c20ad5`. Against SM118's branch, its differences in the exporter's code path are opt-in only (SM179 inputs unset, quantization flags unused at state_bits 0, the EX01 dump unset), so the targets are computed by the same code.

## Erratum E1 (2026-12-02, after the screen; a correction of a description, not a change of method)

The "Precision and context during training" paragraph above says that "a user with 16 or fewer windows (up to 524,288 reviews) has only lane starts, so training context is 32,768 reviews, not full history". That is wrong for the release recipe that ran. The recipe's options have `batch_chunks: 1`, so the strided layout has **one lane** (`scripts/gpu_r01_prefetch.py:56`, `strided_layout(windows, span // chunk)` with span = chunk; the release check `scripts/check_state_carry_lane1.py`). Each update is one 32,768-review window. A user's first window starts from zero state, and every later window starts from the previous window's end state, carried at deploy precision (int8 card/note, fp16 others) and detached.

Training therefore had a **full-history forward context** and a **32,768-review backpropagation horizon**. Evidence: 2,570 updates = Σ⌈reviews/32,768⌉ over the 944 users, against 961 updates with 16 lanes; `updates.jsonl` shows consecutive offsets per user.

What ran is "the established training path, unchanged", as the design intended. Only its description was wrong. The no-go scope sentence in "Evaluation and go rule" should read: "under this frozen-backbone, short-schedule adaptation regime (full-history forward context through carried deploy-precision state, 32,768-review gradient horizon, as in the release recipe) only". Details: REVIEW.md §1.1.
