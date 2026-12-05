# Big (`SM187`) Research Queue — Experiment Agent Briefs

This document contains self-contained experimental prompts for testing four falsifiable memory-model hypotheses on **Big (`SM187`)** plus one secondary offline scheduler simulation. Dispatching, queueing, and compute orchestration are intentionally omitted; each prompt specifies the scientific hypothesis, exact code touchpoints, leakage boundaries, matched control, pre-training diagnostic, and promotion/stop criteria.

---

## Global Protocol & Guardrails (Applies to All Prompts)

Include these invariants in every run unless a prompt explicitly overrides them:

* **Baseline & Recipe**: Big (`d_model=128`, 4 heads × 32, 16 sequential layers: `card(3) -> deck(4) -> note(2) -> preset(3) -> user(4)`). Active starting point is **`SM187`** (1-epoch show-time labels-only cool-down from 1-epoch leak-free Big `SM72` with `SM179_INPUTS=session`, 98 inputs). Matching Instant-Only reference is **`SM188`**.
* **Matched Control Rule**: Every candidate must be compared against a bit-for-bit matched control trained in the same code tree, seed, data order, and epoch count. Verify **G0 bit-exactness** at step 0 (all new parameters/columns zero-initialized or gated at 0 so step-0 forward pass matches `SM187` to float tolerance).
* **Cohort Hygiene (Strict)**:
  * **Diagnostics & Exploratory Screening**: `732 set` (716 Big-fit users, `id < 5000`).
  * **Decisive Big Gate (Promotion Only)**: `users-decisive-big.json` (765 unseen users, `id < 5000`, disjoint from `732 set`). Do **not** touch this set until a candidate passes screening on `732 set`.
  * **Forbidden / Sealed**: `final_test_users` (500 users) — never evaluate. Also never use Small's 761 decisive users (`id >= 5000`), which overlap Big's upstream training set.
* **Required Metrics (Report All Three)**:
  1. **Instant LogLoss** (`p_imm = 1 - p_rating[Again]`, query rows `skip=1`).
  2. **Deployed Monotone Curve LogLoss** (`ahead_raw` without `ahead_linear`, or active `ex10` monotone head if merged).
  3. **Benchmark Curve LogLoss** (full curve head with residual, for continuity with `SM187`).
  Report relative `%` delta vs. matched control with **95% paired user-bootstrap CIs**.
* **Promotion Bars**:
  * **Costed change** (any extra state, params, or inference FLOPs): $\le -0.05\%$ relative LogLoss with bootstrap CI upper bound $< 0$ on **both** `732 set` (716) and `users-decisive-big.json` (765), with no statistically significant regression on the other head.
  * **Free change** (0 extra state, 0 extra inference params/FLOPs): $\le -0.02\%$ bar (`D-1202-01`), though $-0.05\%$ is preferred before shipping schema changes.
* **Compression Check**: Any experiment modifying card or note state dynamics must also be scored under Big's shipped 6-bit factor / int8 card+note state compression (`SM164`) before promotion.

### Recommended Execution Order
1. **Prompt 0** (0 GPU training — runs all four fast diagnostics on cached `SM187`/`SM188` `732 set` outputs to validate signal before burning GPU hours).
2. **Prompt 1** (Priority #1: Continuous-Time Multi-Scale Physical Decay & Time-Decayed `time_shift`).
3. **Prompt 2** (Priority #2: Rao-Blackwellized Curve Self-Distillation + Auxiliary Duration Supervision — 0 deployment cost, stackable with `ex10`).
4. **Prompt 3** (Priority #3: Circadian, Sleep-Boundary & Session-Pacing Inputs — gated on Prompt 0 diagnostic).
5. **Prompt 4** (Priority #4: Update-Only Top-Down Context Write-Back on Sequential Big).
6. **Prompt 5** (Secondary / CPU-only: Soft Whittle Workload Steering vs. Hard Limit in `sm41_engine.py`).

---

## Prompt 0 — Pre-Training Residual & Representation Diagnostics (Zero GPU Training)

```text
OBJECTIVE
Before launching any ~14h Big training runs, run four fast, zero-training diagnostics on the already-examined `732 set` (716 Big-fit users) using cached predictions and hidden states from `SM187` (and `SM188` for Diagnostic D). Do NOT touch `users-decisive-big.json` or `final_test_users`.

DIAGNOSTICS TO RUN
1. Diagnostic A (Continuous-Time Non-Card Decay — gates Prompt 1):
   - Stratify `SM187` Instant residuals (y - p_imm) on `732 set` by:
     (i) `dt_note` (elapsed time since another card on the same `note_id` was last updated: `<10m`, `10m-6h`, `6h-7d`, `>7d`) within narrow strata of the queried card's own `elapsed_seconds`.
     (ii) `dt_deck` (`<10m`, `10m-6h`, `>7d`) within ongoing user sessions (`sm179_sess_pos > 5`).
     (iii) Long-gap cards (`elapsed_seconds > 90d`).
   - Fit an out-of-fold 2D spline/GAM logit correction on `(log1p(dt_note), log1p(dt_deck), logit(p_imm))` and report the upper-bound relative Instant LogLoss reduction.

2. Diagnostic B (Top-Down Attribution Error — gates Prompt 4):
   - Filter `732 set` to reviews with `elapsed >= 7 days` whose *previous* review of the same card was `Again`.
   - Split by whether that prior `Again` was expected/contextual (`prev_p_imm < 0.55`) vs. surprising/intrinsic (`prev_p_imm > 0.85`), matched on card prior lapse count and current elapsed-time bin.
   - Report mean signed residual `(y - p_imm)` and `(y - p_curve)` in both groups and the paired difference.

3. Diagnostic C (Circadian, Sleep-Boundary & Pacing Signal — gates Prompt 3):
   - Compute the 7 strictly show-time features from `show_millis` and prior reviews `j < k`:
     `circ_24h_sin/cos`, `circ_12h_sin/cos` (phase-anchored per user to their modal study hour for this diagnostic), `time_since_rest = ln(1 + hours since end of last user gap >= 4h)`, `crossed_rest = (card.last_review_ms < user.last_rest_end_ms)`, and `sess_log_dur_z` (median log(10+dur) over last min(20, sess_pos) reviews minus user running EMA).
   - Fit an out-of-fold per-user/global additive logit correction on top of `SM187` `logit(p_imm)` and `logit(p_curve)`.
   - Report overall relative Instant LogLoss gain, overall Curve gain, and the `crossed_rest` Curve/Instant gain specifically on 6h-36h intervals.
   - Gate flag: mark Prompt 3 GO if additive Instant gain >= 0.03% OR 6h-36h sleep-slice gain >= 0.05%.

4. Diagnostic D (Rao-Blackwell Calibration & Latency Probe — gates Prompt 2):
   - Check conditional bias of `SM188` `p_imm_{k+1}` against real `y_{k+1}` across a 2D grid of (`SM187 p_curve` deciles × `elapsed_seconds` bins). Report max absolute bin bias and the variance-reduction ratio `1 - Var(p_imm - p_curve) / Var(y - p_curve)`.
   - Fit a linear/ridge probe from frozen `SM187` query `prehead_norm(x)` to upcoming `scaled_duration`, compared against a baseline using only card/user historical mean duration. Report R^2 and RMSE delta.

DELIVERABLE
Produce a single concise summary table with exact metrics, slice sample sizes, 95% user-bootstrap CIs where applicable, and an explicit GO / HOLD recommendation for Prompts 1–4.
```

---

## Prompt 2 — Rao-Blackwellized Curve Distillation (+ Optional 4-Way Instant Distillation) on Big (`SM187`)

*(Revised version as provided by the main session on 2026-12-05, after Prompt 0.)*

### Objective
Test whether precomputed frozen `SM188` soft targets improve `SM187`'s deployed monotone Curve (`ahead_raw`) and benchmark Curve (`ahead`) LogLoss—and, in a clean second arm, close the `0.28%` Two-Head vs. `SM188` Instant gap—at **zero deployment cost** (0 extra params, 0 extra state, 0 extra inference FLOPs).

Target **`SM187`'s existing curve head** (do not use `ex10`).

### Step 1 (Gate Before Training): 200-User In-Sample Teacher Calibration Check (~10 min GPU)
Because `SM188` trained on Big's training users `5000–10000`, verify whether it is overconfident in-sample before precomputing targets over all 5,001 training users:

1. Score frozen `SM188` on ~200 training users sampled uniformly from `5000–10000`.
2. Compare against the unseen `732 set`:
   - Instant LogLoss (4-way and binary `p_imm`),
   - Binary calibration slope `a` (logistic regression of `y` on `logit(p_imm_SM188)`), overall mean bias, and 4-way ECE,
   - Diagnostic D's 70-cell `(SM187 curve decile x delay)` conditional bias grid.
3. **Decision rule for teacher softening**:
   - If `a in [0.97, 1.03]` and 70-cell `max |bias| <= 0.008`: use raw `SM188` probabilities with initial `lam = 0.5`.
   - If overconfident (`a < 0.97`): fit a single scalar temperature `T > 1` on the 200 users (dividing `SM188` 4-way logits by `T` to restore binary slope `a ≈ 1.00` and minimize 4-way NLL / 70-cell bias). Re-verify the 70-cell bias grid; if `max |bias| <= 0.008` after softening, proceed with softened `SM188` targets (and cap initial `lam <= 0.35` if `T > 1.08`).
   - If severe memorization remains even after scalar temperature softening (`max |bias| > 0.015` or broken calibration): **STOP** and report before running the full precompute pass.

### Step 2: Single-Pass Precompute Over Training Users (`5000–10000`)
Run one scoring pass of frozen `SM188` (with temperature `T` from Step 1 if needed) over the 5,001 training users and cache per query row:
- `p4_SM188` (4-way grade probabilities `[Again, Hard, Good, Easy]`, fp16/bf16); `p_imm_SM188 = 1 - p4_SM188[Again]`.

### Step 3: Matched Training Arms (1-Epoch `SM187` Cool-Down from `SM72`)
Keep **`SM187`'s exact architecture, inputs (98, `SM179_INPUTS=session`), optimizer, data order, seed, and loss weights**:
- `AHEAD_SCALE = 0.5` (full curve with residual)
- `AHEAD_RAW_SCALE = 0.5` (deployed monotone mixture-only curve)
- `IMMEDIATE_SCALE = 1.0` (4-way rating cross-entropy on query rows)
- `W_LOSS_SCALE = 1e-5`, residual size `1e-4`, residual smoothness `1e-3`.

**Strict Information & Alignment Checks (CRITICAL)**:
1. **Zero leakage into curve inputs**: `p_imm_SM188` and `p4_SM188` are strictly training-only loss targets. The curve forward pass uses strictly assignment-time information at review `k` (identical to `SM187`).
2. **Card-level next-review alignment**: For the curve issued at card `c`'s review `k` predicting card `c`'s next review `k+1`, the soft curve target MUST be `p_imm_SM188` from **card `c`'s next review `k+1`** (matching the exact indexing and valid-mask of the curve's binary label `y_{k+1}`), NOT review `k`'s own `p_imm`.
3. **G0 check**: Verify step-0 forward pass is bit-exact with the matched `SM187` control.

#### Arms
- **Control**: Exact `SM187` 1-epoch show-time cool-down from `SM72` in the same code tree/seed (hard labels only).
- **Arm 2A (Pure Rao-Blackwellized Curve — Primary)**:
  - Apply the soft target `y_rb = (1 - lam_t) * y_{k+1} + lam_t * p_imm_SM188_{k+1}` to **both** curve terms (`AHEAD_SCALE = 0.5` and `AHEAD_RAW_SCALE = 0.5`) with the same `lam_t`.
  - Linearly anneal `lam_t` from `lam_0 -> 0.0` over the epoch (`lam_0 = 0.5`, or `<= 0.35` per Step 1) so final calibration anchors strictly to real outcomes `y_{k+1}`.
  - Keep `IMMEDIATE_SCALE = 1.0` on hard 4-way labels (clean scientific isolation of curve denoising).
- **Arm 2B (Joint Curve + 4-Way Instant Distillation — Secondary)**:
  - Same Rao-Blackwellized curve target as Arm 2A, **plus** distill the 4-way instant head on query rows toward `y4_rb = (1 - lam_imm_t) * y4_onehot + lam_imm_t * p4_SM188` with `lam_imm_t` linearly annealed `lam_0 -> 0.0` (same `lam_0` as curve).
  - Goal: test whether one Two-Head Big model can simultaneously beat `SM187` on deployed monotone Curve AND close the `0.28%` Instant gap to `SM188`.
  - *(You may run 2A first and only run 2B if Step 1 passes cleanly and 2A's pipeline is verified—or queue both against the shared Control.)*

### Step 4: Evaluation, Selection & Confirmation Protocol
Report all three metrics with **relative `%` deltas and 95% paired user-bootstrap CIs** vs. the matched `SM187` Control (plus Instant delta vs. `SM188`), AND curve calibration (overall mean signed bias + 70-cell max `|bias|` / ECE):
1. **Deployed monotone Curve LogLoss (`ahead_raw`)** — primary curve metric.
2. **Benchmark Curve LogLoss (`ahead`)**.
3. **Instant LogLoss (`p_imm`)** — vs. matched `SM187` Control AND vs. `SM188`.

#### Cohort Gates (Strict)
1. **Screen on `732 set`** (developmental):
   - Proceed past screening only if an arm improves **deployed monotone Curve (`ahead_raw`)** by `<= -0.02%` (free-change bar `D-1202-01`; target `<= -0.03%` to `-0.05%`) with 95% CI upper bound `< 0`, no calibration drift, and no Instant regression vs. Control (or, for Arm 2B, clear net gain on both `ahead_raw` and Instant vs. Control).
2. **Select / Promote on `S` (500 untouched Big users)**:
   - Evaluate screened winner(s) once on `S`. If both 2A and 2B pass `732`, choose **one** candidate on `S` using a pre-registered tie-break (prefer the arm with strictly better `ahead_raw` if Instant is non-regressing; prefer 2B if `ahead_raw` is within `0.01%` of 2A and 2B improves Instant by `>= 0.05%` over 2A).
   - Promotion bar on `S`: `<= -0.02%` (free-change bar) with 95% CI upper bound `< 0` on `ahead_raw`, and no regression on Instant vs. Control.
3. **Confirm ONCE on `C` (765 untouched Big users)**:
   - Run **only** the single `S`-selected candidate on `C` with the exact same rule, nothing refit.
   - `final_test_users` (500) remains strictly sealed. (`765 decisive` is never used as a gate.)

### Deliverable
Report Step 1's 200-user calibration table first (with chosen `T` and `lam_0`), followed by the `732` screen table, `S` promotion decision, and (if promoted) single `C` confirmation result.
