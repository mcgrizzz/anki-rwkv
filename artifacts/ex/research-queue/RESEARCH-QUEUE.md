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
