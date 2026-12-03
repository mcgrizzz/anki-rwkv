# EX07: a table representation of the shipped Big curve (representation/efficiency; non-inferiority)

Pre-registered design. It is committed before any EX07 code or accuracy result. Author: mcgrizzz (fork of JSchoreels/anki-rwkv), with an AI agent (Claude), 2026-12-02, following the owner's specification after EX06.

**Status.**
- EX07 is a **representation and efficiency experiment**. It replaces the evaluation of the fork's shipped, residual-free Big curve with a precomputed table of the **same** curve.
- It is **not** a continuation of EX06 and does not relax EX06's accuracy rule. There is no projection, the residual is not used, and the goal is **effectively unchanged predictions**, tested as non-inferiority.

**Unchanged:**
- model weights;
- recurrent-state updates;
- the instant/button head;
- Small and Tiny (their power-law curves are not touched).

No integration and no PR. The fork implementation is a reviewable branch only.

## 1. The curve being represented (fork release `595ad7fb6`, `predict_curve`, basis branch)

The curve, in f32:
- m(t) = 1e-5 + (1 − 2e-5) · Σ_i w_i · 0.9^(t_c / s_i), with t_c = max(t, 1 s);
- s_i = 0.1 + (exp(18.5 i / 127) − 1) · exp(3.5), i = 0…127;
- w = softmax of the curve head (128 weights, cached per card).

m is non-increasing in exact arithmetic. f32 rounding is checked (§3).

## 2. Table T0 (exact definition; frozen here)

**Grid G129** (shared constant, the EX06 grid):
- g_0 = 1 s;
- g_1…g_127 = τ_1…τ_127, where τ_k = 0.5 + (exp(18.5 k / 127) − 1) · exp(2.5). Successive points differ by at most a factor of 1.157; 40 points are at or below 1 hour and 61 at or below 1 day;
- g_128 = 36,500 days.

**Values (f32, per curve, built once when the curve is generated):**
- v_j = m(g_j), computed with a shared f32 basis table B[j][i] = 0.9_f32.powf(g_j / s_i), using the fork's own f32 expressions for s_i, summed in index order exactly as `predict_curve` sums.
- So v_j equals the fork's `predict_curve(curve, g_j)` **bitwise** (checked).
- **Monotonicity guard:** v_j ← min(v_j, v_{j−1}). It is a no-op when v is already non-increasing. Its activations are counted and reported.

**Evaluation P_T0(t):**
- t ≤ 1 s → v_0;
- t ≥ 36,500 d → v_128;
- otherwise, linear in ln t between the bracketing grid points (f32), as in EX06.

The result is continuous and non-increasing everywhere.

**Interval inversion: the fork's own code, unchanged.**
- `crossings_on_grid`, `crossing_between` and `clamped_interval_days`, plus answer-button grade-order PAVA, called with P_T0 in place of `predict_curve`.
- This covers:
  - the minimum of 1 day after the ceiling;
  - `max_interval_days` (1…36,500);
  - the sub-day search points;
  - targets outside the curve's range: ρ ≥ P_T0(1 s) → 1 day; P_T0(D_max) > ρ → D_max; ρ outside [0, 1] → None.
- The exact segment inverse (EX06) is measured as an optional fast path. It must agree with the fork search.

**Supported ranges checked.**
- Time: 1 s to 36,500 days.
- Desired retention: ρ ∈ {0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99}, plus the edge values 0, 0.5 and 1.
- Maximum interval: D_max ∈ {36,500, 3,650, 365, 30, 1}.

**Fallback grid (single, pre-registered).** If and only if T0 on G129 passes the correctness checks C1-C5 but fails a non-inferiority criterion N1-N5, exactly one fallback is evaluated, under the same criteria: G257 = G129 plus the ln-midpoint of every adjacent pair (257 points). No other grids or formats (f16, quantisation) are tried.

## 3. Correctness checks (before any accuracy result is read; failures stop dependent steps)

| Check | Requirement |
|---|---|
| C1 | v_j equals the fork's f32 `predict_curve` at g_j bitwise, for 10,000 sampled curves (Rust, fork code). Guard activations are counted |
| C2 | P_T0 non-increasing on a dense grid (16 points per segment plus endpoints) for those curves (f32) |
| C3 | Fork search on P_T0 equals the exact segment inverse for ≥ 99.9% of (curve, ρ, D_max) cases. Every difference lies at a day boundary within the fork's tolerance |
| C4 | Edge cases (ρ ∈ {0, 1, ≥ P(1 s)}; D_max ∈ {1, 30}; the sub-day branch) give the outcomes the fork's rules define |
| C5 | Small and Tiny fork outputs bitwise identical to the release (harness replay, §6) |

## 4. Non-inferiority (phase D on previously examined data; registered before scoring)

**Data.**
- EX01's Big held-out benchmark dump (765 users, 31.37M reviews), previously examined, **developmental**.
- C0 is the fork curve (EX01's `fork_basis_logit`, which reproduces the R3 C0 rows).
- T0 is evaluated in f32, as deployed.

**Criteria** (all must hold, review-weighted, paired user bootstrap with 2,000 resamples, seed 0):

| | Criterion | Budget |
|---|---|---|
| N1 | Aggregate curve LogLoss Δ% (T0 vs C0) | CI upper ≤ +0.005% **and** \|point\| ≤ 0.005% (a tenth of the practical threshold) |
| N2 | Per-user Δ% | 99th percentile of \|Δ%\| ≤ 0.02%; max \|Δ%\| ≤ 0.05% |
| N3 | Slices: same-day, elapsed < 1 h, post-lapse, first 3 answers, cards with 128+ answers, light/mid/heavy users | each CI upper ≤ +0.01% |
| N4 | Prediction deviation \|P_T0 − m\| at benchmark delays | 99.9th percentile ≤ 2e-4; max ≤ 2e-3 |
| N5 | Intervals, sampled curves (100 per user, seeded), each ρ in the set, D_max ∈ {36,500, 365} | share with \|Δdays\| > max(1, 1% of C0's interval) ≤ 0.1%; max \|Δdays\| ≤ max(2, 3% of C0's interval) |

**Also reported, with no rule:**
- distributions and tails (99th, 99.9th percentile, max) of \|Δp\| by delay bin;
- interval differences by ρ (share exactly equal, ±1 day, beyond);
- within-user AUC change;
- share of users with any change.

**Progression.**
- Phase D results are returned **before** any fresh user is scored.
- With the owner's go-ahead, the frozen representation would be confirmed on EX05's untouched C cohort (765 users) under N1-N5.
- S stays reserved: nothing is selected. Choosing the G257 fallback is the only choice, and it is fixed by the rule above.
- The 500 final-test users are not used.

## 5. Fork implementation (reviewable branch; not integrated; no PR)

**Branch.** `ex07-curve-table` on top of `6bfe10ce2` (release `595ad7fb6` + EX01's test-only replay harness). A test-only measurement commit is shared by the release side and the branch, so both run the same harness.

**Representation.**
- The basis `ReviewCurve` holds `table: Vec<f32>` (129 values) instead of `weights` (128) and `ahead_logits` (128). `curve_head` builds the table from the softmax weights.
- The ahead-logit head (`head_ahead_0`, `ahead_linear`) is no longer evaluated, because its output is never read. This is reported separately as compute saved. Weights are not changed.
- `predict_curve` evaluates the table.
- Power-law curves (Small, Tiny) are unchanged.

**Cache format and versioning.**
- The runtime cache magic goes from `ARWKVPROCSTATE4` to `ARWKVPROCSTATE5`. Curve flag: 0 = legacy basis (weights + ahead logits), 1 = power, 2 = basis table.
- The writer writes v5 with flag 2 for Big.
- The reader accepts v4 and v5. A legacy flag-0 curve is converted on read by building the table from its weights, which gives the same table a fresh build would give (checked). Existing collections therefore keep their caches: no forced rebuild and no change to recurrent states.
- Older app versions reading a v5 blob reject it at the magic check. The design requires verifying (by test and code reading) that this rejection leads to the fork's normal invalidate-and-rebuild path, not to an error the user sees. If it does not, that is reported as a blocker for integration.
- The replay-semantics key and the history hash are unchanged: recurrent states do not change.

**Tests.** The release RWKV unit tests must pass, except tests that assert the old curve representation; those are updated and each one listed. New tests:
- table = `predict_curve` at grid points;
- monotonicity;
- v4 → v5 round trip and v4 read conversion;
- the edge-case inversions;
- the Small/Tiny cache bytes unchanged.

## 6. Fork-path measurements (same harness on release and branch; server CPU, stated; repeated runs, median)

**Users and paths.**
- Big users from EX01's fork replays: 1273 (5k rows), 1603 (25k), 912 (77k), 4441 (263k).
- Live answer path (show-time query with four answer-button intervals, then the answer) and bulk warm-up (full-history rebuild).
- Small/Tiny users 9793, 9394, 8820 for the identity check C5.

**Reported:**
- answer-button latency: mean and median per show-time query, live path;
- repeated prediction and interval lookup: over every cached card, current curve retrievability and `interval_for_curve` at ρ = 0.9, repeated (test-only measurement code);
- cache construction (per curve) and the full-history rebuild (bulk warm-up wall time);
- storage:
  - runtime cache blob bytes per user;
  - curve bytes per card (1,033 → about 521 expected) and in total;
  - **kept separate** from the recurrent-state bytes (features cache) and from whole-application memory, which is not measured and not claimed;
- output differences on Big (curve retrievability, intervals, S90s) against the release, by field, as distributions. Recurrent states and button probabilities must be bitwise identical.

## 7. Claims

**If phase D (and later C) pass,** EX07 supports this: the table reproduces the shipped Big curve within the registered budgets, with the measured speed and storage gains.

**It does not show:**
- any accuracy gain;
- retention or workload effects;
- whole-application memory savings.

Integration remains a separate owner decision.

## 8. Compute

- Phase D: CPU only, from existing dumps (minutes).
- Fork builds and replays: CPU (as EX01 R4; about 1 hour).
- Phase C, later and only with a go-ahead: about 3 GPU-hours.

## Amendment A1 (2026-12-02, after the G257 C3 run, before any G257 accuracy result is read)

**What happened.**
- G257's C3 found 3 differences (out of 495,750) not at a day boundary within the explanation tolerance. They are one curve at ρ = 0.97, at three values of D_max.
- On that curve, the deployed f32 table gives P(315 d) = 0.97 **exactly**, so 315 days is a crossing. The fork's search correctly returns 315.
- The exact-inverse *reference* computes t* in f32 log space as 315.00076 days, 66 s past the boundary (2.4e-6 relative), and returns 316.

**Diagnosis.** The disagreement is a rounding overshoot of the f32 reference at an exact f32 tie. It is not a table or search error.

**Change to C3.**
- A difference also counts as explained when the search's integer day d satisfies |P(d) − ρ| ≤ 4 f32 ulps of ρ. The search's day is then a true crossing of the deployed curve.
- Such cases are counted separately (`explained_by_f32_tie_A1`).
- C3 is rerun for G129 and G257. Every other criterion is unchanged.
