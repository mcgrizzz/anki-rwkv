# EX09 stage 1: overlap audit, trace and pre-training diagnostic (written before the diagnostic runs)

**Hypothesis.** The card-state update could make better use of how surprising the observed answer was under the pre-answer prediction.

**Scope of this stage.**
- No training and no GPU.
- The diagnostic reads existing Small developmental replays only.
- Its rule below decides whether a training experiment is pre-registered at all.

## 1. Overlap audit

| Prior work | What it feeds back | Surprise or p_before as input? |
|---|---|---|
| SM189 (Tiny), SM195 (Small), SM199 (five-layer Tiny): top-down write-back | Writers read the residual stream after user:k on the **answer row** and write it into the card:0 and note:0 WKV states as one extra delta-rule step. They see the hidden representation, not a probability. | No. The writer sees the grade only through the hidden state of the answer row, and does not see the previous curve's value at this delay. |
| SM195 result | Small two-head: curve −0.005% [−0.017, +0.008] (732 set, REF); instant −0.019%; no go | — |
| SM117/119/138/200: answer-time heads | Frozen-trunk heads predicting answer time | No (output side only) |
| SM123/125/128/140/175, EX01: per-user rolling recalibration | Per-user output calibration of the curve or instant head from past (prediction, outcome) pairs | Output side, per user. Uses past prediction errors pooled per user, never per card, and never feeds the state. |
| EX08: curve adapters reading final or intermediate representations | Extra capacity at the curve head | No |
| SM179 extra inputs (`session`, `state`) | Session or fatigue context, and the Anki review kind | No |

Searches covered commit subjects across all branches and `*.md` / `*.py` on every upstream branch, for surprise, p_before, prediction error, own prediction and feedback. They found no experiment that feeds a card's pre-answer prediction, or its error, into the card update. **Conclusion: no substantially equivalent experiment.** The closest is the SM195 write-back on this same Small base, and its curve result (no change) is the reference point.

## 2. Trace: what the card update sees today (SM195 th-ctl, run tree `local-ex08-run`)

- **Rows.** Each review j has a query row (`is_query` 1, state not committed via the skip mask) and an update row (`is_query` 0, committed).
  - The curve is read at the update row, and its label is the next review's show-time elapsed.
  - The instant head is read at the query row.
- **Update-row inputs:** 24 deterministic columns plus 6 session columns plus 68 id-code columns (98 in all).
  - Intervals: the full answer-to-answer elapsed, its cumulative form, and sin/cos.
  - The answer: `rating_1..4`, `scaled_duration`, `scaled_state`.
  - Calendar and day counters.
  - None of the 98 columns is a model output.
- **The card's state.** Two card layer steps (card:0 at step 0, card:1 at step 5 of 13) write the card's WKV states.
  - The curve of review j−1 is produced after step 12 (deck:3) and the head. Nothing from steps 6–12 or from the head is written back into the card state in th-ctl.
  - So **at update row j, the card layers do not receive p_before = curve_{j−1}(t_j), or the curve parameters it is computed from**. They see only their own earlier state (built from step ≤ 5 representations of earlier rows) and this row's inputs (grade, elapsed, duration).
  - Recovering p_before would mean recomputing the 13-step stack and the GRU power-curve head inside two linear-attention layers.
  - The query row of review j does compute an instant prediction at show time, but its state is discarded and its output feeds no later row.
- **The fork.**
  - At show time it evaluates the cached 9-float curve (and runs the query and simulated-answer rows).
  - At answer time it runs one `review_features` row and commits.
  - The cached curve of review j−1 is in hand at answer time, so a curve-based p_before costs one power-curve evaluation. Its exact replay-path cost belongs in the design stage if the experiment goes ahead.
- **Runtime calibration.** The fork's only runtime recalibration is for the answer-time heads. The curve is not recalibrated at runtime.

**Trace conclusion:** neither the signal nor an explicit equivalent reaches the card update. The model could only learn it implicitly, through the shared trunk.

## 3. Diagnostic (pre-specified)

- **Replays.** Existing EX08 C1 dumps (SM195 th-ctl after one matched continuation; at REF, C1's curve is +0.009% [−0.009, +0.036] against th-ctl's committed rows).
  - The dumps are on the 732 set: 723 users, `--dump-scope all` (every rated review, including 128+ cards), REF `w8+s8hx8`, show-time `e2s-query` inputs.
  - No new scoring. Big's cohorts and the final test are not touched.
- **Pairs.** For review i of a card with a curve prediction, and the card's next review j:
  - p_before = `ahead_p[i]` (the previous curve at i's show-time elapsed);
  - grade_i;
  - p_next = `ahead_p[j]` (the curve issued after answer i, at j's actual show-time elapsed);
  - y_j = recalled.
  - **Report only:** the instant head's pre-answer `instant_p[i]`.
- **Strata.** Delay of j: <1 h, 1 h–1 d, 1–7 d, 7–30 d, >30 d. Maturity: the card's answers before j, 1–3, 4–16, 17–127.
  - Primary population: answers before j ≤ 127, the curve benchmark's card range.
  - Pairs need p_before, so the card's second review is not paired. Its rows stay in the denominator.
- **Held-out readout gain.** Logistic recalibrations of p_next with 2-fold user cross-fitting (`default_rng(9)` split), as in `ex09_diag.py`:
  - **M1:** grade × delay × maturity intercepts, plus logit p_next slopes by grade and by delay. **No p_before.**
  - **M2:** M1 plus p_before terms (z by grade × delay, z² by grade, z by maturity).
  - **Gain** = Σ LL(M2) − Σ LL(M1), as a % of the whole curve LogLoss over answers ≤ 127, with a paired user bootstrap (2,000 draws, `default_rng(0)`).
  - This measures how much curve LogLoss is left on the table by not using p_before at the next review, after grade, delay, maturity and plain miscalibration are allowed for.
- **Pattern tables.** Within grade, by p_before bin: n, the raw residual y − p_next, and the M1-adjusted residual y − q_M1 (held-out), each with user-cluster bootstrap CIs. Also split by delay and by maturity.
- **Cross-user pattern.** Per user and grade (users with ≥ 100 pairs), the OLS slope of the adjusted residual on z. Report the median, the share positive and a sign test.

**Decision rule.** PROCEED to pre-register training only if both hold:
- **D1:** the M2 vs M1 gain is ≤ −0.05% of curve LogLoss (the experiment's own adoption bar), with the CI upper bound < 0.
- **D2:** in the grade carrying the largest share of that gain, the per-user slopes agree in sign with the pooled pattern, sign test p < 0.01.

Otherwise STOP and report: no training.

**Rationale.** The readout is a first-order proxy. An update-side adapter acts through the state, so it could do somewhat more or less. A readout gain below the adoption bar is little reason to expect the adapter to clear it.

**Caveats fixed in advance.**
- Historical scheduling and item difficulty can produce patterns in these cells. The delay and maturity strata and the held-out (cross-fitted) gain measure exploitability, not cause.
- The 732 set has been examined many times.
- The replays are C1, not th-ctl itself.
