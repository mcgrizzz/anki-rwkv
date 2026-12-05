# Prompt 0 result: diagnostics A–D on the 732 set (723 users, 30.48M benchmark reviews)

**Provenance.**
- Plan `plan.md` (f87f7071) and the script fix 8b12430d were committed before any result.
- Scoring by `p0-score.sh`, 16.6 min on GPUs 0 and 1.
- Output in `out/p0-diag.json` and `out/summary.txt`.

**Checks.**
- **Reproduction vs committed 732 rows:**
  - Instant passes for both models: mean 1.4e-6 / 1.6e-6, max 2.2e-5 / 3.0e-5.
  - SM187's curve shows the known machine offset: mean 3.3e-6, 4 users above 5e-5 (max 2.7e-4), aggregate −1.9e-7 (−0.00006%).
- The benchmark dumps equal the all-scope dumps (max 0).

| Diagnostic | Gates | Key numbers (95% user-bootstrap CI) | Rule | Call |
|---|---|---|---|---|
| A: other-card recency (note / deck), long gaps | Prompt 1 | OOF spline correction vs Platt: SM188 −0.0068% [−0.0097, −0.0039]; SM187 −0.0083%. In-session deck recency residuals within ±0.005. Gap > 90 d residual +0.0005 (SM188). Largest cells: own delay > 30 d with a same-note card reviewed in the last 10 min to 7 d, residual **+0.019 to +0.025** (n 10k to 73k; the model under-predicts recall) | SM188 ≤ −0.03% | **HOLD** |
| B: expected vs surprising earlier Again (delay ≥ 7 d) | Prompt 4 | Matched surprising − expected: SM188 instant +0.0039 [−0.0069, +0.0139]; SM187 instant +0.0062 [−0.0049, +0.0169]; SM187 curve −0.0002 [−0.029, +0.025] (n 51,506 expected, 7,251 surprising) | \|d\| ≥ 0.01, CI excluding 0 | **HOLD** |
| C: circadian, rest, pacing (7 features) | Prompt 3 | SM188 instant: overall +0.0002% [−0.0002, +0.0006]; 6–36 h +0.0001%. SM187 curve: overall −0.020% [−0.032, −0.009]; 6–36 h −0.027% [−0.042, −0.012]; 6–36 h crossed rest −0.030% | instant ≤ −0.03% or 6–36 h ≤ −0.05% | **HOLD** |
| D: Rao-Blackwell premise, SM188 instant as a soft curve target | Prompt 2 | Max \|bias\| of SM188 vs y over 70 cells (SM187 curve decile × delay, ≥ 1,000 reviews each): **0.0032** [0.0008, 0.0055] (decile 0, 10–60 min). Variance-reduction ratio **0.914**. LogLoss on the same rows: SM188 instant 0.2757 vs SM187 curve 0.3013 | max \|bias\| ≤ 0.01 and ratio ≥ 0.5 | **GO** |

## Notes
- **D's duration probe was not re-run.**
  - SM200 already trained answer-time heads on the frozen SM187 trunk: −21.5% time LogLoss vs the user-median baseline (710 users of this set).
  - So the information is in the representation. Whether auxiliary duration supervision helps **recall** is Prompt 2's own question.
- **D's variance ratio is large by construction.** Var(y − p_curve) includes the Bernoulli noise that any soft target removes.
  - The substantive part of the premise is the low conditional bias: SM188's show-time instant is calibrated across the curve's deciles and delays.
  - Using it as a curve target carries show-time information (session) into a forecast issued at assignment. This is valid as a Rao-Blackwell target only because SM188 is calibrated given that richer information. Prompt 2's design must keep the deployed curve's inputs at assignment time.
- **C's curve readout uses features at the labelled review's show time.**
  - The circadian phase at t is a function of the issue time and t.
  - `crossed_rest` and time since rest depend on the user's later behaviour, so they are not known when the curve is issued.
  - The −0.02 to −0.03% is therefore an optimistic bound for a deployable curve input, and it is below the gate anyway.
- **A's largest cells fit the hypothesis** (a same-note card reviewed recently raises the recall of a long-gap card more than the model expects). They are small, and the overall OOF gain is −0.007%.
- **A HOLD means "no post-hoc evidence", not "refuted".** Upstream screens missed session inputs that later helped once trained in.

## Follow-up checks (main session questions 4A–C; `p0b_checks.py`, `out/p0b-checks.json`, `out/p0b-summary.txt`)

All checks use the same saved dumps, with no rescoring. They are post-hoc and report only; the Prompt 0 calls are unchanged.

### (A) Multi-card notes
- 24.7% of the 30.48M rows belong to multi-card notes. `dt_note` is defined, meaning another card of the note was answered earlier, for 21.5%.
- **The sibling under-prediction is larger in SM187's curve** than in the instant heads, on cards whose own delay is 30–90 d:

| Last answer on a same-note card | SM188 instant | SM187 curve |
|---|---|---|
| < 10 min ago | +0.019 | +0.046 [+0.026, +0.064] |
| 10 min–6 h ago | +0.019 | +0.057 [+0.040, +0.073] |
| 6 h–7 d ago | +0.009 | +0.030 [+0.024, +0.036] (n = 138,593) |

- With own delay > 90 d and a same-note card answered 6 h–7 d ago, the curve residual is +0.047.
- A same-note card answered more than 7 d ago gives slightly negative residuals (−0.004 instant).
- **Reading:** the curve is issued at the card's previous answer, weeks earlier, before the sibling review happened. So for the curve this is an **event after issuance** that no assignment-time forecast can see. For the instant head, issued at show time, it is visible information that remains under-used, but in few rows (the OOF gain was −0.007%).

### (B) Contextual slump vs fresh, controlling for prev_p_curve
- **Groups:** slump = prev instant − prev curve < −0.15; fresh = > +0.05. Matched on lapses × delay bin × prev-curve quintile, with the prev instant from SM187 or SM188.
- **Matched slump − fresh difference:**
  - SM188 instant: +0.004 to +0.006, CIs about [−0.006, +0.016];
  - SM187 curve: +0.006 to +0.007, CIs about [−0.025, +0.042];
  - n is about 23k slump and 11k fresh.
- **No detectable effect** once card difficulty (the prev curve) is controlled for. Prompt 4 stays on HOLD.

### (C) Single features and per-user time of day
- **SM188 instant, each feature alone (OOF vs Platt):**
  - time of day −0.0001%;
  - time since rest +0.0003%;
  - crossed rest −0.0000%;
  - session duration z −0.0000%.
  
  SM188 already saturates them.
- **Per-user time-of-day fit,** within-user time split (fit on the first half, test on the second):
  - **+0.040%** [+0.032, +0.049] worse than a per-user intercept;
  - the per-user intercept is itself +0.010% worse than raw.
  
  There is no sign of per-user phases cancelling in the global fit. Per-user refits only add noise.
- **SM187 curve, singles:** time since rest −0.011%, session duration z −0.009%. These are small and use show-time information that the curve does not have at issuance.
