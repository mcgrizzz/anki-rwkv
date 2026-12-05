# EX09 result: STOP before training. The diagnostic gives no reason to pursue a surprise-conditioned card update.

**Status: closed (2026-12-05).** Stopped at stage 1 (2026-12-04), as pre-specified in [diagnostic.md](diagnostic.md) (b4d1181b). Small/Tiny experiments are parked by the main session (research priority moved to Big accuracy).
- No training and no GPU.
- Replays: the existing EX08 C1 dumps (732 set, 723 users, REF).
- 31,050,713 next-review pairs, out of 36,587,844 curve rows with answers <= 127. The 5,537,131 rows not paired are the cards whose previous review has no p_before (each card's second review).

## Audit and trace
- No equivalent experiment exists. The closest is the SM195 write-back on this Small base, which left the curve unchanged.
- Today's card update does **not** receive p_before or the previous curve. The card layers (steps 0 and 5 of 13) see their own state and the answer row's inputs. The curve is produced after step 12 and is never written back. Details: diagnostic.md, sections 1-2.

## Diagnostic (held-out, 2-fold user cross-fitting; % of curve LogLoss, answers <= 127; paired user bootstrap)

| Comparison | Change | 95% CI |
|---|---|---|
| M2 (adds p_before) vs M1 (grade x delay x maturity recalibration) | **+0.0057%** | [-0.0059, +0.0170] |
| M2i (instant-head p_before) vs M1, report only | +0.0350% | [+0.0001, +0.0712] |
| M1 vs M0 (the curve as is) | +0.0169% | [+0.0036, +0.0295] |

- **D1 fails.** Adding p_before does not lower held-out next-review LogLoss; the point estimate is worse.
- A pooled recalibration without p_before (M1) is also slightly worse than the raw curve held-out, so the curve is already well calibrated in these strata and any structure does not transfer across users.
- **D2 (report, moot after D1).** Within every grade, most users have a slightly negative per-user slope of the M1-adjusted residual on logit p_before:
  - share positive: Again 0.36, Hard 0.35, Good 0.40, Easy 0.39;
  - sign tests p < 1e-6;
  - median slopes -0.0016 to -0.0036 probability per logit unit.
  So the pattern is consistent in direction (higher p_before, the next curve slightly overpredicts), but too small, and too different in size across users, to give a pooled gain. A slope of about 0.003 per logit is worth roughly 0.01-0.02% of LogLoss if fully captured, below the 0.05% bar. Item difficulty and historical scheduling are plausible sources.
- **Pattern tables** (ex09-diagnostic.json):
  - The M1-adjusted residuals within grade by p_before bin are within +-0.004 in every bin with more than 100k pairs.
  - The largest cells are the extremes: Hard p_before < 0.3 is +0.016 (23k pairs); Easy p_before >= 0.98 is -0.009 [-0.026, +0.001].
  - Raw residuals for Again are +0.002 to +0.003 at p_before 0.5-0.9 (a surprising lapse is followed by a slightly pessimistic curve). That is calibration-in-the-large that M1 removes, not a p_before effect.

## Conclusion
- The signal is absent from the card update by construction, but the diagnostic shows that the post-answer curve does not leave exploitable error tied to the pre-answer prediction: held-out gain +0.006% [-0.006, +0.017] against a bar of -0.05%.
- Per the rule: **no experiment is pre-registered, and no training is run.**
- Caveats: this is a first-order readout of the next review only. A state-level adapter acts on later reviews too, but nothing here suggests a gain near the bar. The 732 set has been examined many times. The replays are C1 (th-ctl after one matched pass).
