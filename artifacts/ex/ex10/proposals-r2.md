# Two Big proposals, revision 2 (not registered; awaiting the main session)

Evidence produced for this revision (developmental Big held-out 765 users, CPU and scoring only; no training):
- **Stage 0b** (`plan-stage0b.md`): rebuilt SM187 and SM188, scored with dumps.
  - G0: SM188 passes, and so does SM187's instant head.
  - SM187's curve exceeds the per-user max on 13 users (max 1.14e-4). The aggregate is −5.5e-8, so it is a machine offset (amendment A2).
- **Stage 0 on SM187** (`stage0-sm187/stage0.json`).
- **Big instant diagnostic** (`stage0b/instant-diag.json`).

## Proposal A: EX10, a total-constrained monotone curve head (target: the schedulable curve)

### Corrections to revision 1
- **Checkpoint.** Revision 1's stage 0 used EX01's dumps of the **release SM91s2**, not SM187. Rerun on SM187 itself:

| Curve | vs B-app (SM187 mixture) | Share of B-ref's gain |
|---|---|---|
| B-ref | −0.162% [−0.225, −0.104] | 100% |
| P (EX06 unit weights) | −0.057% [−0.119, +0.010] | 35% |
| WPs (stratum density) | −0.083% [−0.131, −0.031] | 51% |
| WPx (user density, cross-fitted) | −0.103% [−0.146, −0.062] | 64% |

- **Gap to B-ref.** WPx vs B-ref is +0.059% [+0.018, +0.110]. That is what no monotone curve can recover.
- **Expressivity (revision 1 was wrong in effect).** Revision 1 put the constraint on the **residual**: a non-increasing residual added to the mixture logit.
  - That family excludes every monotone curve that is locally flatter than the mixture. It cannot flatten the curve, only steepen it.
  - Synthetic test on the server: residual-constrained gradient descent cannot fit a flatter monotone target (MSE 1.34, against 0 achievable).
  - Stage 0 measured the projection onto **all** monotone curves on a grid, so revision 1's proxy did not describe its own candidate.

### Candidate M, constraint on the **total** curve
- Knot logits z_k = logit m(τ_k) + a_k at the 128 residual knots.
- z̃ = cummin(z − cumulative sum of rises): z̃_0 = z_0, z̃_k = z_k − Σ_{i≤k} relu(z_i − z_{i−1}), then a running minimum against float rounding.
- The curve is z̃ interpolated linearly in ln t (flat outside the knots). It is **non-increasing everywhere**.
- The family is all such knot curves, which is the stage 0 family (128 knots instead of 129 grid points).

### Step zero
- `ahead_linear` is re-zeroed, so a = 0, z = the mixture logit at the knots (non-increasing), and z̃ = z **bitwise**. Verified on 1,000 random non-increasing sequences with ties.
- M's step-0 curve is the knot-interpolated mixture. It equals C0 at the knots, not between them; that cost is measured before training.
- R (the control) starts at C0 bitwise.

### Gradients from zero init (server synthetic, `torch.clamp` / `relu` semantics checked)
- At a = 0 most increments are strictly negative, so the transform is locally the identity and every knot can move up or down.
- A knot can rise up to its predecessor's level (flattening). Lowering is always free.
- At an exactly-zero increment (the saturated mixture near t → 0), a downward push moves the knot (gradient +1). An upward push is absorbed at equality: a rise is blocked, by design.
- Gradient descent reaches the best monotone fit:
  - flatter target: MSE 0;
  - dip-then-rise target: 0.11715 against the PAVA optimum 0.11620.
- An increment pushed into a rise gets no gradient through itself. A re-entry penalty λ Σ relu(z_k − z_(k−1))² (λ = 1e-3) pulls it back to the boundary. The share of raw rises is logged during training.

### Arms (unchanged otherwise)
- Both from SM187, head-only; trunk and instant head frozen (instant bitwise SM187's).
- **M** (total-constrained) vs **R** (free residual, matched control).
- Same users, order, steps and loss. The R-ref recovery sanity gate is kept.

### Reporting adds B-ref
**Rule:**
- M vs R-app and M vs B-app: each ≤ −0.05% with CI upper < 0 on reserved S.
- Guards: instant bitwise; monotone on a dense grid, f32 included; no day-scale slice clearly worse than B-app.
- Confirmation on C.

**Also reported, with CIs:**
- M vs **B-ref** (SM187's full research curve) and M vs R-ref.
- Recovery share = (B-app − M) / (B-app − B-ref).
- **Expectation from stage 0:** M is about +0.06% behind B-ref. M advances the schedulable curve, not Big's best prediction. It would advance Big's best only if M ≤ B-ref, which stage 0 does not predict.

**Cost:** two head-only trainings and scoring; no instant change.

## Proposal B: EX11, new users for Big (target: instant; curve guarded)

### What SM187/SM188's own show-time errors say (instant diagnostic)
- SM188 is well calibrated everywhere: |mean y − p| ≤ 0.0015 in every slice; overall +0.0007.
- SM188 beats SM187's instant head uniformly, −0.277% [−0.30, −0.25], in every slice.
- Loss concentrates in post-lapse reviews (19% of reviews, 29% of loss, LogLoss 0.42) and in mature cards (17–127 answers, LogLoss 0.35).
- No show-time information family is left unexploited post hoc. Held-out stacking on SM188, vs Platt:
  - card surprise +0.000%;
  - curve-head disagreement −0.0025%;
  - user recent outcomes and residual −0.0014%;
  - same-note today and deck −0.0002%;
  - session −0.0003%;
  - delay × kind +0.000%;
  - all blocks together −0.005%.
- **Reading:** better instant predictions need new information or training signal, not recalibration or a new readout.
  - Upstream warns that post-hoc screens missed session inputs that later gave −0.6% once trained in, so this does not rule inputs out.
  - It does rule out recalibration and readout fixes.

### Upstream history (sourced survey)
- Session inputs are the only lever whose gain did not shrink at Big (Big −0.79% / −0.61%).
- Levers that shrank to about 0 by Big:
  - write-back: Tiny −0.090, Small −0.019, Big untested;
  - extra pass: SM198 Big 0.000;
  - two-head ensemble: SM160 Big −0.012;
  - capacity: Big IO beats Small IO by only about 0.18%.
- New show-time inputs still untested on Big:
  - the card-state one-hot (Tiny −0.008);
  - local clock (blocked for donated data; SM193's Tiny clock −0.009);
  - reset/filtered flags (obezag −0.022%).
- **More users:** Big's lineage has only ever trained on users 5000–10000.
  - SM65 (old Big, one epoch on 3,969 new users, control without the epoch): instant −0.03% [−0.04, −0.03], curve **−0.17% [−0.29, −0.05]**.
  - obezag (from scratch): −0.334% at 8.9k vs 4.9k users.
  - Donations (437M reviews) train as well as the dataset (SM196). They are not available on this server.

### Candidate: what it adds
**Information:** 1,886 users Big has never seen, 150.2M reviews (about +50% of Big's training reviews).
- These are the id < 5000 split users that are not validation, not final test, not reserved S/C, and not in any EX01–EX04 list.
- Using them consumes the last Big-untouched pool outside S/C.

**Arms:**
- **N188:** continue SM188 (the app's Big instant) on its own users plus the new users.
- **N187:** continue SM187 (two-head) the same way.
- **Matched controls K188 / K187:** the same recipe, steps and reviews, own users only.

The recipe is fixed at registration. One known problem: SM198's pass recipe cost SM187 +0.07% curve, so the LR and schedule are chosen on developmental users before registration.

### Primary metric
SM188-arm instant LogLoss on benchmark rows at REF and in the app configuration (float32 weights, int6 low-rank state).

### Rule (S, then C)
- N188 vs K188 **and** N188 vs SM188 itself: each ≤ −0.05% with CI upper < 0.
- **Curve guard (N187):** B-ref and B-app curves vs SM187 itself, CI upper ≤ +0.05%.
- **Reported:** N187 instant, curve gains (likely the larger effect, per SM65), and slices.

**Honest prior:** SM65 suggests about −0.03% instant, below the bar. This is the most credible instant path available here, not a likely pass.

## Ranking against "maximum predictive accuracy on Big, including instant"
1. **A (EX10).** It has the higher chance of a verified gain: −0.08 to −0.10% on the schedulable curve is expected from stage 0, against a 0.05% bar. It is cheap (head-only) and deployable without a non-monotone curve. It does not move instant or Big's best research curve.
2. **B (EX11).** It is the only evidence-backed instant attempt, but the instant prior (−0.03%) is below the bar. Its larger plausible effect is on Big's curve (SM65 −0.17%), which would advance Big's best prediction where A cannot. It costs 4 Big trainings and the last unused user pool. A larger version (donations) is possible only on the owner's side.
