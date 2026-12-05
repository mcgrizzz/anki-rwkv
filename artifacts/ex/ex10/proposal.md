# EX10 proposal (not registered; awaiting the main session's go): a monotone residual head for Big, trained under the constraint

## Baselines
| Curve | What it is | Curve LogLoss evidence |
|---|---|---|
| **B-app**: SM187 mixture only | What the next-family fork schedules with (release fork: SM91s2's mixture, the same construction, −0.02% apart) | +0.235% [+0.153, +0.345] vs B-ref at 732 F6; +0.151% decisive REF |
| **B-ref**: SM187 residual-inclusive | Strongest comparable Big research curve (scorer, published numbers, teacher targets); non-monotone; not used by the fork | — |

SM187 (Big two-head with session inputs) is the strongest verified Big checkpoint. It is GO in SM187, curve ±0.03% vs SM91s2, and is packaged and parity-checked in next-family.

## Evidence
- **EX06:** unit-weight projection P keeps 37% of REF's gain and loses it at post-lapse < 1 h.
- **Stage 0** (this branch, 87ad0597; developmental EX01 Big held-out):
  - The density-weighted projection keeps 48% (WPs, stratum density) to 62% (WPx, user density, cross-fitted).
  - Most of the post-lapse first-hour benefit survives once the curve is fitted where reviews actually happen.
  - With per-user densities, the post-lapse day-scale loss disappears.
  - What stays out of reach is REF's genuine rises on post-lapse curves (WPx vs REF +0.059% [+0.019, +0.111]).
- **The mixture is already trained to stand alone.** Big's loss is 0.5 × the curve with the residual plus 0.5 × the mixture alone, so a mixture-only retrain has little room.
- **SM198:** a full continuation pass worsened SM187's curve by +0.07%.

## Candidate and matched control (head-only, from SM187)
**Shared setup.** Trunk and instant head frozen, so instant is bitwise SM187's. Curve heads are trainable: head_w, w_linear, head_ahead_logits, ahead_linear.
- `ahead_linear` is re-zeroed in **both** arms, so step 0 = B-app exactly in both.
- Same users (Big's own training users, SM198's list), same order, steps, optimizer, schedule and loss weights.

**Arms.**
- **M (candidate):** residual r = monotone transform of the 128 logits: r_0 = a_0, r_k = r_(k−1) + min(a_k − a_(k−1), 0).
  - The transform is identity on a non-increasing a, so any non-increasing residual is learnable.
  - The total logit (mixture plus r) is non-increasing in t.
  - Deployable cost: the fork already computes and caches the 128 logits; it adds the residual interpolation (upstream's proposed ~30-line fix) and the cumulative minimum at curve build. Bytes per card are unchanged against the release cache.
- **R (matched control):** free residual (today's head), with the same re-zeroed start.
  - R-app (mixture only) is the matched deployable control.
  - R-ref is the matched research curve.

**Sanity gate.** On developmental users, R-ref must come within +0.05% of SM187's B-ref. Otherwise the budget is insufficient and the result is indeterminate.

## Primary metric
Curve LogLoss of the deployable curve issued at assignment (the update row of the answer), scored against the next observed answer at its actual show-time delay.
- Benchmark rows, app configuration `fp32+lr2.16.4q6x8`.
- Δ% = Σ LogLoss × n ratio, paired user bootstrap with 2,000 draws.
- Instant is tracked separately; it is bitwise unchanged by construction, and that is verified.

## Decision rule (selection on reserved S, 500 users; confirmation on reserved C, 765 users; final test sealed)
**PASS (screen on S)** requires both:
- M vs R-app ≤ −0.05% with CI upper < 0;
- M vs B-app (SM187 itself) ≤ −0.05% with CI upper < 0.

**Guards.**
- Instant bitwise equal to SM187.
- M non-increasing on a dense grid, f32 included.
- Day-scale safeguard: no ≥ 1 d slice (post-lapse or other) with point > +0.05% and CI lower > 0 against B-app.

**Report.**
- M vs R-ref (the cost of monotonicity) and the share of REF's gain kept.
- Slices: post-lapse, successful recall, elapsed bins.
- Intervals at ρ 0.9.
- Fork parity and latency.

**Confirmation.** On C, the same primary rule, with nothing refitted.

**Next.** If confirmed, Small/Tiny distilled toward M's curve (they are distilled toward REF today), measuring the retained teacher gain at their deployment formats.

## Alternatives weighed
- **Ship the existing residual (upstream proposal):**
  - It closes the whole gap (−0.15% to −0.24%) with no training, but curves become non-monotone (64% rise somewhere).
  - This is a product decision, not an accuracy experiment. If it is accepted, M's value is "monotone at about 60% of REF's gain".
- **No-training monotone projection (WPs):** −0.075% [−0.122, −0.025]. It does not clear the bar with confidence.
- **Not chosen:**
  - a mixture-only retrain (already half of the objective);
  - another full pass (SM198: curve worse);
  - per-user recalibration (EX01 fails at assignment time; EX05 no go).

## Dependencies
- **SM187 master:** rebuilt from the next-family package (EX08 procedure). The file hash caveat applies; functional G0 against SM198's start-sm187 rows.
- **The Big cache cleanup (fork `big-curve-cache`) deletes the cached ahead logits** that both M and upstream's residual fix need. Hold its PR until the residual decision.
