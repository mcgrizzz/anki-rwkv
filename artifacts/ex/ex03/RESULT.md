# EX03 result: per-stream output gates on a frozen release Small — qualified no go

Pre-registered design: [design.md](design.md), with amendments A1-A3 and erratum E1. The full review package, with methods, checks, tables, code excerpts, limitations and the review follow-up, is [REVIEW.md](REVIEW.md).

## Result

The two selected checkpoints failed the screen under the tested recipe, so confirmation was not run, per the registered rule.

The table compares each selected checkpoint with A0 (the release Small, SM118) on the 732 set: 723 users, 30,479,310 benchmark reviews, scored on GPU 0 with `w8+s8` and show-time inputs. Intervals are 95%, from a paired user bootstrap (2,000 resamples, seed 0).

| Arm (selected configuration) | Instant Δ% (primary) | Curve Δ% | Users improved (instant) | Screen go |
|---|---|---|---|---|
| G1: 5 constant gates (lr 3e-4, lam 1e-3) | +0.0017 [+0.0008, +0.0026] | +0.0013 [−0.0028, +0.0049] | 44.0% | no |
| G2: 5 affine input gates, 325 parameters (lr 3e-4, lam 1e-3) | +0.0044 [+0.0027, +0.0061] | +0.0071 [+0.0012, +0.0142] | 39.7% | no |

The go rule required an instant Δ of at most −0.05% with the CI upper bound below 0. Both checkpoints were slightly **worse** than the release model on the instant head. On the 100 internal validation users, A0's instant LogLoss was lower than that of all 8 trained configurations.

An independent review reproduced both configuration selections and all four screen changes and CIs.

**This is a failure of the tested checkpoints and recipe, not evidence against useful gating in general.** The recipe:
- per-stream gates shared across a stream's interleaved layer steps, on the frozen release Small;
- one pass over 944 users (67.3M reviews);
- the release recipe's dual-head, KD-mixed objective (SM91s2 replay targets, alpha 0.5, four-rating instant loss), with dropout on;
- AdamW, peak lr ∈ {3e-4, 3e-3}, lam ∈ {0, 1e-3}.

**Training context (correcting the design text).** Training had a **full-history forward context**: each later window starts from the carried, detached, deploy-precision state. Only the **backpropagation horizon** was 32,768 reviews. The design had said "32,768 reviews, not full history" (erratum E1, REVIEW.md §1.1).

## Review checks (REVIEW.md §7)

- **Gate dump on vs off.** G1 and G2 were rescored on all 723 users without the trace. Rows and all 30,479,310 per-review predictions are **bitwise identical** to the screen run.
- **Trainer vs scorer forward with non-zero gates.**
  - On identical inputs (float32, no dropout, zero start state, carried state across 2,048- and 32,768-review boundaries), the trainer's carried-state path and the scorer's forward agree within **7.7e-7** for A0, G1 and G2.
  - The scorer's own pipeline differs from the trainer-built inputs only through its random id/day code draw. The difference is the same size as changing that draw within the scorer, and it is present for the release model too. It is not a gate-path defect; no path needed repair.
- **Matched zero-gate training-loss diagnostic.** Forward only, on 100 stratified training users (288 windows, 7.7M reviews). The harness reproduces logged training losses bitwise; the real trainer, resumed from snapshots, reproduces its own 152 remaining updates bitwise. Measured against zero gates on the same windows, seeds and dropout masks:
  - **The gates lowered the training objective only slightly:** G1 −0.0031% [−0.0053, −0.0010], G2 −0.0036% [−0.0077, +0.0005].
  - **The loss decline over the training order is not gate learning.** The run's 2.1% decline is about 600× that effect.
  - **The objective's gain did not carry over to the selection metric.** With dropout off, hard-label binary instant LogLoss on these training windows got **worse**: G1 +0.040%, G2 +0.063%, CIs above 0. The KD objective still improved. With dropout on, the binary metric was unchanged.

## Limitations that bear on the result

- **Objective ≠ metric.** Training optimised a dual-head, KD-mixed objective with four-rating classification for the instant head. Selection and the go rule judged hard-label binary recall LogLoss. The diagnostic shows the two moving apart on the training users themselves.
- **Dropout precedes the gate.** Layer dropout acts inside each layer, so the gated residual `y − x` contained dropout noise in training but not at scoring. That the gates compensate for this noise is a **hypothesis**, not a demonstrated explanation. The diagnostic's dropout-on/off contrast is consistent with it but does not isolate it.
- **Small's curve head.** Small uses the three-component GRU curve head with no learned ahead residual (constant 1e-5). Only the teacher's targets include Big's learned residual.
- **The plateau does not show convergence.** The G1 gates move little after about user 700, but the learning rate was then 9.2% of peak (0.5% at user 900), and 97.7% of the summed lr came before user 700.
- **Other limitations:** one training seed and order; selection on 100 users; gates shared across a stream's layers.

## Effective gates

Effective multipliers (1 + a) on layer residuals:
- G1: card 0.990, deck 0.977, note 0.975, preset 1.017, user 0.997.
- G2: per row from 0.68 to 1.30, with step means of 0.94-1.00.

No multiplier was negative, so no layer's residual was reversed. Magnitude is not importance.

## Costs

- **Compute:** about 7.25 GPU-hours for the experiment (cap 12.2) and 0.84 GPU-hours for the review checks.
- **Parameters:** gates add 20 bytes (G1) or 1,300 bytes (G2) and no state.
- **Inference time:** with the dump off, scorer time is +0.2% (G1) and +3.7% (G2) vs A0 (single runs).

## Not done

- No further gate sweep.
- A follow-up should be a separately pre-registered experiment informed by EX02. A simple G1 arm with dropout off and a binary-recall-aligned objective is a candidate, not an established remedy.
