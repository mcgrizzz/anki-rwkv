# EX03 result: per-stream output gates on a frozen release Small — no go

Pre-registered design: [design.md](design.md), with amendments A1-A3 and an erratum. Full review package, with methods, checks, tables, code excerpts, limitations and missing evidence: [REVIEW.md](REVIEW.md).

## Result

Neither arm passed the screen, so confirmation was not run, per the registered rule.

The table compares each selected arm with A0 (the release Small, SM118) on the 732 set: 723 users, 30,479,310 benchmark reviews, scored on GPU 0 with `w8+s8` and show-time inputs. Intervals are 95%, from a paired user bootstrap (2,000 resamples, seed 0).

| Arm (selected configuration) | Instant Δ% (primary) | Curve Δ% | Users improved (instant) | Screen go |
|---|---|---|---|---|
| G1: 5 constant gates (lr 3e-4, lam 1e-3) | +0.0017 [+0.0008, +0.0026] | +0.0013 [−0.0028, +0.0049] | 44.0% | no |
| G2: 5 affine input gates, 325 parameters (lr 3e-4, lam 1e-3) | +0.0044 [+0.0027, +0.0061] | +0.0071 [+0.0012, +0.0142] | 39.7% | no |

The go rule required an instant Δ of at most −0.05% with the CI upper bound below 0. Both arms were slightly **worse** than the release model on the instant head, and G2 was also worse on the curve head. Within-user AUC fell slightly for both arms.

On the 100 internal validation users, A0's instant LogLoss was lower than that of all 8 trained configurations. The registered selection reproduces exactly from the raw rows.

## What the gates did

- **Gates moved.** The gates moved away from zero and changed predictions. The backbone stayed bitwise identical to the release model in all 8 runs.
- **Learned multipliers.** Effective multipliers (1 + a) on the layer residuals:
  - G1: card 0.990, deck 0.977, note 0.975, preset 1.017, user 0.997.
  - G2: per-row values from 0.68 to 1.30, with step means of 0.94-1.00. Variation is largest on the last deck layer (28% of rows outside ±10%).
  - No multiplier was negative, in any slice, for either arm.
- **Flat training loss for G1.** Across the G1 configurations, paired per-update training losses differ by at most about 5e-6: the same batches, seeds and dropout masks give an almost flat objective. The G1 gates stop moving after about 700 of the 944 users.
- **G2 clipping.** G2's gate gradients were clipped (norm > 0.5) on 30% of updates at lr 3e-4 and 54% at lr 3e-3.

## Scope of the no go

This result covers only what was run:
- per-stream constant or affine output gates, shared across a stream's interleaved layer steps;
- added to the frozen release Small;
- trained for one pass over 944 users (67.3M reviews);
- under the release recipe's objective: SM91s2 replay KD at alpha 0.5, dropout on, full-history forward context through carried deploy-precision state, and a 32,768-review gradient horizon.

The design text had described the training context as "32,768 reviews, not full history". That was wrong: the release path that actually ran uses a single lane, so state carries across the whole history. See REVIEW.md §1.1 and the erratum in design.md.

The result does **not** show:
- that the backbone is optimal;
- that the gates were under-trained;
- that gating is ineffective in general.

Joint training, unshared per-layer gates, gates trained on the evaluation objective or without dropout, and G2 with normalised inputs remain untested.

## Missing evidence (no further experiments run)

- **Zero-gate baseline.** The training loss with zero gates on the same batches would show whether the gates lowered the training objective at all. It needs one lr = 0 run (about 44 min).
- **Path equality.** Trainer-path vs scorer-path equality was tested only at zero gates, not for trained gates.
- **Gate dump.** No with/without test shows that the opt-in gate dump leaves predictions unchanged.
- **Smoke-step error.** The cause of the failed trainer smoke step in proof ticket 000087 is not recorded. The smoke passed on re-run.

## Costs

- **Compute:** about 7.25 GPU-hours against a cap of 12.2. Training took 5.81 of those (8 runs × 43.5 min).
- **Parameters:** gates add 20 bytes (G1) or 1,300 bytes (G2) and no state.
- **Inference time:** +4-5% scorer time measured, but with the gate-dump trace on, so this overstates the gates' own cost.
