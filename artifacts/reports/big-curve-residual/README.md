# The Big model's curve residual: the fork omits it, the benchmark and the teacher targets include it

For the fork owner. A technical report only: nothing here changes the fork, the release or any experiment. Any correction should be its own, separately evaluated change.

## Summary

- **Two different Big curves.** The Big two-head model (SM91s2, release `rwkv-family-2026-11-28`) predicts its recall curve in two parts: a 128-basis exponential mixture and a learned 128-point "ahead" logit residual, interpolated in time.
  - The training code, the benchmark scorer and the distillation targets for Small and Tiny all use **both parts**.
  - The release fork's `predict_curve` uses **only the mixture**. It computes and caches the residual, then never reads it.
  - This is deliberate and documented in the fork: the "deployed monotonic exponential-mixture base without the learned ahead residual" (`docs/rwkv-sm40-2026-10-20.MD:124`), and "the runtime ignores the big model's 'ahead' logit residual as before" (`docs/rwkv-big-leakfree-2026-11-10.MD`). A test enforces it (`predict_curve_ignores_ahead_logits_and_is_monotonic`).
- **Consequences:**
  1. Benchmark curve numbers reported for Big describe a curve the fork does not schedule with. On 765 held-out users the fork's curve has **+0.157% [+0.099, +0.217]** higher curve LogLoss (0.308528 vs 0.308046; 71% of users worse; within-user AUC −0.0006).
  2. The intervals differ. At target retention 0.9, **22.5% of sampled curves** get an interval more than 10% different (5th-95th percentile ratio 0.76-1.31).
  3. The residual is what makes curves non-monotone. **61%** of sampled residual-inclusive curves rise somewhere between 1 minute and 100 years (median largest rise 0.0023 in probability, 99th percentile 0.033). The fork's mixture never rises, which is the stated reason for omitting the residual.
  4. The fork pays for a residual it never uses: it computes it on every answer, and the cached curve of each card carries 128 unused floats (512 of its 1,033 bytes).
  5. Small and Tiny are distilled toward the residual-inclusive curve, which is not the Big curve users are scheduled with. Small and Tiny themselves are unaffected at inference: their residual is the constant 1e-5, which the fork does apply.

## Code references

**Fork, release commit `595ad7fb6` (JSchoreels/anki), `rslib/src/rwkv/engine.rs`:**
- `curve_head` (4468-4492) computes `ahead_logits` from `head_ahead_logits.0` and `ahead_linear` (4480-4484; weights loaded at 4232), for the basis head only.
- `ReviewCurve` (4879) holds `ahead_logits`, `weights` and `power`. Its cache codec writes `ahead_logits` (`cache_state_len` 4892, `write_cache_state_to` 4900).
- `predict_curve` (6719): the basis branch sums `weight * 0.9^(t / s_space)` and returns `1e-5 + (1 - 2e-5) * raw`. `ahead_logits` is never read.
- Test `predict_curve_ignores_ahead_logits_and_is_monotonic` (12630).

**Training repository** (`rwkv/model/srs_model.py`, same lines on `local-scorer-05c20ad5`; `origin/sm91s2` has them at 185 / 300-301):
- `interp` (193) linearly interpolates the 128 ahead logits on `point_space` at the elapsed time.
- `get_loss` (306-312): `curve_logits = log(basis / (1 - basis)) + interp(...)`, then `p_curve = sigmoid(curve_logits)` (`p_curve` stored at 397).
- Training, the benchmark scorer (`scripts/small_model_heldout.py`, `p_ahead`) and the teacher export (`scripts/sm11_replay_export.py:177`, `stats.p_curve`) all read this `p_curve`.

## Affected prediction paths in the fork

Every evaluation of a Big curve goes through `predict_curve`, so all of these use the residual-free curve:

| Path | Code (engine.rs @ `595ad7fb6`) | What it decides |
|---|---|---|
| Answer-button intervals at show time | `answer_intervals` 2118 → `unrounded_intervals_for_answer_curves` 6521 | the due date of every new answer |
| Current interval / S90 of a scheduled card | `current_intervals` 2144 → `interval_for_curve` 6479 | curve-due search, the explicit "Reschedule with RWKV-Curve" (`rslib/src/scheduler/rwkv.rs:269-323`) |
| Current curve retrievability | `current_curve_retrievability` 6706 (called at 1033 and in `predict_many`) | Card Info, stats, curve-retrievability search |
| Workload simulation and forecast | `selected_answer_intervals_for_inputs` 2645; `workload_forecast.rs:493` | simulated due dates |

Queue order and RWKV-Instant use the instant (button) head and are unaffected.

## Numerical example

These are release SM91s2 curves from the EX01 held-out dumps (w8+s8, show-time inputs): 4,000 curves, 100 from each of 40 random held-out users. One curve, chosen as a 90th-percentile difference among curves with 5-60 day intervals:

| elapsed | 1 d | 3 d | 7 d | 30 d | 90 d | 365 d |
|---|---|---|---|---|---|---|
| with residual (benchmark, training, teacher) | 0.9922 | 0.9829 | 0.9619 | 0.8111 | 0.6100 | 0.4388 |
| fork (mixture only) | 0.9912 | 0.9785 | 0.9546 | 0.8446 | 0.6727 | 0.4227 |

**Interval at 90% target retention:** 15.4 days with the residual, 18.4 days in the fork (first crossing on a 200-point log grid).

Across the 4,000 curves, at each review's real elapsed time, p(with residual) − p(fork) has:
- median +0.00005;
- 5th-95th percentile −0.011 to +0.010;
- mean |Δ| 0.0043;
- max |Δ| 0.16.

## Options, for the owner to weigh (none taken here)

- **Keep the mixture-only curve** (monotone, today's behaviour). Optionally:
  - report Big's benchmark numbers on the residual-free curve, so they describe the shipped curve;
  - stop computing and caching the unused residual (a state-format change).
- **Use the residual** with a monotone repair, for example a running minimum over time or PAVA on the search grid. That is a scheduling change, needing its own evaluation and parity vectors.
- **Retrain Big without the residual,** or distil Small and Tiny toward the shipped curve. That changes training, so it is a separate experiment.

## Reproduce

`big_residual_numbers.py` (in this folder) on the EX01 held-out all-scope dump of Big (`EX01_DUMP_CURVE=1 EX01_DUMP_CURVE_SCOPE=all`); output in `big-residual-numbers.json`. The aggregate LogLoss comes from EX01's R3 rows: `artifacts/ex/ex01/fit/ex01-r3-rows-big-{scorer,fork}.jsonl` on branch `ex01`, variant C0.
