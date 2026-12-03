# EX06 result: the projected monotone Big curve stops at phase D

**Status: closed (2026-12-02) with the registered phase-D stop; confirmed by the owner.**

The follow-up table-representation experiment (EX07) is a separate representation/efficiency experiment. It does not continue EX06 and does not relax EX06's accuracy rule.
- The continue rule was not met.
- The fresh Big cohorts (S 500, C 765, from EX05's audit) were **not scored**. All 3,128 eligible users remain untouched.
- The final-test users were not used.
- No integration, no PR.

**Everything here is developmental.**
- The data are EX01's Big held-out set: 765 users, 31.37M benchmark reviews.
- That set was previously examined, and the REF − C0 difference had already been reported on it.

**Provenance.**
- Design: [design.md](design.md) (ea48b5eb).
- Implementation: e219b6d3.
- Phase D outputs: 2ffd632f ([phase-d/phase-d.md](phase-d/phase-d.md), `phase-d.json`, `checks.json`).
- Feasibility benchmark: `bench/`, `bench.json`.
- Compute: CPU only. Phase D took about 12 minutes on 16 workers; the benchmark took seconds.

## 1. Integrity (all pass, before any result was read)

| Check | Result |
|---|---|
| E1: C0 and REF reproduce EX01's recorded R3 C0 rows (765 users each) | pass, ≤ 1e-9 relative |
| E2: grid sampling = `ex01_curve` (max 1.8e-15); q non-increasing, within range, q = p where p already monotone; PAVA = independent min-max solver (max 1.4e-14) | pass (10,000 sampled curves; 40% already monotone on the grid) |
| E3: P non-increasing on a dense grid (2,052 points) | pass (largest increase 0) |
| E4: exact inverse = bisection (≤ 7e-11 days), endpoint rules | pass |
| E5: the fork's search on P = exact inverse | pass (100% agreement except 2 of 10,000 at ρ = 0.5, both at a day boundary within the fork's tolerance) |
| E6: float32 vs float64 | pass (max 4.6e-7 in probability at review times) |

## 2. Accuracy vs the shipped curve C0 (curve LogLoss Δ%, paired user bootstrap)

| Arm | Δ% vs C0 [95% CI] | users improved | within-user AUC Δ |
|---|---|---|---|
| REF (residual-inclusive, not deployable) | −0.156 [−0.217, −0.099] | 70.7% | +0.00058 [−0.00006, +0.00110] |
| INT (REF sampled on the grid, interpolated, not projected; diagnostic) | −0.156 [−0.217, −0.099] | 70.5% | +0.00057 |
| **P (registered candidate)** | **−0.057 [−0.117, +0.008]** | 65.2% | +0.00025 [−0.00036, +0.00072] |
| RM (running minimum; diagnostic) | +0.315 [+0.154, +0.511] | 47.6% | −0.00017 |

- **Continue rule: not met.**
  - The rule needs Δ ≤ −0.05% (met: −0.057%) **and** CI upper < 0 (not met: +0.008).
  - The safeguard passed: no slice has a point above +0.05% together with a CI lower bound above 0.
- **The grid and interpolation lose nothing.** INT equals REF to three decimals.
- **The projection itself retains only about a third of REF's gain** (−0.057 of −0.156).

## 3. Slices (Δ% vs C0 [95% CI])

| Slice | REF | P | RM |
|---|---|---|---|
| same-day re-reviews | −0.248 [−0.375, −0.151] | +0.059 [−0.073, +0.221] | +0.443 |
| elapsed < 1 hour | −0.243 [−0.360, −0.150] | +0.100 [−0.063, +0.312] | +0.225 |
| review right after a lapse | −0.332 [−0.518, −0.172] | −0.036 [−0.183, +0.133] | +1.279 |
| a card's first 3 answers | −0.027 [−0.109, +0.088] | −0.043 [−0.132, +0.044] | +0.710 |
| cards that eventually accumulate 128+ answers | −0.522 [−1.868, +0.031] | −0.242 [−1.090, +0.218] | −0.485 |
| light users (255) | −0.117 [−0.602, +0.404] | −0.384 [−0.893, −0.031] | +2.914 |
| mid users (255) | −0.169 [−0.273, −0.089] | −0.059 [−0.109, −0.007] | +0.368 |
| heavy users (255) | −0.156 [−0.225, −0.096] | −0.037 [−0.110, +0.044] | +0.145 |

**Measured:**
- REF's advantage is largest at short delays (same-day, < 1 hour) and right after a lapse.
- In exactly those slices, P keeps none of it: its points there are at or above C0's.
- RM is much worse than C0 overall and in nearly every slice.

## 4. Curves and intervals

**Projection.**
- P changes 61.6% of curves.
- The largest change per curve on the grid (|P − p_full|) has median 2.8e-5, 90th percentile 0.027, 99th percentile 0.18.

**Intervals.** 76,415 sampled curves, D_max 36,500 days.

| ρ | P vs C0: changed > 10% | P vs REF: changed > 10% | REF vs C0: changed > 10% |
|---|---|---|---|
| 0.80 | 23.3% (ratio 5-95%: 0.75-1.20) | 0.5% | 23.4% |
| 0.90 | 18.2% (0.80-1.17) | 0.4% | 18.3% |
| 0.95 | 15.4% (0.84-1.18) | 0.3% | 15.5% |

**Measured:** at the day-scale horizons that set intervals, P's intervals are essentially REF's. 84-90% are identical, and fewer than 0.5% differ by more than 10%.

## 5. Explanations (not established; for any follow-up design)

**Where the projection loses.** The measurements in §3-§4 are consistent with the projection costing accuracy mainly at **sub-day delays**, where:
- REF's curve is often non-monotone;
- pooling it with later points moves the short-delay predictions away from REF;
- RM, which instead clips to the running minimum, moves them further.

**Why intervals barely move.** Curve-based intervals are at least 1 day. That would explain why P's intervals match REF's while its same-day predictions do not.

**Not measured.** Where in time each curve's rises occur. EX06 did not record their location; that would be the first descriptive step of any follow-up.

## 6. Deployment feasibility (measured)

Standalone Rust micro-benchmark:
- release build, toolchain 1.99.0, single thread, AMD EPYC 7313P, median of 7 runs;
- 2,000 real Big curves;
- the fork's functions copied verbatim from release `595ad7fb6`;
- not a fork change.

| Operation | Fork today | EX06 table |
|---|---|---|
| One curve prediction | 1,649 ns (128 `powf`) | 18 ns (lookup + ln-t interpolation) |
| Curve construction, once per curve | (none) | 16.0 µs (129 × 128 multiply-add with the shared basis table, 129 sigmoids, PAVA) |
| One interval at ρ = 0.9 | 33.7 µs (fork search) | 0.06 µs exact inverse; 0.83 µs fork search on the table |
| Show-time, 4 answer buttons | 261 µs | 67 µs, including 4 constructions |
| Cached bytes per card curve | 1,033 (128 weights + 128 unused ahead logits) | 521 (129 f32 table) |
| Shared constants | (none) | 66.6 KB basis table plus grid, built once in 0.15 ms |

- The exact inverse agrees with the fork's search on the table for all 2,000 curves (ρ = 0.9, f32).
- **Replacing the cache.** The table could replace both cached vectors: the weights are read only by `predict_curve`, and the ahead logits by nothing. That is a state-format change.
- **Not specific to P.** These costs apply to *any* fixed-grid table curve, including a C0-equivalent table. They are measured, but they do not by themselves make P preferable.

## 7. Conclusion

- **Stop, per the registered rule.** The registered isotonic projection of the complete curve does not show a gain over the shipped curve that clears the 0.05% bar with confidence, even on development data: −0.057% [−0.117, +0.008].
- **This verdict covers this projection only** (unit weights, this grid). It does not apply to every monotone use of the residual.
- **Where REF's advantage lives.** It sits at short delays and post-lapse reviews, which this projection does not keep. At interval-setting horizons, P already reproduces REF's intervals.
- **The fresh Big cohorts stay reserved.**

## 8. Follow-up (descriptive, post-hoc): where REF curves rise, and where the projection loses REF's benefit

**Provenance.** Plan: [rises-plan.md](rises-plan.md) (c3583dd3, committed before running). Script: `ex06_rises.py`. Output: [rises/rises.json](rises/rises.json) (df2c4ccc).
- Same 765 users and 31.37M curves.
- The scan's per-user C0, REF and P losses reproduce EX06's phase D rows (max relative difference 1e-14).
- Curves are resolved on G257, the EX06 grid plus log-midpoints.
- **Nothing here changes EX06's registered stop.**

**Measured: where REF rises.**
- 64.3% of REF curves rise somewhere between 1 s and 36,500 days.
  - Before a post-lapse review: 97-98%, at every card-answer bin.
  - Other reviews: 50-59%.
- **When rises start** (by count):
  - 10-60 min: 23%;
  - 30-365 days: 25%;
  - each other bin: 5-9%.
- **Rise size by start time** (share of summed magnitude):
  - 30-365 days: 41%, the largest share. The mean rise is 0.014 there, against 0.004-0.011 elsewhere.
  - Under 10 minutes: 10%.
- **Duration.** 91% of rises last less than one doubling of time (one G257 step or two). Very few extend beyond a factor of 16.
- **Largest rise per curve.** It is above 0.03 in probability for 0.24M curves whose largest rise starts in the first 10 minutes, and for 2.9M curves whose largest rise starts at 30-365 days.

**Measured: where P loses REF's benefit at the actual benchmark delays.** P − REF totals +0.099% of C0's loss; it splits by delay × post-lapse as follows.

| Cell | share of reviews | share of the P − REF loss | REF vs C0 in cell | P vs C0 in cell |
|---|---|---|---|---|
| post-lapse, 1-10 min | 8.3% | **58%** | −0.12% | +0.36% |
| post-lapse, 10-60 min | 5.8% | **23%** | −0.17% | +0.10% |
| post-lapse, < 1 min | 1.7% | **11%** | −1.40% | −0.93% |
| other, 10-60 min | 6.3% | 4% | −0.13% | +0.01% |
| other, 6-24 h / 1-7 d / 7-30 d | 51.9% | 12% combined | −0.06% to −0.18% | −0.04% to −0.11% |
| post-lapse, ≥ 1 day (all bins) | 1.1% | −8% (P better than REF) | −0.6% to −3.3% | −1.0% to −3.2% |

- **Post-lapse reviews within the first hour carry about 92% of the loss.** They are 15.9% of reviews.
- Short-delay reviews that do not follow a lapse lose essentially nothing: under 1 min, 0%; 1-10 min, −0.03%.
- In the post-lapse first-hour cells, P's median |P − REF| is tiny (3e-5 to 8e-4). The 99th percentile is 0.1-0.2: **a minority of curves change a lot.**

**Explanation (consistent with these measurements; not established).**
- REF's post-lapse curves often dip at short delays and rise again within the hour.
- Pooling a rise with the points before it lifts the dip toward the later values. That would change exactly the predictions where REF beats C0.

**What this does not establish.** It does not show that monotonicity necessarily prevents retaining REF's benefit. EX06 tested one equal-weight projection. Other constructions could behave differently, for example weighting by review density, or a monotone head trained for post-lapse short delays. None is designed or run here.
