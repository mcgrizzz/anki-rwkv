# EX05 result: assignment-time calibration stops at phase D

**Status: closed (2026-12-02; confirmed by the owner after the λ = 300,000 check in §2).**
- The registered continue rule was not met. EX05 stopped after phase D, as pre-registered.
- The fresh Big selection and confirmation cohorts were **not scored**: all 3,128 eligible Big users remain untouched and reserved.
- The 500 final-test users were not used.
- No product integration.

Everything below is **developmental**:
- it is computed on EX01's previously examined held-out sets (765 users per model);
- it is in-sample for every λ, so any best-λ figure is optimistic.

**Provenance.**
- Design: [design.md](design.md): b053605d, amendment A1 4b7f3fa3.
- Implementation: 83e27860, check-harness fix 381141b9.
- Outputs: 965cf122 ([phase-d/phase-d.md](phase-d/phase-d.md), `phase-d.json`).
- Phase D ran on CPU only, using EX01's existing dumps (21:47-22:24). No GPU was used.

## 1. Integrity (all pass)

| Check | Result |
|---|---|
| 1. EX05 replay reproduces EX01's recorded R3 rows (C0, T, T_assign, IT, IT_assign), all models and curves | 3,825 rows per run, max relative difference ≤ 1.0e-13 |
| 2. T+BT (latest) reproduces EX01's recorded T+BT rows (scorer curve) | 765 users per model, max relative difference 0 |
| 3. λ = ∞ equals C0 exactly | pass (Small, Tiny, Big fork) |
| 4. Leak test: flipping every outcome at or after the previous answer leaves the parameters used for the review bitwise unchanged (every IT_assign λ, T_assign, T+BT_assign); the flips do change later fits | pass (8 users × 5 reviews per model) |

The first pipeline run stopped at a bug in the check harness: a metadata key matched the check filter, and it crashed before comparing anything. The checks were fixed and rerun on the same replay rows, and no result was read in between (log `ex05-phase-d-run1.log`).

## 2. Continue rule and candidate path (assignment time, Δ% curve LogLoss vs C0 [95% CI])

| λ | Big, fork curve | Big, scorer curve | Small | Tiny |
|---|---|---|---|---|
| 30 (EX01) | +0.103 [−0.048, +0.243] | +0.125 [−0.023, +0.268] | +0.109 [+0.060, +0.160] | +0.111 [+0.059, +0.165] |
| 300 | −0.004 [−0.113, +0.085] | +0.025 [−0.082, +0.127] | +0.032 [−0.002, +0.065] | +0.029 [−0.010, +0.066] |
| 3,000 | **−0.032 [−0.076, −0.000]** | −0.024 [−0.066, +0.007] | −0.008 [−0.024, +0.009] | −0.012 [−0.032, +0.006] |
| 30,000 | −0.004 [−0.011, +0.001] | −0.003 [−0.011, +0.002] | −0.001 [−0.004, +0.002] | −0.003 [−0.007, −0.000] |
| 300,000 | 0.000 | 0.000 | 0.000 | 0.000 |

- **λ = 300,000 (registered) was computed** for every model and curve, at assignment time and latest (`phase-d.json`, arms `IT_assign@300000` and `IT@300000`). At that strength no refit moved θ from 1 for any of the 765 users of any model: per-user loss equals C0 exactly (0 users differ; last θ = 1 for all). Its Δ is therefore exactly 0, not rounded.
- **Rule: not met.** Big (fork curve) needed some λ with Δ ≤ −0.05% and CI upper < 0. The closest was λ = 3,000, at −0.032% with a CI upper bound of −0.000. That is short of the 0.05% practical threshold even in-sample.
- **What a stronger prior does.** It removes most of the assignment-time harm (+0.10% at λ = 30 → about 0). The largest gain it leaves is about 0.03% (Big) and about 0.01% (Small, Tiny).
- **What it costs at review time.** The same λ cuts the latest-θ gain: Big IT −0.274% at λ = 30 → −0.107% at λ = 3,000. Small −0.109% → −0.061%.

## 3. Baselines (assignment time unless stated)

| Model | T_assign | **T+BT_assign** | T+BT (latest, for reference) |
|---|---|---|---|
| Small | +0.153 [+0.102, +0.204] | +0.230 [+0.159, +0.309] | −0.236 [−0.329, −0.163] |
| Tiny | +0.149 [+0.096, +0.205] | +0.254 [+0.172, +0.345] | −0.257 [−0.338, −0.187] |
| Big, fork curve | +0.129 [−0.015, +0.269] | +0.202 [−0.002, +0.404] | −0.496 [−0.714, −0.338] |
| Big, scorer curve | +0.166 [+0.026, +0.303] | +0.210 [−0.001, +0.416] | −0.477 [−0.702, −0.322] |

- **T+BT at assignment time, the previously unchecked baseline, is worse than no correction on every model.** It is also worse than T_assign.
- It is **not** a promising follow-up: its review-time advantage over T reverses at assignment time.

## 4. Descriptive pattern (D2.1; consistent with several explanations, not an identification)

Gap = Δ(IT_assign, λ = 30) − Δ(IT latest, λ = 30), as % of C0 within the cell.

| Fit maturity at assignment (completed blocks) | Small gap | Big (fork) gap | Big IT_assign Δ | Big IT latest Δ |
|---|---|---|---|---|
| 1-3 | +0.76 [+0.50, +1.05] | +2.20 [+1.11, +3.40] | −0.04 | −2.24 |
| 4-15 | +0.50 [+0.38, +0.64] | +1.38 [+0.65, +2.63] | +0.38 | −1.00 |
| 16+ (92% of reviews) | +0.20 [+0.15, +0.24] | +0.28 [+0.20, +0.37] | +0.08 [−0.07, +0.22] | −0.20 [−0.37, −0.07] |

Within the 16+ row, by interval length (Big, fork; Small is similar):

| Interval | < 1 d | 1-6 d | 7-29 d | 30+ d |
|---|---|---|---|---|
| gap | +0.001 | +0.049 | +0.295 | +1.309 |

- **The gap narrows as the fit matures, but does not close.** In mature fits, assignment-time θ is still no better than no correction (Small and Tiny: worse, with CIs above 0). Latest θ is better.
- **Within mature fits, the gap grows steeply with interval length.** It is close to zero for same-day reviews and above 1% for intervals of 30 days or more.
- **Most of the review-time gain comes from long-interval reviews.** For those, latest θ is fitted on outcomes observed during the interval, which is information that does not exist when the interval is set. That is a property of the latest-θ protocol, measured here; it is not a mechanism claim.
- **Registered reading: indeterminate.** Pattern A failed, because mature IT_assign is not below 0. Pattern B's first criterion failed: the mature gap is 26% (Small) and 13% (Big) of the 1-3 gap, below the two-thirds bar. Its interval criterion held: CI lower bound > 0.
- The table is consistent with:
  - early-fit noise, since the gap shrinks with maturity;
  - an interval-length effect, since the gap grows with interval and persists in mature fits.

  Card maturity, history length and user selection are entangled with both, so neither explanation is identified.

## 5. Exploratory (D2.2; not a drift test, A1.3)

- **Data:** block-only θ estimates on users with at least 8 usable blocks (751 Small, 751 Tiny, 728 Big).
- **Ratio of between-block variance to card-clustered within-block variance:** median 6.2-8.6; 92-95% of users above 2.
- **Lag-1 autocorrelation:** about 0.27.
- **The ratio is not interpreted.** Block estimates share cards, and the clustered variance came out smaller than the naive one. That is unexpected: it suggests negatively correlated scores within a card. The calculation therefore cannot support a sampling-noise reading.

## 6. Conclusion and scope

- **Stop.** The registered candidate was I-T with its prior strength re-selected for the assignment-time objective. It shows no plausible gain at the 0.05% threshold on development data, even in-sample.
- **The conclusion is limited to the candidate tested.** It is not a verdict on every assignment-time calibration. Horizon-aware or drift-aware forms were not tested.
- **The interval-length pattern** would be the starting point for any such design. Expect assignment-time headroom to be small: in-sample, the best shrinkage recovered about 0.03% on Big.
- **No claim about retention or workload** is made or implied.
- **The fresh Big cohorts S and C (1,265 users) and the other 1,863 eligible Big users stay reserved and untouched** for any later Big experiment. The selection and confirmation files are in this folder.
- Small and Tiny still have no untouched cohort (design §8).

## 7. Cost

- About 37 minutes of CPU on the server (24/16 workers), from existing dumps.
- 0 GPU-hours.
