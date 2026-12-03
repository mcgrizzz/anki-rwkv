# EX05: assignment-time per-user curve calibration: is EX01's gain lost to stale or to unstable θ, and does a prior chosen for assignment time recover it?

Pre-registered design. It is committed before any EX05 code beyond the cohort audit and draw (ids and review counts only), and before any new result is inspected. Author: mcgrizzz (fork of JSchoreels/anki-rwkv), with an AI agent (Claude), 2026-12-02, following the owner's specification after EX04.

**Scope.** This is a predictive-accuracy experiment only. **Product integration is out of scope.**
- No fork code is written or changed.
- The EX01 fork patches stay as they are.
- Any integration would be a separate decision, after EX05 and only if its evidence supports one.

## 1. Measured background (EX01; facts)

**Curve LogLoss Δ vs C0 on EX01's held-out sets (EX01 RESULT.md §1-2):**

| Model | T, latest θ (review time) | IT, latest θ | IT_assign (assignment time) | T_assign |
|---|---|---|---|---|
| Small | −0.144% [−0.186, −0.108] | −0.109% [−0.145, −0.076] | +0.109% [+0.060, +0.160] | +0.153% [+0.102, +0.204] |
| Tiny | −0.153% [−0.198, −0.114] | −0.114% [−0.157, −0.075] | +0.111% [+0.059, +0.165] | +0.149% [+0.096, +0.205] |
| Big, fork curve | −0.318% [−0.483, −0.204] | −0.274% [−0.428, −0.166] | +0.103% [−0.048, +0.243] | +0.129% [−0.015, +0.269] |

**How T is fitted:**
- θ is one per-user scale on the curve's time axis.
- It is fitted online: refit every 500 fit reviews, on a 97-value grid with log2 θ in [−4, 4].
- MAP estimate with the identity-centred prior `λ (ln θ)² / 2`, λ = 30 pseudo-reviews.

**How λ was chosen.** By 5-fold cross-validation over the 732 screen users, against the **latest-θ** objective. Every fold of every model chose 30.

**Not yet checked at assignment time.** T+BT was confirmed at review time on all three models. It has never been evaluated at assignment time.

**EX01's own description of the R3 loss.** The loss is concentrated in reviews whose interval was set several refits earlier, often before θ settled. Same-day re-reviews are almost unaffected. This is descriptive: it does not separate how mature the fit was from how long the interval was.

## 2. Hypotheses (mechanisms; not established)

**H-P: a persistent trait.**
- θ_u reflects a stable property of the user (forgetting speed relative to the model).
- If true, a θ estimated from enough history should help at assignment time too. EX01's assignment-time failure would then have to come from estimation problems (H-I).

**H-I: early-fit uncertainty or parameter instability.**
- Early refits are noisy: few blocks, and a flat likelihood.
- An interval assigned under a noisy early θ carries that error for the whole interval. The latest θ wins because it is fitted on more data.
- **Predictions:**
  - the assignment-time loss is concentrated where few blocks were complete at assignment;
  - it disappears, or turns into a gain, for mature fits;
  - independent per-block estimates vary across blocks about as much as their sampling noise implies.

**H-T: transient user conditions.**
- What latest θ captures is a current state (recent study conditions, load, life events), not a stable trait. It is informative about outcomes shortly after it is estimated, and less so later.
- An interval spans time in which the condition changes, so the θ in force at assignment is stale by the time of the outcome, however well it was estimated.
- **Predictions:**
  - the gap between latest θ and assignment-time θ persists in mature fits;
  - it grows with interval length;
  - independent per-block estimates vary more than sampling noise (excess between-block variance).

**How the three relate.** H-I and H-T can both hold, and H-P is compatible with H-I. EX05 measures which pattern dominates descriptively (§6, D2). It does not claim to identify the mechanism.

**What does and does not count as evidence.** A narrow confidence interval or a stable recent θ history does **not** establish that θ will stay appropriate throughout a future interval. The only evidence EX05 accepts on that question is the outcome at the end of the interval, which is the assignment-time objective.

## 3. Primary candidate: re-select the existing prior's strength for the assignment-time objective

**What EX01's prior already does.**
- The prior is Gaussian on ln θ, added to the summed log loss of the fit reviews.
- The MAP estimate therefore already shrinks toward θ = 1 in proportion to how uninformative the data are: when the summed log loss is flat in θ (few reviews, or reviews insensitive to the time scale), λ dominates; when the data are informative, they dominate.
- That **is** uncertainty shrinkage in the Laplace sense: the shrinkage factor is λ / (λ + observed curvature).

**Why not add separate uncertainty-based shrinkage.** A curvature- or posterior-variance-based scheme would largely duplicate the existing prior with a different λ. Its only extra ingredients would be:
1. an uncertainty that does not shrink as fit reviews accumulate (for example, from block-to-block disagreement). That models drift, so it is a response to H-T, not to estimation uncertainty;
2. a shrinkage that depends on the length of the interval being assigned. That is also a response to H-T.

**Why choose λ instead.** Choosing λ against the assignment-time objective is the minimal test of H-I:
- it is one existing hyperparameter, already in the tested fork patch;
- it is evaluated on the right objective;
- it adds no new estimator.

**What reselection cannot do.**
- Reselecting λ cannot fix staleness: under H-T, a larger λ can at best move IT_assign toward C0 (Δ → 0), not below −0.05%.
- EX05 therefore does **not** assume that shrinkage fixes staleness.
- Forms that would address H-T (horizon-dependent θ, discounting older blocks, drift-aware shrinkage) are **not** tested in EX05. They are candidates for a separate design only if the D2 diagnostics show H-T dominating.

**Candidate P (exact definition):**
- **Fit population and protocol:** I-T, EX01 A5.
  - Every answered review of a card that already has a curve from an earlier answer, from the user's first review, in canonical order.
  - Contribution: the log loss of "not Again" under the card's stored curve at the real elapsed time, with the `t ≥ 1` clamp on the real time and every time constant scaled by θ_k.
  - Accumulator C[k] over the 97 grid values.
  - Refit after every 500 fit reviews: `k* = argmin_k C[k] + λ (ln θ_k)² / 2`, first minimum.
- **Timing (A5 timing correction):**
  - a review is predicted with the θ in force just before the card's previous answer, i.e. fitted only on fit reviews strictly before that answer;
  - the first assignment uses θ = 1.
- **λ grid:** {30, 300, 3,000, 30,000, 300,000}. λ = 30 is EX01's; 300,000 is near C0 for every user. Five values, one hyperparameter per model, never per user.
- **Curves:** Big uses the release fork's residual-free curve (what the fork schedules with; C0 is that curve at θ = 1). The scorer curve is reported for reference. Small and Tiny use their 3-term mixture (constant residual 1e-5, identical in fork and scorer).

## 4. Baselines (all evaluated at assignment time)

| Arm | Definition |
|---|---|
| C0 | no correction (θ = 1; the model's own curve) |
| IT_assign(30) | candidate P at λ = 30: EX01's frozen T rule, I-T fit population (R3's IT_assign) |
| T_assign | EX01's own protocol (benchmark reviews only), λ = 30, assignment-time θ (R3) |
| **T+BT_assign** | **new.** EX01's T+BT: θ, then bias and temperature on the resulting logit, by alternating minimization (3 rounds). Benchmark fit population, EX01's frozen per-model priors. Each review is predicted with the (θ, a, b) fitted on benchmark reviews strictly before the card's previous answer |

- **Latest-θ versions** (IT, T, T+BT) are reported beside each arm, so the timing effect is visible.
- **T+BT_assign is a baseline, not a candidate.** EX05 does not switch candidates on its result. If it meets the go thresholds in development, that is reported as an unexpected developmental signal for a separate design.

## 5. Causality rules (all arms)

- Every prediction uses only the correction available when the interval was assigned.
- Any stability or uncertainty statistic used in D2 is descriptive: it is never fed into a prediction. EX05 has no arm that uses one.
- λ is a cohort-level choice. In phase S it is chosen on the selection cohort and frozen before confirmation. No confirmation user's data enters the choice.
- **Integrity checks** (before any EX05 result is read; failures stop the dependent steps):
  1. **R3 reproduction.** The EX05 replay reproduces EX01's recorded R3 rows for IT_assign(30), IT, T_assign and T on the held-out sets of all three models (Big: both curves), within 1e-9 relative per user.
  2. **T+BT reproduction.** The T+BT latest-θ arm reproduces EX01's recorded T+BT rows within 1e-9 relative per user.
  3. **C0 limit.** With λ = +∞, every arm reproduces C0 exactly.
  4. **Leak test.** On 8 users per model, randomly flipping the outcomes of every review at or after a card's previous answer must leave the θ (and a, b) used for that review bitwise unchanged. This holds for every arm and every λ.

## 6. Phase D: development on previously examined users (CPU only)

**Data.** EX01's existing dumps:
- the all-scope dumps `small-heldout-all`, `tiny-heldout-all` and `big-heldout-all` for the I-T arms;
- the benchmark dumps `*-heldout` for T, T_assign and T+BT_assign.

These are EX01's held-out sets:
- Small/Tiny: `users-heldout-small-tiny.json`, 765 listed.
- Big: `users-heldout-big.json`, 765.

**Previously examined** by EX01 (T both timings; BT and T+BT at review time) and, for Small/Tiny, by upstream SM181/SM183/SM185 decisions. **Everything in phase D is developmental:** in-sample, optimistic for any choice made in it, and not evidence for adoption.

**D1. Baselines.** C0, IT_assign(30), T_assign and T+BT_assign (plus the latest-θ versions) for all three models.

**D2. Hypothesis diagnostics** (descriptive; read with the stated confounding):
1. **Maturity × interval table.** Δ% vs C0 of IT_assign(30) and of IT (latest), and their gap, in cells of:
   - fit maturity at assignment: completed I-T blocks k_a ∈ {1-3, 4-15, 16+}. k_a = 0 uses θ = 1 and equals C0;
   - interval length: elapsed time < 1 day, 1-6 days, 7-29 days, 30+ days.

   Paired user bootstrap CIs per cell. **Confounding:** interval length correlates with card maturity and with the user's history length. The table is repeated within card answer-number bins (≤ 3, 4-16, 17+) as a check, with no new rule.
2. **Excess between-block variance of θ.**
   - Users: those with at least 8 I-T blocks.
   - Fit each block on its own: block-only MAP, λ = 3, same grid.
   - Within-block sampling variance of ln θ: from the curvature of that block's C[k] at its minimum (second difference on the grid).
   - Report the ratio R = observed between-block variance of ln θ / mean within-block sampling variance, per user (median, share with R > 2), and the lag-1 autocorrelation of block deviations.
   - R ≈ 1 is consistent with stationarity plus noise. R ≫ 1 indicates drift.
   - **Pre-specified readings,** recorded, not a gate:
     - *H-I dominant:* in the 16+ maturity row, IT_assign(30) has Δ < 0 with CI upper < 0, and median R ≤ 1.5.
     - *H-T dominant:* in the 16+ row, the IT − IT_assign gap is at least two thirds of the 1-3 row's gap and grows with interval length; median R > 2.
     - Otherwise: indeterminate (mixed).

**D3. Candidate path.** IT_assign(λ) for λ in the grid, all three models, with Δ% vs C0 and CIs. In-sample and optimistic.

**Continue rule (D → phase S).**
- Phase S runs only if, on **Big's** development set (fork curve), some λ in the grid gives IT_assign Δ ≤ −0.05% with CI upper < 0.
- Big is the only model with an eligible untouched cohort (§8).
- Because the λ is chosen in-sample, this is a necessary condition, not evidence of a gain.
- **Otherwise EX05 stops after phase D:**
  - results are reported as developmental;
  - no fresh user is scored, so all 3,128 eligible Big users stay untouched.
- **Small and Tiny** phase D results never trigger a confirmatory step (no eligible cohort). A signal there is reported as developmental with the route in §8.

## 7. Phases S and C: Big only, fresh cohorts (conditional on the continue rule)

**Cohorts.** Drawn before this design was committed, from user ids and review counts only, by `ex05_draw_cohorts.py` (seed 5, stratified by history length, ≤ 650,000 reviews):

| Cohort | File | Users | Reviews (all) | sha256 |
|---|---|---|---|---|
| S, selection | `users-select-big.json` | 500 | 34,611,968 | 7d598ffea013f9635af5cdf64cea33eb8af020de616d9e72ce949eb4c87d22b4 |
| C, confirmation | `users-confirm-big.json` | 765 | 53,549,764 | 387b13bc379c926695797aecdea4485aeb4ac82e3616943db2686bd521f29e00 |

The remaining 1,863 eligible users are reserved and are not scored in EX05.

**Scoring** (both cohorts, only when reached):
- Big two-head release, `w8+s8`, show-time inputs, deleted cards `neighbour`, EX01's scorer path.
- All-scope curve dump (`EX01_DUMP_CURVE=1`, `EX01_DUMP_CURVE_SCOPE=all`), with a label DB for the cohort.
- EX01's 8-user scorer reproduction and dump-neutrality checks run before either cohort is scored.

**S, selection.**
- For each λ in the grid, compute IT_assign(λ) review-weighted curve LogLoss (fork curve) on S.
- Choose the λ with the lowest value. The tie set is every λ within 1e-4 relative of the best; take its largest λ (closest to no correction).
- **Proceed to C only if** the chosen λ has Δ ≤ −0.05% vs C0 with CI upper < 0 on S. Otherwise stop with no confirmation.
- The selection and its numbers are committed before C is scored.

**C, confirmation** (λ frozen, nothing refitted).
- **Go:** IT_assign(λ*) on C, fork curve, vs C0: CI upper < 0 **and** Δ ≤ −0.05%.
- **Also reported, with no rule:**
  - IT_assign(30);
  - latest-θ IT(λ*);
  - the scorer curve;
  - within-user AUC;
  - user-averaged Δ and the share of users improved;
  - EX01's slices (same-day, post-lapse, first 3 reviews, cards that eventually accumulate 128+ answers, light/mid/heavy users), as "detected regression" or "no detected regression";
  - the distribution of θ.
- T+BT_assign is not scored on S or C: it needs separate benchmark-scope dumps, and it is a baseline.

**Statistics.** As EX01: review-weighted Δ% over the cohort's benchmark reviews (first blocks included, uncorrected in both arms), paired user bootstrap with 2,000 resamples, seed 0, 95% percentile interval.

## 8. Cohorts: audit and availability

**There is no cohort registry.** The audit (`ex05_cohort_audit.py`, `checks/cohort-audit.json`) covers:
- the split `run-8k-20261013/run.json`: 8,000 train, 1,500 validation, 500 sealed final-test users, with no overlap;
- the pool rules in `scripts/eval_pools.py`;
- every user list used by EX01-EX04;
- the recorded upstream decision sets in `docs/decisions/DECISIONS-full.md`.

Upstream experiments that used undocumented subsets cannot be excluded. That is a stated limitation.

**Small and Tiny: no eligible untouched cohort.**
- Both release models are trained on the split's 8,000 train users (final tier). Only validation users are held out from them.
- The validation users are:
  - the 732 pool (id < 5000): EX01's screen (723 users) and, upstream, every 732-pool decision;
  - the 768 users with id ≥ 5000: EX01's held-out 765 and upstream SM181/SM183/SM185.
- 12 validation users are in no EX list: the 9 users of the 732 pool that EX01 never fit, and 3 users above the 650,000-review cap. All have 0.57M-1.15M reviews. The 9 were part of upstream 732-pool decisions, and 12 very long histories are not a representative cohort.
- The 500 final-test users stay **sealed**.
- **Consequence:** Small and Tiny analysis in EX05 is developmental only. Previously examined users are not relabelled as fresh.

**Big: an eligible untouched cohort exists.**
- Big was trained on dataset users 5000-9999 (manifest: `train_users_from: 5000-10000`; EX01 design; D-SM187).
- Split users with id < 5000 that are not validation users, not sealed, and in no EX01-EX04 list: 3,151, of which 3,128 are at or under 650,000 reviews.
- They are training users of the Small and Tiny models (gate tier 2,434; `rest` 717 before the cap).
- No recorded Big decision used them: SM187 and EX01 used a disjoint 765 from the 2,225 pool.
- **Caveat:** Big's predictions on train-split users were computed as KD targets for Small training. That is not a decision use, but it means Big has been run on them.

**Independent confirmation route for Small/Tiny** (proposed; not part of EX05):
1. **Data from outside the 10k dataset.** The fork's donation campaign (`donation-worker`) collects collection snapshots that are not in `anki-revlogs-10k`. Using them needs the owner's decision on access and consent terms, a conversion to the benchmark format, and a registered draw.
2. **The method on Big.** A Big confirmation would support the *method* (assignment-time λ selection under I-T), not Small's or Tiny's magnitudes. It is not a substitute for (1).
3. **The sealed final test.** That stays a project-level final-tier decision (`docs/ACCURACY_LOOP.md`) and is not proposed here.

## 9. Claims

**If the C go passes,** EX05 supports this: on unseen users, the calibrated Big curve with θ as available at assignment time predicts outcomes at the users' historical review times better than the uncorrected curve, by at least 0.05%.

**It would not show:**
- better retention or lower workload. Changing intervals changes which reviews happen, which needs a simulation or a live study;
- anything about the show-time curve gap (EX01 D5);
- anything for Small or Tiny beyond developmental evidence.

**If EX05 stops in D or S,** the conclusion is limited to the candidate tested: λ reselection on I-T. It is not a verdict on every assignment-time calibration.

## 10. Stop / continue summary

| Point | Continue if | Otherwise |
|---|---|---|
| Integrity checks 1-4 | all pass | repair, re-run the checks; no result read until they pass |
| End of D | Big (fork curve): some λ gives IT_assign Δ ≤ −0.05%, CI upper < 0 | stop; report D as developmental; Big S/C stay untouched |
| End of S | chosen λ: Δ ≤ −0.05%, CI upper < 0 on S | stop; report S; C stays untouched |
| End of C | go: CI upper < 0 and Δ ≤ −0.05% | no go; report |
| After a C go | write up; any integration is a separate owner decision with its own design | — |

## 11. Compute (estimates, not caps)

| Step | Resource |
|---|---|
| Integrity checks, phase D | CPU only, from existing EX01 dumps (Small 4.1 GB, Tiny 4.1 GB, Big 65 GB all-scope; benchmark dumps 2.2-30 GB) |
| Phase S: Big scoring with the all-scope dump, 500 users | about 2 GPU-hours, about 45 GB dump |
| Phase C: the same, 765 users | about 3 GPU-hours, about 65 GB dump |

- GPUs 0 and 1 only, through `r01_queue.py`, with the usual check that the GPU is free.
- Dumps are server-only and never committed.

## 12. Separate model-improvement candidate (not part of EX05): Big's residual under monotonicity

- The release fork's Big curve **deliberately** omits the 128-point interpolated residual, to keep curves monotone in time (fork `docs/rwkv-sm40-2026-10-20.MD`; test `predict_curve_ignores_ahead_logits_and_is_monotonic`).
- Sampled residual-inclusive curves rise somewhere in 61% of cases (`artifacts/reports/big-curve-residual/`).
- Restoring the residual is therefore not a correctness fix.
- **Candidate:** recover the residual's predictive benefit with a monotone construction, for example:
  - a running minimum over time;
  - isotonic (PAVA) projection on the search grid;
  - a residual parameterised to be non-increasing.
- Each would be evaluated against the residual-free curve, with parity vectors for the fork, in its own pre-registered experiment. It is listed so it is not lost, not scheduled.

## 13. Outputs

- `artifacts/ex/ex05/`:
  - this design;
  - `ex05_cohort_audit.py` and `ex05_draw_cohorts.py`;
  - `checks/cohort-audit.json`;
  - the two cohort files;
  - later: scripts, checks, per-user rows (losses and counts only), `RESULT.md`.
- Per-review dumps stay on the server.
- Infrastructure lessons go to `artifacts/ex/INFRA-REQUIREMENTS.md` (branch `infra-notes`), outside this experiment's critical path.

## Amendment A1 (2026-12-02, after owner review; before any EX05 code beyond the cohort audit/draw, and before any result is read)

This amendment supersedes the text it names. Where they conflict, A1 governs.

**A1.1 Mechanism claims qualified** (replaces the claims in §3 "What reselection cannot do" and the reading of §6 D2).
- Stronger identity-centred regularisation could help with early estimation noise (H-I), with transient variation around a persistent trait, or with both.
- It is **not** established that λ reselection can address only H-I. Nor is it established that under H-T it can do no better than no correction: if θ varies around a persistent trait, shrinking a noisy, partly stale estimate toward 1 can beat both the unshrunk estimate and θ = 1.
- EX05 tests λ reselection empirically and makes no mechanism claim from its result.
- The maturity × interval tables (D2.1) are **descriptive evidence consistent with several explanations**: fit maturity, interval length, card maturity, history length and user selection are entangled. They do not identify causes.
- The "H-I dominant" and "H-T dominant" readings of §6 are renamed "pattern A" and "pattern B". They are reported as patterns, not as identifications.

**A1.2 Selection, precisely.**
- **Phase D determines eligibility only.**
  - The continue rule is unchanged: some λ in the grid gives Big IT_assign Δ ≤ −0.05% with CI upper < 0 on the development set (fork curve).
  - Phase D does not choose λ. A λ that is best in D carries no weight in S.
- **Phase S chooses λ** from the full grid {30, 300, 3,000, 30,000, 300,000}, by §7's rule:
  - minimise S's review-weighted IT_assign curve LogLoss (fork curve);
  - **tie tolerance:** every λ whose LogLoss is within **1e-4 relative** of the minimum, i.e. ≤ min × (1 + 1e-4), is tied; choose the largest tied λ;
  - proceed to C only if the chosen λ has Δ ≤ −0.05% with CI upper < 0 on S.
- **Freeze before C.** Before any C scoring, the chosen λ*, the grid, the fit rules (I-T population, 500-review refits, 97-value grid, A5 timing, first-minimum argmin) and the code commit are recorded in `selection.json` and committed. Nothing is refitted or re-chosen on C.

**A1.3 θ-variation analysis (D2.2) is exploratory.**
- §6 defined it over disjoint, block-only fits, not successive cumulative fits, so the blocks share no reviews. That does not make the comparison valid:
  - a card's reviews recur across blocks, and its stored curves share the card's state, so block estimates are dependent;
  - within a block, reviews of the same card are not independent, so a curvature-based (independent-review) sampling variance understates the true one.
- The calculation uses a card-clustered (sandwich) within-block variance: per-card score sums at the block's minimum, over the curvature. Even so, it does not account for between-block dependence through shared cards.
- It is therefore **exploratory**. It is reported with this caveat, its ratio is not interpreted as a test of drift, and it is **not** a prerequisite for, or an input to, any stop/continue decision. (It was never a gate; this makes that explicit.)
- Pattern A and pattern B (A1.1) no longer use R.

**A1.4 Unchanged.**
- Small and Tiny results stay developmental.
- The 500 final-test users stay sealed.
- The cohort caveats in §8 stand.
- T+BT_assign is a baseline. If it is promising while the T candidate fails, that is reported as a separate follow-up opportunity; EX05 does not switch candidates.
- No product integration is authorised. A pass establishes improved assignment-time prediction at historical review times, not retention or workload gains.
