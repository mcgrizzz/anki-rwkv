# EX01: per-user online calibration of the curve head, on the release two-head models

Pre-registered design, committed and pushed before any EX01 result exists. Author: mcgrizzz (fork of JSchoreels/anki-rwkv), with an AI agent (Claude). Designed 2026-12-01.

## Question

Does a tiny per-user correction of the curve head, fitted online from the user's own earlier reviews, lower held-out LogLoss of the current release two-head models (show-time inputs)? Two correction families: (1) bias + temperature on the curve logit, rerunning SM66 on today's models; (2) a per-user time-axis scale θ_u.

## Why it is still open

- SM66 (branch `sm66`, `scripts/sm66_per_user_calibration.py`) found that the curve head of the older Small model SM56 gains about 0.3% (0.00101 LogLoss) with an online bias + temperature refitted every 500 reviews, CI below 0. It was not adopted because the Big model gained almost as much (0.00071), so the Small-vs-Big gap did not close. The gain over the uncorrected model itself was never put to the go rule.
- SM143 adapted only the instant heads of the Instant-Only models (no go). SM12 fitted one global, not per-user, calibration (about 5e-5). SM175 recalibrates the timed answer-time predictions ("Good or Easy within S s"), not the recall curve. None of them covers the curve head of the show-time release models, which differ from SM56 (show-time inputs, leak-free, longer cool-downs, KD from SM91s2).

## Models (release `rwkv-family-2026-11-28`, `master.pth` from the release zips, checksums verified against the release `SHA256SUMS`)

| Slot | Experiment | Curve head | master.pth sha256 |
|---|---|---|---|
| Small two-head | SM118 | 3-term power-law mixture | b4fe1175d25a7e6abff70e87ac0af1f4d76db9622d54f7cb53196fbf35117eb6 |
| Big two-head | SM91s2 | 128 basis curves + 128-point interpolated residual | 67ee8e9b0d0169733242c40646e0d2e5637845a25775762002ffc4e6396f9590 |
| Tiny two-head (six-layer) | SM130 | 3-term power-law mixture | 48a5e724cf38b53a32d570d4d034791f1da2cfcbe878572ff03ad434d7fb75af |

Each model gets its own verdict. Order: Small, then Tiny, then Big. Each model's scoring starts only after checks 1-4 below pass for that model.

## User sets (pinned)

| Set | File (copied into `artifacts/ex/ex01/`) | Source | sha256 of the source file | Users |
|---|---|---|---|---|
| Screen, all models | `eval-users-732-fit.json` | branch `sm72s`, `artifacts/small-model/sm72s/eval-users-732-fit.json` | 17092f6fefe487ec89f41ed9586d8023416715b4fcffb201872a045ec598fd73 | 723 (the 732 pool minus 9 never-fit users) |
| Held-out confirmation, Small and Tiny | `users-heldout-small-tiny.json` | branch `sm181`, `artifacts/small-model/sm181/users-decisive.json` | acf38ccc5f9b24b5a21d0f52402313a171e9c8f8292e506c1d880e7dea93c175 | 765 listed (761 after the scoring rules in SM181/SM183/SM185); the 1,500 pool's users with id >= 5000 and at most 650,000 reviews; scored with `--pool 1500` |
| Held-out confirmation, Big | `users-heldout-big.json` | branch `sm187`, `artifacts/small-model/sm187/users-decisive-big.json` | 781fe911edf66d7be6b2ad092ac8250f7c65767df2133cc11ffea18f54c636b7 | 765, ids < 5000, never seen by Big (trained on 5000-10000), disjoint from the 732 set; scored with `--pool 2225` |

On the 732 set, no user has 500 or fewer benchmark reviews (0 users, 0% of reviews; the smallest has over 1,000; 3 users have 2,000 or fewer, 0.02% of reviews). Every user therefore gets corrected blocks; the first, uncorrected block is a minority of each user's reviews. The same counts are reported for the held-out sets.

## Data and predictions

- Scoring as in the factory: `scripts/small_model_heldout.py --users-file <set> --only <tag>/w8+s8 --inputs e2s-query --deleted-cards neighbour --split-existing` (show-time inputs, leak-free, int8 weights and state), original `anki-revlogs-10k` at revision 75299740cff05894ef42d7ad990666691efdd2da. Scorer tree: 05c20ad5 (the SM187/SM188 scorer) plus opt-in path overrides (`RWKV_MAIN_CHECKOUT`, `RWKV_SPLIT_JSON`) and one opt-in dump option (below). The label DB is rebuilt locally with the scorer tree's own builder (`local-setup`: `scripts/local_rebuild_eval.py`).
- Reviews: each user's benchmark test reviews (the label DB), in `review_th` order, as in SM66.
- Dump, local disk only, never committed: per benchmark review, `review_th`, `y`, `p_ahead`, `p_instant`, the label elapsed seconds, and the curve head's own parameters. Small and Tiny: the 3 mixture logits, 3 `s_raw`, 3 `d_raw` and the residual logit. Big: the 128 basis-curve weights and the 128 interpolation logits. All float32. Opt-in through a new scorer option (`EX01_DUMP_CURVE=1`); unset, the scorer is unchanged.
- Dump size, float32: Small or Tiny about 1.8 GB (732 set) and 2.4 GB (held-out); Big about 32 GB (732 set) and 33 GB (held-out); about 73 GB in all. Before each scoring pass a free-disk check requires at least twice that pass's estimate plus 100 GB free on the dump volume, and stops otherwise.

## Corrections (all fitted per user, online)

- Online protocol (SM66's): expanding window over the user's benchmark reviews in `review_th` order; refit after every 500 reviews on all reviews before the block; predict the next block. The first block is uncorrected.
- **Fit set: benchmark reviews only**, as in SM66. The fork could fit on every earlier review of the user, not only the benchmark subset; fitting on the full history is a follow-up, not part of EX01.
- **C0 control:** the same model's uncorrected predictions on the same reviews.
- **BT:** `logit' = a * logit(p_curve) + b`, L2 prior toward identity: `lam_b * b^2 / 2 + lam_a * (a - 1)^2 / 2`, Newton fit (SM66's `fit`).
- **T (time scale), whole-curve time scaling:** one scalar θ_u multiplies every time constant of the curve head. Big: both time grids of `rwkv/model/srs_model.py`, the basis time constants `s_space` in `forgetting_curve` and the residual's `point_space` in `interp`. Small and Tiny: the three per-review time constants `S_i` of `R(t) = Σ_i mix_w_i (1 + t/S_i)^(-d_i)`; their residual is a constant, so there is no second grid. The `t >= 1` clamps stay on the real elapsed time, as in the model. Whole-curve scaling is the same as evaluating the model's own curve at t/θ (apart from the clamp), so θ_u has one reading: this user forgets θ times slower (θ > 1) or faster. The alternative for Big, scaling only `s_space` and leaving the residual on its unscaled grid, would distort the learned residual and is not tested. Parameterized as `log θ`, prior `lam_t * (log θ)^2 / 2` toward θ = 1, bounded one-dimensional minimization on `log θ` in [log 1/16, log 16], recomputing p from the dumped parameters exactly as the model does.
- **T+BT:** θ_u, then bias + temperature on the resulting logit; fitted by alternating minimization (T step, BT step), 3 rounds.
- **Prior strengths** come from the grid {3, 30, 300, 3,000, 30,000} (pseudo-reviews), chosen per model and per variant by 5-fold cross-validation across users of the 732 set (folds by user, seed 0): each user's prior is chosen on the other four folds by their summed online LogLoss. Never per user.

## Checks before any result is read (per model)

1. Scorer tree 05c20ad5 + overrides reproduces that model's recorded rows on 8 users of the 732 set (one per history-length decile 1-8) within the AGENT.md tolerance, as already done for SM118 at b081a802 on `local-setup`.
2. Dump on vs off: rows identical (every field) on those users, so the dump option cannot change a score.
3. θ = 1 identity: p recomputed from the dumped curve parameters equals the dumped `p_ahead` within 1e-6 for every review.
4. Leak-freedom: `review_th` is increasing within each user; each block's fit uses only reviews with `review_th` below the block start; with every prior at +inf each variant reproduces C0 exactly (Δ = 0).

## Metrics and go rule

- Primary (per model, curve head): review-weighted benchmark LogLoss change in %, Δ% = 100 × (Σ_u L_u(variant) − Σ_u L_u(C0)) / Σ_u L_u(C0), on all benchmark reviews of the set's users (first blocks included, uncorrected in both arms). Paired user bootstrap, 2,000 resamples, seed 0, 95% percentile interval.
- **Screen (732 set):** a variant is a screen go on a model when the upper end of the CI is below 0 AND Δ% ≤ −0.05%.
- **Held-out confirmation:** for a model with at least one screen-go variant, the held-out set of that model is scored and every variant is applied with the prior strengths frozen from the 732 screen (no refit of the priors). **Go** for a variant on a model = screen go AND, on the held-out set, CI upper end below 0 AND Δ% ≤ −0.05%. A model with no screen-go variant is not scored on its held-out set; its verdict is no go.
- Three variants per model are tested on the screen; we state this rather than correct for it, and the held-out confirmation is the guard.
- Also reported, no go rule: the instant head with BT (θ does not apply: the instant head has no time axis); Δ% on all blocks after the first; user-averaged LogLoss; within-user AUC (mean over users, with CI); the fitted θ_u distribution; share of users improved. BT is monotone within a block, so its AUC change comes only from refits; θ can change ranking.
- Slices (Δ% with CI per slice, both heads, both sets): same-day re-reviews (the review's elapsed days = 0); the review right after a lapse (the card's previous answer was Again); a card's first 3 reviews (card answer number ≤ 3, so labels on answers 2 and 3); cards with 128+ earlier answers; light / mid / heavy users (terciles of the set's review counts).

## Compute

- GPU 0 only, one job at a time through `scripts/r01_queue.py` (the fork owner's single-GPU choice replaces the original split across four GPUs). Scoring with the dump, estimated: Small about 40 min (732) + about 50 min (held-out); Tiny about the same; Big about 2.5-3 h per set. RTX 5080 reference: 24 min for a Small model on the 732 set; this card measured 1.1-1.8× slower per user. Plus the 8-user checks (minutes). Approved by the fork owner 2026-12-01: Small, then Big and Tiny, each gated on checks 1-4.
- CPU: the online fits from the dumps, and the label DB for the held-out users.

## Outputs

`artifacts/ex/ex01/`: this design, `ex01-pins.json` (checksums), the three user files, per-user aggregates (`ex01-rows-<model>-<set>.jsonl`: one row per user and variant, losses and counts only), the check records, `RESULT.md` and `ex01-result.json`. Scripts: `scripts/ex01_*.py`. No review-level data is committed.

## Amendment A1 (2026-12-01, before any Big scoring pass): Big's cross-hardware check 1

Committed before Big is scored on any EX01 set; no Big result exists. Approved by the fork owner. Scope: check 1 for Big (SM91s2) only. Checks 2-4, the corrections, the metrics, the screen and held-out go rules, and Small's and Tiny's checks are unchanged.

- **What happened.** Big's check 1 failed narrowly on its 8 check users: user 3327 benchmark curve LogLoss −1.2e-5 and RMSE(bins) −1.9e-5, user 3926 instant rating cross-entropy +1.22e-5 vs the rows recorded on branch `sm91s2` (`sm91s2-inputs.jsonl`, provenance 11d6c1a4); the other six users within 3e-6. Checks 2-4 passed (`checks/big/`).
- **Diagnosis** (`checks/big-diag/`). (a) The scorer that recorded those rows (11d6c1a4 + the path overrides only, branch `local-scorer-11d6c1a4`) gives rows identical in every field (timing and provenance aside) to the current scorer tree on this machine (`same-machine-original-vs-current.json`): same deltas, same users. (b) Reruns are deterministic (check 2: two passes, identical rows). (c) The same user (3327) also differs at `w8+s8hx8` against SM187's release-Big rows (scorer 3709e917 lineage), by up to 1.6e-4. So the difference is not in our code: it is a deterministic float difference between the RTX 5080 that recorded the rows and this RTX PRO 6000 Blackwell Max-Q, amplified on near-tied values by the int8 state rounding of the 2.76M-parameter model.
- **Why it cannot drive an EX01 verdict.** Every EX01 delta compares a variant with C0 computed from the same dump on the same machine, so a machine offset in C0 cancels; the go threshold (0.05%) is about 1.5e-4 LogLoss on these sets.
- **Big's check 1 is replaced by** a cross-hardware check on the full screen set (`scripts/ex01_crosshw.py`), run on Big's C0 rows (the 732-set scoring pass; check 2 shows the dump leaves rows unchanged) against all recorded `sm91s2-big-showtime/w8+s8@e2s-query` rows of the screen users, before any correction gain is computed or read:
  - coverage preserved: every recorded user scored here, with identical labels, label counts, reviews, benchmark sizes and coverage, per head;
  - separately on both heads (curve = benchmark `ahead`, instant): every user |Δ benchmark LogLoss| ≤ 3e-4, and |review-weighted mean signed Δ| ≤ 1e-4 (the AGENT.md discrete-codec thresholds, here applied across hardware);
  - reported per head: maximum |Δ|, review-weighted signed Δ, review-weighted |Δ|, number of failures.
  - A failed comparison leaves Big blocked: no Big fits are run or read, and Big gets no EX01 verdict on this machine.
- Big's held-out set gets the same comparison only if recorded rows of the same label exist for it; otherwise Big's held-out result is reported with that caveat.

## Amendment A2 (2026-12-01, before any GPU-computed fit is used): phase 1 on the GPU

Implementation change only; the registered algorithm is unchanged (grids, priors, warm starts, iteration limits, clamps, stopping rule, alternating rounds, hill-climb, folds, selection rules), and fold selection, phase 2 and the report keep the CPU code (`scripts/ex01_fit.py`).

- **Why.** The CPU fits were running on an oversubscribed CPU (load about 39 on 32 threads); after about 2 hours none of the three had finished a user (they start with the heaviest users). They were stopped cleanly with no completed phase-1 rows (logs kept: `fit/cpu-fit-*-stopped.log`).
- **What.** `scripts/ex01_fit_gpu.py` computes phase 1 (each user's summed online loss for every variant and prior combination) in torch float64 on GPU 0 / GPU 1, batched over prior combinations with a per-combination active mask, so each combination follows its CPU iterations exactly; constants, grids and folds are imported from `ex01_fit.py`. The θ-grid curve logits are computed on the GPU one θ at a time; the θ = 1 column and the base logits are the CPU's own numpy values.
- **Fallback.** Any θ argmin or hill-climb decision closer than 1e-9 (relative), or any non-finite value, flags the user: the GPU row is kept only as a diagnostic (`*.gpu-flagged.jsonl`) and the accepted row is the CPU reference for that user (`impl: cpu-fallback`, GPU flags kept). A flag is expected behaviour, not an experiment failure. Every accepted row records `impl` (`gpu`, `cpu-fallback`; rows without it are CPU).
- **Validation before use** (`gpu-port/`): synthetic fixtures (convergence, step clamps at iterations 1/2/3/8, per-row stopping, exact ties: first-minimum and hill-climb rules); Small's 8 check users and Big's 8 check users (the 128-basis/interpolation path with T and T+BT) and long users (Small 99,655 and Big 80,835 benchmark reviews): every variant and every prior combination's phase-1 loss matches the CPU within relative 1e-9 (absolute 1e-9 near zero), observed at most 4.7e-15; θ choices and final (a, b) states equal (to about 1e-14); CV fold picks and the frozen choices equal for every variant. A scheduling smoke checked reuse of existing CPU rows, the deferred CPU fallback and the provenance fields.
- **Speed** (single users, phase 1): 53,860 reviews 1.8 s vs 92-218 s on the CPU; 99,655 reviews 5.8 s vs 1,021 s.

## Amendment A3 (2026-12-01, before any EX01 screen result is examined): near-tie flags are diagnostic

Approved by the fork owner. Replaces A2's fallback rule; everything else in A2 (algorithm, validation, provenance) stands.

- **Rule.** A GPU phase-1 row is accepted when its output is finite and the user passes the integrity checks (one accepted row per user with a dump; completeness checked before the folds). Near-tie flags (a θ argmin or hill-climb comparison closer than 1e-9 relative) are recorded in the row (`flags`, and `flag_policy` for rows promoted from the flag file) and no longer send the user to the CPU. Tie-breaking stays deterministic (np.argmin's first minimum; on equal neighbours k − 1).
- **CPU fallback is reserved for** non-finite or invalid output, a numerical discrepancy beyond the registered loss-table tolerance (relative 1e-9, absolute 1e-9 near zero) wherever a CPU comparison exists, or an implementation failure.
- **Why.** Among the heaviest users (processed first) about one in five raised a near-tie flag, each costing 0.3-2 hours of single-threaded CPU; in every user compared so far (the validation set, which included flagged users 3327 and 3416) the GPU and CPU tables agreed to at most 4.7e-15 relative with identical θ choices. The objective is reliable experiment conclusions, not CPU-identical internal choices; if a scientific verdict turns out to be numerically sensitive, that specific result is investigated then.
- **Applied.** The CPU rerun of Small's user 3735 (started under A2, triggered only by a near tie) was stopped with no row accepted (log `fit/early-fallback-small-stopped.log`); no CPU-fallback row was accepted under A2. Near-tie GPU rows already saved in `*.gpu-flagged.jsonl` are promoted by the lane's `fallback` step. The completed CPU comparisons stay as validation evidence (`gpu-port/`).

## Amendment A4 (2026-12-01, before any slice result is examined): the long-card slice

The slice "cards with 128+ answers" was implemented as reviews preceded by at least 128 earlier answers of the same card. The benchmark label set keeps a card's answers only up to its 128th (`features/base.py` drops `i > 2 * max_seq_len`), so that slice is empty by construction (0 reviews on Small's screen; no slice result was available to examine). It is redefined as the repository's long-card rule: the benchmark reviews of cards that have at least 128 answers in the user's history. Phase 2 is recomputed for Small with the corrected slice (the fold selection is deterministic and unchanged); Tiny and Big use it from the start.

## Amendment A5 (2026-12-01, after the held-out verdicts, before any integration result exists): opt-in integration of T

**Decision (fork owner).** T is the initial opt-in curve calibration on all three models, off by default. The confirmed T+BT and BT results stay as recorded. The choice: T favours simpler integration (one scalar per user) and smaller short-term slice regressions (same-day and post-lapse +0.03 to +0.09% vs C0 against +0.12 to +0.37% for T+BT, held-out); T+BT has reliably better overall LogLoss (T+BT vs T paired, held-out: Small -0.09% [-0.16, -0.04], Tiny -0.10% [-0.17, -0.06], Big -0.21% [-0.33, -0.12]). EX01 establishes predictive gains (LogLoss of the curve at the observed review times), not workload or retention gains: the users' review times came from their own schedulers, and changing intervals changes which reviews happen. The selective-BT follow-up is not started.

**Integration rule I-T (the fork).** Per collection (one user): an accumulator `C[k]` (f64) for the 97 grid values θ_k of EX01 (log2 θ in [-4, 4], steps of 1/12), a count `n` of fit reviews, and the current index `k*` (start: θ = 1).
- *Fit reviews.* Every answered review (rating 1-4) of a card that already has a curve from an earlier answer in the model's history, in the canonical history order. Its contribution to each `C[k]` is the log loss of "not Again" under the card's stored curve (made at its previous answer) evaluated at the review's actual elapsed seconds, the `t >= 1` clamp on the real time and the time constants scaled by θ_k (as in EX01). Only information available at that answer is used: the stored curve and the outcome.
- *Refit.* When `n` reaches a multiple of 500: `k* = argmin_k C[k] + 30 (ln θ_k)^2 / 2` (first minimum). The prior 30 is the T prior frozen from the screen (every fold of every model chose 30).
- *Order within one answer.* The answer's own contribution is added first, then the refit if it completes a block, then the card's new curve and interval are computed. So an interval assigned at an answer uses every outcome up to and including that answer. **Corrected in the A5 timing correction below.**
- *When θ takes effect.* For every curve evaluation after the refit: new intervals (the answered card's interval and the four answer-button previews) and the current retrievability of already scheduled cards (display, retrievability ordering, forecasts).
- *Existing due dates.* Unchanged. A due date is fixed when its interval is assigned, with the θ in force at that answer; a later θ never moves it. The new θ reaches a card at its next answer.

**Differences from EX01 (each one evaluated below, none assumed harmless).**
- D1 *Fit population.* EX01 fitted on benchmark reviews only: the srs-benchmark feature filter (whole-history outlier rules), its TimeSeriesSplit test part (the user's first sixth never enters), at most 127 earlier answers per card. These rules use whole-history statistics and cannot be computed at answer time. I-T uses every fit review from the start of the history, so blocks fall on different reviews and refits start earlier.
- D2 *Calibration timing.* EX01 scores each review with the latest θ (fitted on everything before the review's block). That is the calibration available when the outcome is predicted, which is what a retrievability display uses. A card's interval was set with the θ in force at its previous answer (assignment-time θ). EX01's numbers therefore describe current-retrievability prediction; the interval decision is evaluated with assignment-time θ in R3.
- D3 *Big's curve.* The release fork's `predict_curve` evaluates Big's 128-basis mixture without the interpolated residual that the scorer's `p_ahead` adds (release behaviour, not changed here). In the fork, I-T scales the basis time constants of that residual-free curve. Small and Tiny are unaffected (constant residual 1e-5, as in the fork).
- D4 *Precision.* The fork evaluates curves in f32; EX01 recomputed them in f64 from float32 inputs.

**Checks (defined here, before any of their results exist).**
- R1 *Option off = release.* With the option off (the default): the fork's existing RWKV tests pass unchanged; `predict_curve`, interval and retrievability outputs and the cached state bytes are bit-for-bit identical to the release commit `595ad7fb6` on the existing test vectors and on replayed histories; nothing new is written to the state cache. In this repository every new code path is opt-in, and with it unset the scorer's rows are byte-identical (sha256) on the 8 reproduction users.
- R2 *Experimental-fit parity.* The fork's T code, fed EX01's own inputs (the dumped benchmark reviews: elapsed seconds, curve parameters, outcome) for the EX01 check users and the three largest users of each model, reproduces EX01's T per-user curve LogLoss within the AGENT.md tolerance (1e-5 per user); θ choices are compared and every disagreement is reported with its margin. For Big the reference is the residual-free Python curve (D3).
- R3 *Integration-rule replay (regression check, held-out users of each model).* A Python reference of I-T runs over every review the scorer predicts with a curve label (new opt-in dump scope), from each user's first review. It is scored on the same benchmark reviews as EX01 against C0, with the same paired user bootstrap (2,000, seed 0), both heads where relevant, within-user AUC and the EX01 slices, with two timings: (i) latest θ, as in EX01; (ii) assignment-time θ (the θ in force right after the card's previous answer). Big is run on the fork's residual-free curve (C0 = that curve at θ = 1) and, for reference, on the scorer's curve. Paired comparisons against EX01's T are reported. **Regression rule:** the opt-in is kept for a model only if I-T with assignment-time θ keeps an improvement over C0 (95% CI upper bound below 0) on that model's curve LogLoss; slices are reported as detected regressions or "no detected regression". Nothing is tuned on these results.
- R4 *Costs.* Measured in the fork: added time per answer and for a full history replay (Small, Tiny, Big; largest available history), and added bytes per collection.

R3 is a predictive check under the users' historical review times; it does not measure workload or retention.

### A5 addendum (same day, from reading the release fork at `595ad7fb6`; still before any R3, R2 or R4 result exists)

- D5 *Show-time vs stored curve (release behaviour, affects C0 and T alike).* The fork assigns a new interval at show time from a simulated answer row (`answer_heads` / `simulated_answer_input`: no duration, the query's card type). The curve stored after the real answer, which I-T and EX01 score, comes from the real answer row. The two are close but not identical. I-T fits θ on the stored curves (as EX01 did) and applies θ to every curve evaluation, show-time curves included. R3 cannot measure this gap; it is listed, not evaluated.
- *Where I-T lives.* The accumulator (`C[97]` f64, fit-review count, θ index) is part of the engine's `FeatureState`, so it follows the cache blob, checkpoints, stash/restore, simulation workers and the undo snapshot (`FeatureStateForCard`, like `review_index`). It is accumulated in canonical row order (`revlog id, cid`), in f64. The production bulk warm-up builds curves only for each card's last row, so with the option on it also builds the per-row curves it needs. Chunk size and threading must not change the result; a bulk-vs-sequential parity test covers this.
- *Option off = nothing changes.* The accumulator exists only while the option is on. Off: no accumulation, no extra curve work, no new cache bytes, `predict_curve` untouched. Turning it on (or off) changes the replay semantics key, so the state is rebuilt once from the canonical history. That rebuild is how C is filled from the user's first review.
- *The option.* A collection config key (synced, one value per collection, as θ is per user), off by default.
- *Rows that do not count.* A card's learning start (`card_type == 0`, including a card reset) and rows with negative elapsed time are not fit reviews. After a reset the card has no earlier curve until its next answer. The benchmark data has no such rows, so R3 is unaffected.
- *Due dates.* Automatic paths never move an existing due date. The explicit, user-triggered "Reschedule with RWKV-Curve" action recomputes due dates from current curves, so with the option on it uses the latest θ, as it already uses the latest model state.
- *Other devices.* A device answers with its own resident θ. After a sync that brings reviews from elsewhere, the fork restores a checkpoint and replays the canonical suffix, and C, the count and θ are recomputed with it. Until then a device can briefly run on a θ that the canonical history would set differently.

### A5 timing correction (same day, before any R3 result exists)

The fork computes the four answer-button intervals when the card is shown, before the answer, because the interval depends on the grade. The answer's outcome therefore cannot enter the θ that sets that card's interval. Corrected rule:
- **Order.** At an answer, the interval comes from the θ in force when the card was shown: fitted on the fit reviews strictly before this answer. The answer's own contribution is added afterwards, then the refit if it completes a block. The refit applies from the next curve evaluation.
- **Assignment-time θ (R3 `IT_assign` and `T_assign`)** is the θ in force just before the card's previous answer: blocks completed by fit reviews strictly before it.

Only this definition changes. With the original wording, a review's assignment-time θ could differ only when the previous answer itself completed a block (about 1 in 500).
