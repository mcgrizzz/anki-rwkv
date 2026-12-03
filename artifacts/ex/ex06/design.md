# EX06: a monotone Big curve that keeps the residual: isotonic projection of the full predicted curve

Pre-registered design. It is committed before any EX06 code or result. Author: mcgrizzz (fork of JSchoreels/anki-rwkv), with an AI agent (Claude), 2026-12-02, following the owner's specification after EX05.

**Status of the candidate.** It is a new model/inference candidate, **not a correctness fix**.
- The release fork omits Big's residual **deliberately**, so that curves decrease in time (fork `docs/rwkv-sm40-2026-10-20.MD`; test `predict_curve_ignores_ahead_logits_and_is_monotonic`).
- EX06 asks whether a monotone curve built from the complete residual-inclusive prediction predicts outcomes better than the shipped curve.

**Fixed scope.**
- Model weights, recurrent state updates, the instant head, and Small/Tiny are unchanged.
- No product integration or PR.

## 1. Facts this design relies on (measured earlier; not EX06 results)

**Big's two curves.** Big (SM91s2, release `rwkv-family-2026-11-28`) produces, per answer, a curve made of:
- 128 basis weights w_i (softmax);
- 128 "ahead" residual logits a_k.

The benchmark/training curve and the fork's curve, at elapsed seconds t, with t_c = max(t, 1 s):
- mixture: m(t) = 1e-5 + (1 − 2e-5) Σ_i w_i 0.9^(t_c / s_i);
- residual: r(t) = 1e-5 + (1 − 2e-5) · ℓ(t), where ℓ is the linear interpolation in t of a_k on the knots τ_k (held at the last knot beyond it);
- **residual-inclusive (REF, benchmark):** p_full(t) = σ(logit m(t) + r(t)) (`rwkv/model/srs_model.py`; replicated by `scripts/ex01_curve.py`, which matches the scorer's `p_ahead` within 1e-6);
- **fork (C0, shipped):** p_fork(t) = m(t). It is monotone non-increasing.

**Grids.** s_i and τ_k are fixed exponential grids:
- τ_0 = 0.5 s, τ_1 = 2.41 s, …, τ_127 = 1.319e9 s (41.8 years);
- successive knots differ by a factor of at most 1.157 at long times;
- 127 knots lie above 1 s, 40 at or below 1 hour, 61 at or below 1 day.

**On EX01's Big held-out set (765 users; report `artifacts/reports/big-curve-residual/`):**
- C0's curve LogLoss is **+0.157% [+0.099, +0.217]** above REF's;
- 61% of sampled REF curves rise somewhere between 1 minute and 100 years (median largest rise 0.0023 in probability).

**Fork scheduling (release `595ad7fb6`, `rslib/src/rwkv/engine.rs`):**
- `crossings_on_grid` searches days 1-30, then 45 × 1.5^n up to `max_interval_days`, plus 15 sub-day points when the curve is already below target at 1 day. The crossing is refined by an Illinois regula falsi.
- `clamped_interval_days` = ceil, clamped to [1, max]. The deck setting `maximum_review_interval` defaults to 36,500 days.
- Answer-button intervals apply PAVA across the four grades' margins at each search time.

**Cache.** The cached `ReviewCurve` holds the 128 weights and the 128 ahead logits as f32 (1,033 bytes with the header).
- The weights are read only by `predict_curve` and the cache codec.
- The ahead logits are read by nothing but the codec.

## 2. Primary candidate P: fixed-grid isotonic projection of the complete curve (exact definition)

**Grid G (shared constant, 129 points):**
- g_0 = 1 s;
- g_1 … g_127 = the residual knots τ_1 … τ_127 (all knots above 1 s);
- g_128 = H = 36,500 days = 3.1536e9 s, the largest interval the fork can schedule.

**Why these knots.** At the knots the residual equals its own logit, so the grid needs no new parameter and introduces no residual interpolation.

**Construction** (once per curve, from that curve's own w and a only):
1. **Sample:** p_j = p_full(g_j) for j = 0…128. At g_0 the residual interpolates between τ_0 and τ_1; at H it is held at a_127; at the knots it equals a_k.
2. **Project:** q = the weighted-L2 isotonic (non-increasing) regression of (p_0 … p_128) with **unit weights**, by pool-adjacent-violators.
   - It projects the **complete probability curve**, not the residual.
   - Where p is already non-increasing on G, q = p exactly.

**Continuous curve** (what is predicted, displayed and inverted):
- for t ≤ g_0: P(t) = q_0;
- for t ≥ H: P(t) = q_128;
- otherwise, with g_j ≤ t < g_{j+1}: P(t) = q_j + (q_{j+1} − q_j) · (ln t − ln g_j) / (ln g_{j+1} − ln g_j), i.e. linear in ln t between grid points.

**Properties (verified in checks):**
- P is continuous and non-increasing everywhere, between grid points as well as at them, because q is non-increasing and each segment is linear between its ends;
- P lies in [min_j p_j, max_j p_j];
- the scheduling horizon [1 s, 36,500 d] is fully covered.

**Interval inversion** (target retention ρ, maximum interval D_max ≤ 36,500 days; first crossing):
- ρ outside [0, 1] → no interval (the fork's rule);
- q_0 ≤ ρ (already at or below target at 1 s) → crossing at 1 s → **1 day**, the fork's minimum after ceiling;
- P(D_max days) > ρ (never reaches target within the maximum) → **D_max**;
- otherwise t* = inf{t : P(t) ≤ ρ}:
  - in the first segment with q_j > ρ ≥ q_{j+1}: t* = exp(ln g_j + (q_j − ρ)/(q_j − q_{j+1}) · (ln g_{j+1} − ln g_j));
  - **plateaus:** pooled segments are flat. A plateau above ρ is passed, and one at or below ρ is entered at its start, because the crossing is the first time with P ≤ ρ;
  - interval = clamp(ceil(t* / 1 day), 1, D_max).
- **Short delays.**
  - Curve-based intervals stay at least 1 day, as today. Learning and relearning steps are Anki's own and do not use the curve.
  - Short-delay *predictions* (same-day reviews, current retrievability) use the dense early grid: 40 points at or below 1 hour.
- **Grade order.** The fork's per-time PAVA across the four answer-button curves is unchanged. With P in place of `predict_curve` the existing search returns the same first crossing to its tolerance, checked in E5.

**Assignment-time semantics.**
- P is a pure function of the curve generated when the card is answered (or shown, for the answer-button curves): no user-level state, no later outcome, no recalibration.
- It stays fixed until the card's next legitimate curve update.
- Evaluation uses each benchmark review's stored curve from the card's previous answer (EX01 dumps), at the review's real elapsed time.
- The fork's show-time curves come from simulated answer rows and differ slightly from the stored ones (EX01 D5). That gap is the same for every arm and is not measured.

**Precision.** The evaluation is in float64 from the dumped float32 curve parameters, as EX01. A float32 implementation is checked against it in E6.

## 3. Arms

| Arm | Role | Definition |
|---|---|---|
| C0 | control (shipped) | p_fork(t), the residual-free mixture (EX01's `fork_basis_logit`) |
| REF | reference, **not deployable** (non-monotone) | p_full(t): the scorer's `p_ahead` |
| **P** | **candidate** | §2 |
| RM | diagnostic baseline, never a candidate | running minimum on the same grid, q_j = min_{i ≤ j} p_i, same interpolation and endpoints |
| INT | diagnostic, never a candidate | p_full sampled on G and interpolated as §2 *without* projection (not monotone); separates interpolation error from projection |

No other projection methods or grids are tried.

## 4. Developmental screen (phase D; previously examined data; CPU only)

**Data.**
- Users: EX01's Big held-out set (`users-heldout-big.json`, 765 users).
- Dump: the benchmark-scope dump `dumps/ex01/big-heldout` (stored curve per benchmark review).
- **Previously examined:** EX01 held-out confirmation and R3, EX05 phase D, and the residual report. The report measured REF vs C0 on exactly these users, so **phase D is developmental and the REF − C0 headroom is already known**.

**Metric.**
- Review-weighted curve LogLoss Δ% of each arm vs C0.
- Paired user bootstrap, 2,000 resamples, seed 0, 95% percentile interval.
- Also: within-user AUC change and share of users improved.

**Slices (registered; Δ% with CI per slice):**
- **short interval:** same-day reviews (elapsed days 0), and elapsed < 1 hour;
- **post-lapse:** the review right after an Again;
- a card's first 3 answers;
- cards that eventually accumulate 128+ answers;
- **history length:** light, mid and heavy users (terciles of the set's review counts).

**Curve and interval diagnostics** (descriptive):
- share of curves that P changes;
- distribution of max_t |P − p_full| and of max_t |P − p_fork|;
- intervals at ρ ∈ {0.80, 0.90, 0.95} with D_max = 36,500: P vs C0 and P vs REF.
  - Ratio distribution, and the share changed by more than 10%.
  - REF's interval is the fork search applied to p_full: the first crossing on its grid.

**Safeguard** (registered; applies at every stage). A stage fails its safeguard if any registered slice has a P-vs-C0 Δ point above +0.05% **and** a CI lower bound above 0, i.e. a detected regression of practical size.

**Continue rule (D → S).** P vs C0 on the development set must have:
- Δ ≤ −0.05%;
- CI upper < 0;
- the safeguard passed;
- integrity checks E1-E6 passed.

Otherwise EX06 stops after D, and S and C stay untouched.

## 5. Fresh-cohort stages (Big; the audited EX05 allocations reused without redrawing)

**Cohorts.** `artifacts/ex/ex05/users-select-big.json` (S, 500 users, sha256 7d598ffe…) and `users-confirm-big.json` (C, 765 users, sha256 387b13bc…).
- They were drawn in EX05 from ids and counts only, and have never been scored.
- The other 1,863 eligible users stay reserved.

**Return before consuming them.** Per the owner, phase D's design and findings are returned **before** S or C is scored. Scoring S needs the owner's go-ahead after D.

**Selection procedure.**
- There is nothing to select: P has no free parameter, and the grid, weights, interpolation, endpoints and inversion are fixed by this design. The candidate is therefore **frozen at this commit**.
- S is a fresh screen with the continue rule's criteria (Δ ≤ −0.05%, CI upper < 0, safeguard passed). If S fails, stop; C stays untouched.
- No method, grid or weight is changed after any result.

**Confirmation C (only after an S pass).**
- **Go:** P vs C0 on C has Δ ≤ −0.05% **and** CI upper < 0 **and** the safeguard passes.
- Everything in §4 is reported.

**Scoring S/C.** Big two-head release, `w8+s8`, show-time inputs, deleted cards `neighbour`, EX01's scorer tree with the benchmark-scope curve dump (`EX01_DUMP_CURVE=1`) and a label DB for the cohort's users. EX01's scorer reproduction and dump-neutrality checks run first. GPUs 0/1 only.

**Sealed.** The 500 final-test users are not used.

## 6. Integrity checks (before any phase D result is read; failures stop the dependent steps)

| Check | Requirement |
|---|---|
| E1 | C0 and REF per-user curve LogLoss reproduce EX01's recorded R3 C0 rows (`ex01-r3-rows-big-fork.jsonl`, `ex01-r3-rows-big-scorer.jsonl`) within 1e-9 relative |
| E2 | At every grid point, the sampled p_j equal p_full computed by `ex01_curve.curve_logit` at that time, within 1e-12. For every evaluated curve: q non-increasing, q within [min p, max p], and q = p wherever p is already non-increasing on G. PAVA agrees with an independent O(n²) isotonic solver on 10,000 sampled curves within 1e-12 |
| E3 | P(t) non-increasing on a dense check grid (16 points per segment plus both endpoints) for 10,000 sampled curves |
| E4 | Inversion: the exact segment inverse equals bisection on P (to 1e-6 days) for those curves at ρ ∈ {0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.97, 0.99}, including the endpoint cases (ρ ≥ q_0, ρ < P(D_max)) |
| E5 | A Python port of the fork's `crossings_on_grid` + `clamped_interval_days`, applied to P, returns the same integer interval as the exact inverse for ≥ 99.9% of (curve, ρ) pairs. Every difference must be explained by the fork's search tolerance (1 s or 1e-6 relative) at a day boundary |
| E6 | A float32 implementation of P (construction and evaluation) differs from float64 by at most 1e-5 in probability on those curves |

## 7. Deployment feasibility (measured in phase D; no fork change)

**Proposed cache representation.**
- Replace the basis curve's cached `weights` (128 f32) and `ahead_logits` (128 f32) with the projected table q (129 f32): 516 bytes plus the header, instead of 1,033 bytes.
- Both current fields are read only by `predict_curve` (weights) or by nothing (ahead logits), so nothing else needs them.
- The grid G and ln G are shared constants. The 129 × 128 basis table B[j, i] = 0.9^(g_j / s_i) is computed once per process.
- f16 storage of q would halve the size again. It is noted, not tested.

**Construction per curve:**
- p = (1e-5 + (1 − 2e-5) · B w), in logit, plus the residual at the knots (no interpolation except at g_0), then σ;
- then PAVA over 129 values;
- this happens in `curve_head`: once per answer for the stored curve, and four times at show time for the answer buttons.

**Measurements** (standalone Rust micro-benchmark, toolchain 1.99.0 already installed, no dependencies, built offline; **not** a fork change). Each with the fork's current release functions, copied verbatim, as the comparison:
- curve construction;
- one prediction (table lookup + interpolation vs 128 `powf`);
- one interval inversion (exact segment inverse, and the fork's search on P, vs the fork's search on `predict_curve`);
- the four-button show-time path (4 constructions + 4 inversions);
- per-card cache bytes.

Single thread, release build, median of repeated runs on the server CPU (stated). These are cost estimates for a later integration decision, not product measurements.

## 8. Claims

**If S and C pass,** EX06 supports this: the projected curve predicts outcomes at historical review delays better than the shipped residual-free curve, by at least 0.05% curve LogLoss, without a detected slice regression of practical size, while being monotone.

**It would not show:**
- retention or workload gains (changed intervals change which reviews happen);
- the show-time curve gap (EX01 D5);
- anything about Small or Tiny.

**Separation of evidence.** Explanations (why the residual helps, why projection keeps or loses it) are kept separate from measured findings throughout.

## 9. Compute

| Step | Resource |
|---|---|
| Phase D | CPU only, from existing dumps (Big benchmark dump about 30 GB) |
| Feasibility benchmark | seconds of CPU |
| S and C (later, after the owner's go-ahead) | about 2 + 3 GPU-hours for scoring with the benchmark-scope dump (about 20 + 30 GB) |

## 10. Outputs

- `artifacts/ex/ex06/`: this design, scripts, checks, phase D report (aggregates only), the benchmark crate and its output, later `RESULT.md`.
- Per-user rows are server-only if above the commit size guard (sha256 recorded).
- Per-review data stay on the server.
