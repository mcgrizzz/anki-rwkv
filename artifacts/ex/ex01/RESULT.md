# EX01 result: per-user online calibration of the curve head

**In one paragraph.**
- **The review-time gains are confirmed.** All three corrections (BT, T, T+BT) passed the pre-registered go rule on all three release models, on the 732 screen and on held-out users. These gains are measured with the **latest θ**: the calibration fitted on everything before the review being predicted.
- **The scheduling-time check failed.** An interval is set earlier, at the card's previous showing, with the calibration in force then. Evaluated that way, T is **worse than no correction** on Small and Tiny, with point estimates above zero on Big too (amendment A5, check R3).
- **BT and T+BT have not had the equivalent check**, so their gains are also established only at review time.
- **Nothing here measures retention or workload.** These are predictive replays under the users' historical review times.
- **Decision (fork owner, 2026-12-01):** T is not integrated into scheduling. The tested fork patches and checks are kept as a reference (`integration/`).

Design: `design.md` (pre-registered), amendments A1-A5. Models: release `rwkv-family-2026-11-28` two-head Small (SM118), Tiny (SM130) and Big (SM91s2), w8+s8, show-time inputs. Go rule: review-weighted curve LogLoss vs C0, paired user bootstrap (2,000 resamples, seed 0, 95% CI); go if the CI upper bound is below 0 and the gain is at least 0.05%.

## 1. Confirmed gains at review time (latest θ, EX01's protocol)

Curve LogLoss Δ vs C0 [95% CI]. "Latest θ": each benchmark review is predicted with the calibration fitted on all of the user's benchmark reviews before its 500-review block.

| Model | Set | BT | T | T+BT |
|---|---|---|---|---|
| Small | screen (732) | −0.298 [−0.486, −0.157] | −0.278 [−0.464, −0.141] | −0.394 [−0.641, −0.212] |
| Small | held-out (765) | −0.168 [−0.223, −0.121] | −0.144 [−0.186, −0.108] | −0.236 [−0.329, −0.163] |
| Tiny | screen | −0.327 [−0.558, −0.170] | −0.277 [−0.458, −0.152] | −0.378 [−0.612, −0.217] |
| Tiny | held-out (765) | −0.186 [−0.244, −0.137] | −0.153 [−0.198, −0.114] | −0.257 [−0.338, −0.187] |
| Big | screen | −0.308 [−0.479, −0.186] | −0.214 [−0.305, −0.133] | −0.337 [−0.498, −0.212] |
| Big | held-out (765) | −0.429 [−0.645, −0.281] | −0.267 [−0.427, −0.162] | −0.477 [−0.702, −0.322] |

- **Every cell is a go.** Each cohort's results were examined: the 732 screen, and the 765-user held-out sets (Small and Tiny share one set; Big has its own).
- **Short-term slices, held-out, Δ vs C0** (same-day re-reviews / reviews right after a lapse):
  - BT: +0.26% to +0.40%.
  - T: +0.03% to +0.09%.
  - T+BT: +0.12% to +0.37%.
- **Within-user AUC, held-out:**
  - BT: about −0.0014; the CI excludes 0.
  - T: +0.0001 to +0.0003; the CI includes 0.
  - T+BT: −0.0006 to −0.0009.
- **Cards that eventually accumulate 128+ answers:** no detected regression for any variant. That is not proof of no harm.
- **T+BT is reliably better than T overall** (held-out, paired): Small −0.09% [−0.16, −0.04], Tiny −0.10% [−0.17, −0.06], Big −0.21% [−0.33, −0.12]. It is worse than T on same-day and post-lapse reviews.
- Per-model reports, slices and paired comparisons are in `result/`.

## 2. Scheduling time: the assignment-time check (A5, R3), negative

**Why it matters.**
- The fork computes a card's interval when the card is shown, before the answer, from the calibration in force then.
- That prediction is the one that decides the interval, and it is judged by the outcome at the card's next review.
- EX01's protocol instead used the latest calibration, which a retrievability display would use but an already-assigned interval cannot.

**What R3 did.**
- The integration rule I-T fits on every curve-labelled review from the user's first one, refits every 500, uses prior 30 and the same 97-value θ grid.
- It is scored on EX01's held-out benchmark reviews with two timings:
  - IT: latest θ.
  - IT_assign: the θ in force just before the card's previous answer.
- EX01's own fitting protocol (benchmark reviews only) was also scored with assignment-time θ (T_assign), so the timing effect is visible without the change of fit population.

| Model | IT (latest θ) | **IT_assign (assignment time)** | T (EX01 protocol) | **T_assign (EX01 protocol, assignment time)** |
|---|---|---|---|---|
| Small | −0.109% [−0.145, −0.076] | **+0.109% [+0.060, +0.160]** | −0.144% [−0.186, −0.108] | **+0.153% [+0.102, +0.204]** |
| Tiny | −0.114% [−0.157, −0.075] | **+0.111% [+0.059, +0.165]** | −0.153% [−0.198, −0.114] | **+0.149% [+0.096, +0.205]** |
| Big, fork curve (no residual) | −0.274% [−0.428, −0.166] | **+0.103% [−0.048, +0.243]** | −0.318% [−0.483, −0.204] | **+0.129% [−0.015, +0.269]** |
| Big, scorer curve | −0.238% [−0.387, −0.139] | **+0.124% [−0.023, +0.268]** | −0.267% [−0.427, −0.162] | **+0.166% [+0.026, +0.302]** |

- **Registered regression rule:** keep the opt-in only if IT_assign has a CI upper bound below 0. It **fails on all three models**.
- **AUC with assignment-time θ:** −0.0017 (Small, Tiny) and −0.0021 (Big); every CI excludes 0. With latest θ it is about 0.
- **Breadth:** 676 of 765 Big users do worse with assignment-time θ than with latest θ.
- **Where the loss is:**
  - It is concentrated in reviews whose interval was set several refits earlier. They carry an older θ, often from before θ settled, for the whole interval.
  - Same-day re-reviews are almost unaffected, because there the two timings nearly coincide.
- **The fit population is not the cause.** Fitting on every review instead of benchmark reviews only costs +0.03% to +0.04% (IT vs T), and EX01's own protocol fails the same way (T_assign). The timing is what decides the result.
- **Integrity:**
  - Recomputing EX01's C0 and T rows from the same inputs reproduces the recorded rows (max relative difference ≤ 1e-13).
  - The vectorized replay equals a one-answer-at-a-time walk.
  - The assignment-time definition was corrected before any R3 result existed (A5 timing correction).

**What this does and does not show.**
- R3 measures how accurate the calibrated curve is at the moment an interval was assigned, judged at the review that actually happened (the users' historical schedules).
- It does not measure retention or workload. An interval set from a different curve changes when the next review happens, and these replays cannot show the downstream effect. That needs a simulation or a live study.
- Likewise, the review-time gains in section 1 are predictive gains, not established retention or workload gains.

**BT and T+BT:** not run through the assignment-time check. Their section 1 gains hold at review time only. Before either is considered for scheduling, it needs the same check, judged at assignment time.

## 3. Integration (A5): built, tested, not integrated

- **Where it is:** `integration/` holds the fork patches (opt-in, off by default) and the README. Summary of the checks:
  - **R1, option off = release:** pass, byte-identical on 12 replays (Small, Tiny, Big; live and bulk paths).
  - **R2, Rust = EX01 T on EX01's inputs:** pass, ≤ 1e-8 per-user LogLoss, 0 θ disagreements.
  - **R4, costs:** +804 bytes per collection; no measurable live cost; bulk rebuild 8-23% slower.
  - **R3:** fails.
- **Decision (fork owner):** do not integrate T into scheduling. No Python settings glue, and the feature is not exposed.
- **Why not "display only":** the fork's explicit "Reschedule with RWKV-Curve" reads current retrievability, so a display-only θ would still feed corrected predictions into due dates.
- The patches and checks remain a tested reference for any later attempt.

## 4. Backlog: an assignment-time follow-up (not started)

- **Hypothesis first.** A follow-up must state a hypothesis that addresses θ's instability or staleness at assignment time, and be judged at assignment time from the start (IT_assign-style primary metric, same go rule).
- **Candidate directions** (none chosen):
  - Hold θ at 1 until the fit is stable (a minimum history or a stability criterion).
  - Shrink toward 1 by uncertainty.
  - A θ that depends on the interval length being assigned.
- **A recent-window fit is not automatically a remedy;** it could make θ less stable.
- **Fresh cohorts.** The 732 screen and both held-out sets have been examined for T (both timings), BT and T+BT, so a follow-up needs its own selection and confirmation cohorts or must state this reuse.
- **Selective BT is separate.** The selective-BT idea (leaving same-day and post-lapse reviews out of the BT fit) is a separate backlog item, to be revisited after EX02. Excluding those examples from fitting does not guarantee protection on those slices.

## 5. Other findings recorded along the way

- **Big's check 1 (A1):** a narrow failure (1.2e-5 / 1.9e-5 against 1e-5). It is hardware or runtime numerical drift, consistent with quantized recurrence, not proven exact cancellation. The cross-hardware rule passed on 723 users.
- **GPU fit port (A2) and near-tie flags (A3):** GPU fits matched the CPU reference to ≤ 4.7e-15 relative. Near-tie flags are diagnostic: Small screen 39; held-out 0 on all models.
- **Long-card slice (A4):** redefined as "cards that eventually accumulate 128+ answers". The original definition was empty by construction.
- **Big's residual:** the release fork's Big curve omits the interpolated residual that the scorer (and the training targets) include. This is reported to the owner separately; nothing in EX01 depends on correcting it.
