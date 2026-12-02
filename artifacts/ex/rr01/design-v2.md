# RR01 v2: randomized interval assignment, early insertion, and the research-metadata pipeline

Status: **design revision with analysis and opt-in dataset plumbing.** E2 implementation details are refined by `e2-implementation.md`, which wins where they differ. Production scheduling behaviour, the client's persistent schema and the donation protocol are unchanged.
- Production scheduling behaviour, the client's persistent schema and the donation protocol are still unchanged. This document is the proposal for them.
- It revises `design.md` (v1). Where the two disagree, this document wins. v1 sections not mentioned here still stand.

Authorship and conditions:
- Author: mcgrizzz, with an AI agent (Claude). Written 2026-12-01.
- It is independent of EX01–EX03 and used no GPU. The analysis ran at nice 19 on CPU, from existing EX01 dumps.
- Notation as in v1: **[V]** means verified in code or data, **[I]** means inference.

Source code:
- Client: `JSchoreels/anki` @ `2203e04bc`.
- Repo: `JSchoreels/anki-rwkv` @ `23d62644`.

---

## 0. Summary

1. **Implement randomized next-interval assignment (E2) first, with a symmetric log-uniform multiplier m ∈ [0.5, 2].** Apply it to FSRS and RWKV-Curve presets on desktop. Then add it to RWKV-Instant through an exploration due date (Phase 1b). Add early insertion (E1) second, at a lower rate. §2 has the reasons and the numbers. In short, compared per observation with E1 (723 users, **real scheduled intervals** from `anki-revlogs-10k-raw`, user-clustered 95% CIs, §1.5):
   - **Coverage:** 1.4× E1's share of observations in the thinnest cells of the existing data (3.7% [3.0, 4.4] vs 2.6% [2.2, 3.0]). In the late-mature cells where RWKV over-predicts, the gain is smaller and the CIs overlap (2.25% [1.9, 2.7] vs 1.9% [1.6, 2.3]). The wider [0.25, 4] variant is what reaches them: 3.6% [3.1, 4.2].
   - **Information:** 1.3× E1's Fisher information about FSRS log-stability (0.044 vs 0.033; ordinary 0.046). This is a proxy measure, not RWKV training value.
   - **Cost:** essentially no extra workload over a year: +0.015 reviews per assignment against +0.46 for an E1 insertion (FSRS-6 simulation). Both mechanisms add about 0.01 lapses per observation over the year, within about 2 Monte Carlo standard errors of each other.
   - **Simplicity:** the simplest client change for FSRS and Curve. It is one display-time edit of the answer states the client already computes. Button labels stay truthful, the queue is untouched, and the existing scheduler resumes control after the observation.
2. **E1 is still useful, for different reasons.**
   - Its observation is immediate.
   - It is the only mechanism that probes cards RWKV-Instant would not show.
   - It identifies the effect of an early review.
   
   However, it observes at R ≈ 0.94 (the v1 figure of 0.97 relied on future-dependent eligibility). That is where information per review is lowest and coverage is already good.
3. **Research metadata uses a per-device, single-writer store that is donated, not synced.** The config-sync options all fail: config syncs as a whole snapshot, the newer side overwrites the server with no merge, and the store would far exceed the "few kilobytes" budget. With the per-device store:
   - Undo needs no tombstone: the donation join against revlog drops the event with its row.
   - A stale snapshot cannot resurrect a retracted record.
   - Missing metadata is always "unknown", never "ordinary".
   - §6 lists every scenario.
4. **Dataset plumbing is implemented and opt-in.**
   - `scripts/donations_to_dataset.py --sidecars` writes `schedule/` (revlog `ivl`, `lastIvl`, `type`) and `research/` sidecars keyed by `review_th`.
   - Without the flag, every output file is byte-identical to the base converter (sha256, fixture check §8).
   - Training features are identical with and without sidecars.
5. **Real scheduled intervals replaced the proxy** (§1.5). `anki-revlogs-10k-raw` was obtained, and all 723 users align row for row with the 10k dataset.
   - The ranking of policies is unchanged. E2's late-mature advantage over E1 shrinks; its information and workload advantages remain.
   - The proxy's E1 pool was right (precision 0.93, recall 0.95 on one collection), but its interval lengths were noisy: proxy/real E2 base q10/50/90 = 0.38 / 1.25 / 4.56.
6. **Against the real schedule, the existing data has almost no early observations** (§1.6). Only 1.3% of 22.2M graduated reviews happen before their due date (user mean 1.7%), while 33% are at least a day late and 17% are at 2× the scheduled interval or later. Natural lateness is plentiful but not random (breaks, backlogs); natural earliness is nearly absent. Half of E2's draws (m < 1) and every E1 insertion add exactly the missing pre-due side.

---

## 1. E1 vs E2: analysis (`artifacts/ex/rr01/sim-report.md`, `sim-summary.json`)

### 1.1 Method (revised from v1 §1.6)

- **Users:** the 723 EX01 evaluation users with fitted FSRS-6 parameters. Each user's data is replayed with FSRS-6 (srs-benchmark rules).
- **Past-only eligibility:** v1 defined the pool from each card's *next* review, which is future information. v2 replaces that with a proxy available at decision time:
  - **Proxy interval:** Î = max(1, round(c_u(d) · S_after)).
  - S_after is the FSRS-6 stability after the card's last answer before day d.
  - c_u(d) is the user's median elapsed/S over graduated interday reviews *before* d. It is computed on a 60-point causal grid and needs at least 50 prior reviews.
  - No future row decides eligibility. The RWKV comparison needs the curve dumped at the card's next benchmark row, so it is reported only on that subset, next to FSRS metrics for the same subset (subset bias check).
- **E1 sample:** 24 random days per user. On each day the card must have been last answered with a pass while graduated, with last_day + Î > d. It is drawn uniformly at that day's time, weighted by min(10, 0.02 · reviews that day) / pool.
- **E2 sample:**
  - Opportunities: every passed graduated review. The applied interval is round(m · Î) with m drawn from the variant's distribution.
  - Weight: q = 2% of the user's graduated passes.
- **Ordinary:** observed graduated reviews, weighted per user by review count.
- **Coverage cells:** maturity (S) × t/S, 6 × 7 cells.
  - Thin = less than 0.5% of ordinary reviews.
  - Late-mature = S ≥ 30 d and t/S ≥ 2; v1 §1.3 found RWKV miscalibrated (over-predicting) there.
- **Cost:** Monte Carlo with FSRS-6 using each user's own parameters, 365-day horizon, 24 paths × 20k observations.
  - Desired retention 0.9 after the observation; Good on success; one relearning step per lapse.
  - Each policy is run against the same card without the perturbation.
- **Uncertainty:** user-clustered bootstrap, 400 resamples of users.

### 1.2 Results with the due proxy (per observation, policy-weighted; 95% CI from resampling users; absolute numbers superseded by §1.5)

| policy | FSRS R at obs | thin cells | late-mature | Fisher ln S | Fisher decay | Δlapse vs scheduled |
|---|---|---|---|---|---|---|
| ordinary | 0.877 [0.865, 0.887] | 1.8% [1.5, 2.2] | 1.5% [1.3, 1.9] | 0.046 [0.044, 0.049] | 0.65 [0.55, 0.77] | n/a |
| **E1** uniform early insertion | 0.941 [0.936, 0.946] | 3.1% [2.5, 3.7] | 2.1% [1.7, 2.7] | 0.033 [0.031, 0.034] | 0.15 [0.13, 0.18] | n/a (extra review) |
| **E2** m ~ logU[0.5, 2] | 0.906 [0.896, 0.913] | 4.3% [3.7, 5.0] | 2.9% [2.3, 3.6] | 0.046 [0.044, 0.050] | 0.23 [0.18, 0.28] | +0.25 pp |
| E2 m ~ logU[0.25, 4] | 0.899 [0.890, 0.907] | 6.2% [5.5, 7.0] | 4.4% [3.8, 5.1] | 0.046 [0.043, 0.049] | 0.30 [0.25, 0.37] | +0.91 pp |
| E2 late m ~ logU[1, 3] | 0.871 [0.859, 0.881] | 9.1% [7.8, 10.2] | 6.2% [5.1, 7.3] | 0.055 [0.051, 0.058] | 0.38 [0.30, 0.48] | +3.75 pp |
| E2 early m ~ logU[1/3, 1] | 0.934 [0.927, 0.940] | 1.7% [1.3, 2.1] | 1.0% [0.7, 1.4] | 0.038 [0.035, 0.040] | 0.15 [0.12, 0.18] | −2.57 pp |

| policy | outcome entropy (FSRS) | RWKV-subset share | FSRS R / RWKV R (subset) | mean \|Δlogit\| RWKV–FSRS | 365-day Δreviews | Δlapses | Δmean R |
|---|---|---|---|---|---|---|---|
| E1 | 0.27 | 50% | 0.947 / 0.935 | 0.78 | **+0.50** | +0.0006 | +0.0027 |
| E2 [0.5, 2] | 0.40 | 70% | 0.908 / 0.908 | 0.67 | +0.015 | +0.0010 | −0.0010 |
| E2 [0.25, 4] | 0.41 | 70% | 0.901 / 0.900 | 0.67 | −0.027 | +0.0070 | −0.0038 |
| E2 late [1, 3] | 0.50 | 70% | 0.873 / 0.877 | 0.66 | −0.28 | +0.0139 | −0.0070 |
| E2 early [1/3, 1] | 0.31 | 70% | 0.936 / 0.931 | 0.68 | +0.24 | +0.0003 | +0.0022 |

Other measurements:
- **E1 volume:** inserts per user-day q10/50/90 = 0.2 / 1.8 / 7.5 (mean 2.8). The cap binds on 5.6% of user-days. Pool per user-day q10/50/90 = 43 / 510 / 2,820 cards.
- **E2 observation latency** (days from assignment to observation, users weighted equally):

  | variant | median | observed within 30 d | within 60 d | within 90 d |
  |---|---|---|---|---|
  | [0.5, 2] | 18 d | 63% | 77% | 83% |
  | [0.25, 4] | 18 d | 62% | 75% | 81% |
  | late [1, 3] | 30 d | 50% | 66% | 75% |

  A pilot of 8–12 weeks observes about three quarters of its symmetric assignments.
- **FSRS R floor of 0.6 on the [0.25, 4] variant:** it binds on only 1.2% of draws and changes nothing measurable. Keep it as a safety bound, not as a design lever.

### 1.3 Reading the numbers

- **Fisher information is a proxy.** It measures how much one outcome tells *FSRS-6* about the card's log-stability (or decay) under the user's own curve. It is not RWKV training value. RWKV learns from the whole history, and its value comes from where the training distribution is thin and the model is wrong. The coverage columns speak more directly to that.
- **Ordinary reviews show the highest "Fisher decay" for a reason unrelated to exploration.** 9% of them are sub-day-stability cards reviewed at t/S > 4 (learning and relearning steps). Late observations of mature cards, the region the decay estimate matters for, are what is thin. E2 adds exactly those; E1 adds almost none.
- **E1's higher RWKV–FSRS disagreement (0.78 vs 0.67)** says the models disagree more at early elapsed times. Disagreement is not error, and only randomized outcomes can tell which model is right. E1 is the mechanism that would answer this for the early side.
- **Symmetric E2 is workload-neutral by construction.** Shortened intervals add reviews, lengthened ones remove them. The asymmetric variants trade forgetting for workload in opposite directions: late [1, 3] saves 0.28 reviews but costs +3.75 pp lapse risk at the observation. That one is not suitable as a default.

### 1.4 Validating the due proxy (`scripts/rr01_proxy_check.py`; one fork collection, analysed locally on a copy that was then deleted)

| | ratio Î / real ivl (q10 / q25 / q50 / q75 / q90) | within ×/÷1.5 | Spearman |
|---|---|---|---|
| proxy c_u · S (FSRS-6 *default* parameters) | 0.50 / 1.00 / 1.50 / 2.23 / 3.12 | 29% | 0.898 |

- Data: 221,360 passed graduated answers with a real `ivl`.
- **E1 pool membership on 24 days:** precision 0.93 (q10 0.85), recall 0.95 (q10 0.94); real pool median 2,516, proxy median 2,588.
- **What the proxy is good for:** deciding which cards are not yet due, which is what E1 needs. It is a noisy interval estimate: this collection's scheduler (FSRS with its own parameters, later RWKV-Curve) assigns shorter intervals than default-parameter FSRS-6 stability suggests.
- **Consequence for E2:** the absolute R values for E2 are approximate. The *differences between multiplier variants* rest on the same baseline and are robust to it.
- **What fixes it:**
  - With `--sidecars`, donated collections already carry the real `ivl`/`lastIvl` (§8).
  - `anki-revlogs-10k-raw` carries them for the 10k users. Access was granted, and the analysis was rerun with them (§1.5).

### 1.5 Rerun with real scheduled intervals (`sim-real-report.md`, `sim-real-summary.json`)

- **Alignment:** `scripts/rr01_raw_schedule.py` rebuilds each user's `.revlog` export with the converter's own `build_revlogs` (answer-time layout). It accepts the user only if all six dataset columns and the card grouping match the 10k parquet exactly. **723 / 723 users align.** It then writes `ivl`, `last_ivl`, type and rid per `review_th`; this is the `schedule/` sidecar, for the 10k users.
- **Simulation:** `rr01_sim.py --schedule`:
  - E1 eligibility is now the real due date, last answer day + `ivl` > d (the card's last answer must have assigned a day interval).
  - The E2 base interval is the real `ivl` of the answer.
  - Everything else is unchanged.

| policy | FSRS R at obs | thin cells | late-mature | Fisher ln S | Fisher decay | Δlapse at obs | 365-day Δreviews | Δlapses | Δmean R |
|---|---|---|---|---|---|---|---|---|---|
| ordinary | 0.877 [0.866, 0.887] | 1.8% [1.5, 2.2] | 1.5% [1.3, 1.9] | 0.046 | 0.65 | – | – | – | – |
| **E1** | 0.934 [0.929, 0.938] | 2.6% [2.2, 3.0] | 1.9% [1.6, 2.3] | 0.033 [0.031, 0.035] | 0.28 [0.23, 0.33] | – | +0.46 | +0.009 | +0.003 |
| **E2 [0.5, 2]** | 0.910 [0.902, 0.917] | 3.7% [3.0, 4.4] | 2.25% [1.9, 2.7] | 0.044 [0.041, 0.046] | 0.28 [0.23, 0.35] | +0.20 pp | +0.015 | +0.008 | −0.001 |
| E2 [0.25, 4] | 0.904 [0.896, 0.911] | 5.1% [4.3, 5.9] | 3.6% [3.1, 4.2] | 0.043 [0.041, 0.046] | 0.34 [0.29, 0.42] | +0.79 pp | −0.024 | +0.012 | −0.004 |
| E2 late [1, 3] | 0.877 [0.867, 0.885] | 7.4% [6.2, 8.7] | 5.2% [4.4, 6.0] | 0.052 | 0.44 | +3.5 pp | −0.28 | +0.009 | −0.007 |
| E2 early [1/3, 1] | 0.937 [0.931, 0.943] | 1.4% [1.1, 1.8] | 0.8% [0.6, 1.0] | 0.035 | 0.18 | −2.6 pp | +0.26 | +0.001 | +0.002 |

What changed relative to the proxy run (§1.2):
- **E1 coverage** is a little lower: thin cells 2.6% vs 3.1%, late-mature 1.9% vs 2.1%.
- **Symmetric E2** loses more of its late-mature share: 2.25% vs 2.9%. The proxy overstated many base intervals (median 1.25×) and so overstated how late a ×2 draw lands.
- **Unchanged:** the ordering, E2's information advantage (1.3× E1) and its workload advantage. The R floor of 0.6 binds on 1.8% of [0.25, 4] draws.
- **Monte Carlo noise:** the 365-day Δlapses use independent random streams for the baseline and perturbed paths, so their standard error is about 0.0015–0.003 per observation. Treat lapse differences below about 0.005 as noise.
- **E1 volume:** pool per user-day q10/50/90 = 24 / 474 / 3,082 cards; inserts per user-day are as in §1.2.

### 1.6 Scheduled vs actual intervals across 723 users (`sched-vs-actual.md`, `sched-vs-actual.json`; v1 §1.6b at scale)

The sample is graduated interday reviews whose previous answer assigned a day interval: 22.2M reviews. Recall CIs come from a user bootstrap.

| elapsed − scheduled | share (reviews) | share (user mean) | users with ≥ 50 | recall |
|---|---|---|---|---|
| early 8 d+ | 0.37% | 0.6% | 235 | 0.933 [0.920, 0.947] |
| early 2–7 d | 0.23% | 0.4% | 193 | 0.904 [0.872, 0.929] |
| early 1 d | 0.69% | 0.7% | 224 | 0.907 [0.888, 0.926] |
| on time | 61.6% | 47.8% | 710 | 0.900 [0.891, 0.910] |
| late 1 d | 10.7% | 11.8% | 697 | 0.887 [0.877, 0.899] |
| late 2–6 d | 12.8% | 17.0% | 700 | 0.865 [0.851, 0.878] |
| late 7–29 d | 7.9% | 11.9% | 655 | 0.816 [0.797, 0.836] |
| late 30 d+ | 5.7% | 9.8% | 581 | 0.724 [0.702, 0.751] |

By ratio, elapsed/scheduled < 0.95 is only 1.1% of reviews, while ≥ 2 is 16.9% and ≥ 4 is 8.3%.

- **The early side is almost unobserved relative to the schedule.** It is common relative to FSRS stability (v1: t/S < 0.25 holds 25% of reviews) because these users' schedulers assigned intervals shorter than FSRS-6 stability. A model therefore sees short elapsed times often, but almost never "reviewed before the scheduler asked". If a user stream learns the scheduler's habits, it has seen almost no counterexamples. Both E1 and the m < 1 half of E2 supply them.
- **The late side is common but confounded.** Late reviews come after breaks and backlogs, which also change the user's state. Their recall cannot be read as the effect of a longer interval. E2's m > 1 half supplies late observations whose timing is random.
- **Limitation:** the research export keeps manual rows only when they are resets (ease 0, factor 0). "Set due date" reschedules are invisible here, so a small part of "early" or "late" may be a rescheduled card that was on time.

---

## 2. Recommendation: what to implement first

| criterion | E1 early insertion | E2 symmetric [0.5, 2] |
|---|---|---|
| Expected coverage of thin / late-mature cells (real intervals) | 1.4× / 1.3× ordinary | **2.0× / 1.5× ordinary** ([0.25, 4]: 2.8× / 2.4×) |
| Information about ln S (proxy) | 0.7× ordinary | **0.95× ordinary** |
| Reaches mature cards reviewed late, at random times | no | **yes** |
| Pre-due observations (1.3% of existing data) | **all, immediate** | half of draws (m < 1), after the shortened interval |
| Workload (365 d) | +0.46 reviews per observation | **+0.015 per assignment** |
| Forgetting risk at observation | lower than ordinary | +0.20 pp |
| Latency to label | **0 d** | median 18 d |
| FSRS / RWKV-Curve | queue pin plus pool logging | **one display-time state edit** |
| RWKV-Instant | pool = cards blocked by score; pin precedent exists | exploration due plus a Rust eligibility override |
| SM-2 | excluded (early review credited fully) | excluded initially |
| Mobile / AnkiWeb | no randomization (desktop only) | observation honoured: the stored due carries the randomized interval |

**Plan:**

1. **Phase 1: E2 symmetric log-uniform [0.5, 2], q = 2% of passed Review answers, on FSRS and RWKV-Curve presets, desktop.**
   - It gains the most coverage per observation in the region where the existing data is weakest, at essentially zero workload.
   - It changes nothing in the queue.
   - The existing scheduler resumes control after the observation, as the brief requires.
2. **Phase 1b: E2 under RWKV-Instant** (§3.4). It needs one Rust change to candidate eligibility plus an R-floor escape. It ships when that change has its own tests.
3. **Phase 2: E1 at p = 1%, cap 5 per day,** on FSRS, Curve and Instant. Use it for the early-review question and for the Instant-blocked region. It also produces immediate labels for the randomized evaluation cohort.
4. **Early, after the pilot's first safety review (about 4 weeks): E2 [0.25, 4]** (Δlapse +0.8 pp at the observation, still workload-neutral). With real intervals, it is the variant that materially reaches the late-mature cells (2.4× ordinary against 1.5× for [0.5, 2]). The width is a policy parameter, so this is a policy version bump and a new sub-cohort, not new code.

---

## 3. E2: randomized next-interval assignment

### 3.1 Definition

- **Opportunity:** the display of the answer states for a card in the Review state, in an enrolled preset, on an enrolled desktop device. Learning and relearning cards, filtered decks and cramming are excluded.
- **Selection:** u = H(salt, cid, prev_rid) < q, with q = 0.02.
  - H is SHA-256, read as a uniform number in [0, 1).
  - prev_rid is the card's last revlog id. It is known at display time and appears in the dataset, so assignment *and its absence* can be recomputed offline for every row (shadow controls, §5).
  - The salt is a per-collection random value, stored in synced config (16 bytes) and exported in `rr01_meta`.
- **Multiplier:** m = exp(ln lo + v · (ln hi − ln lo)), with v = H(salt, cid, prev_rid, "m"). The draw is deterministic, so redrawing the screen is stable and labels match what is applied.
- **Applied to:** the passing grades (Hard, Good, Easy) of the displayed states, after the scheduler, fuzz and load balancer have produced them.
  - ivl' = clamp(round(m · ivl_grade), 1, maximum interval).
  - The Hard < Good < Easy order is restored by multiplying all three by the same m and then enforcing strict order. This is the same rule the client uses [V].
  - Again is untouched: a lapse is the scheduler's business.
- **Completion:** the card is answered with a passing grade, giving revlog row rid_a.
  - Its revlog `ivl` records the applied interval and the next row's `lastIvl` records it again [V]. The assignment is therefore auditable from the revlog alone, even without metadata.
  - An Again answer, an undo or a skipped card means the assignment is not completed. It is still logged with rid = 0 (ITT).
- **Observation:** the card's next answered row, on any device. The converter links it (`rr_role = 3`).
- **Interruption:** a manual row (Forget, Set due date, reschedule) between assignment and observation sets flag bit 0. Such an observation is excluded from "randomized interval" analyses but kept in ITT counts.

### 3.2 FSRS and RWKV-Curve [V]

- Where the change goes: `update_reviewer_scheduling_states` / `reviewer_will_update_scheduling_states`, after the fork's Curve step.
- It reuses `_set_review_interval_if_present`, which sets `scheduled_days` and zeroes `fuzz_delta_days`.
- The client applies `answer.new_state` verbatim (`answering/mod.rs:466-590`), so no re-fuzz or load-balancer pass moves the value. The hook therefore clamps to the maximum interval itself.
- FSRS memory state is unaffected. Curve stores S90 as before.
- Not covered: mobile, Grade Now and the browser bypass the hook. They simply do not randomize, and their answers are ordinary by construction.

### 3.3 Workload and forgetting bounds

- **Symmetric multipliers:** workload-neutral in expectation (§1.2).
- **R floor:** if the scheduler's own predicted R at the assigned time would fall below 0.6, the interval is shortened to the floor. FSRS gives the prediction directly; Curve evaluates its curve at the assigned time. Each truncation is logged in the payload. This binds on about 1% of draws at [0.25, 4] and essentially never at [0.5, 2].
- **One assignment per card at a time.** A card with an unobserved assignment is not eligible for another, and not eligible for E1 either.

### 3.4 RWKV-Instant (Phase 1b) [V/I]

Instant presentation depends only on the instant-head score against the target. Stored due is ignored for eligibility (`rwkv.rs:957-976`; future-due cards are queued, test `builder/mod.rs:3031-3076`), so changing `ivl` alone does nothing.

- **Base interval:** the due-date companion's interval for the chosen grade, which the labels already show. Instant has no observable "natural" next time: the head is non-monotone and other answers move it. So under Instant, m multiplies the companion interval, and the design document states this.
- **Hold:**
  - Write `{"xr": reps, "xd": unix_secs}` into `card.custom_data` in the answer transaction. It syncs, is at most 100 bytes, and is honoured only while `card.reps == xr`, so it expires after one answer by itself.
  - Also write the companion `due`/`ivl` so mobile clients agree.
- **Enforcement:** one Rust change in candidate eligibility: `metadata.review_step_due.or(exploration_due).unwrap_or(!score_above_target)`. The card is Blocked before T, including for the daily minimum, and Eligible from T on regardless of score.
  - That one function covers the main queue, configured order, the daily minimum, answered-card patches, deck counts and search.
  - The Instant workload forecast builds its own candidates and is updated separately. Otherwise the forecast misses held cards; that is a documented limitation.
- **Escape:** if the live score falls below an R floor (0.6) before T, the hold is released and logged as interrupted (bit 0). This bounds the forgetting the hold can cause.
- **Ranking at T:** held cards rank first among eligible cards, so a tight review limit does not push them back.

### 3.5 SM-2

SM-2 is excluded initially (accepted). Its early reviews are credited as on time (`answering/current.rs:25`) and its intervals depend on ease history, so randomized SM-2 data would need its own analysis.

---

## 4. E1 revisions

- **Pool for FSRS and Curve:** home-deck Review cards with due > today, not suspended or buried, not answered today, and no open E2 assignment. The proxy check above confirms that "not yet due" is well defined from stored due.
- **Pool for RWKV-Instant:** a snapshot of the score map at selection time. Cards qualify if they have a finite score above target (Blocked), are not queued, are not deferred, were not answered today, and are of Review type and queue. The pool changes after every answer because of the full re-score. Its size is logged at each draw, so the propensity p/pool is exact.
- **Insertion:** `rebuild_queued_cards_preserving_current_card(cid)` → `_get_next_v3_card()`. This is the existing undo-restore path; it pins any Review card first and reserves a limit slot [V].
  - Risk: an asynchronous re-score while the inserted card is on screen. Installing scores invalidates the queue, and a rebuild before the answer would drop the pin.
  - Guard: the same one used for the undo-restored card (`_rwkv_undo_restored_card_active`).
- **Limits:** research reviews are exempt from ordinary review limits (decision recorded). Implementation: the pin reserves a slot, then gives it back after the answer, so ordinary reviews are not displaced.
- **Logging:** under RWKV the answer keeps the RWKV review kind. Under plain FSRS it is logged as type 3 with factor ≠ 0, which is not cramming; FSRS trains on it [V]. Each case is recorded in the payload.

---

## 5. Selection, presentation and completion; propensities; intention to treat

| stage | E1 | E2 |
|---|---|---|
| opportunity | each answer in an enrolled session (after the answer) | each display of a Review card's states |
| selection probability | p · 1/pool for each pool card; Bernoulli(p) then uniform; pool size logged | q, recomputable offline from (salt, cid, prev_rid) |
| treatment | card inserted next | interval × m, with m's density 1 / (m · ln(hi/lo)) known |
| presentation | card shown (`presented_ms`) | card shown again at or after the assigned time (any device) |
| completion | answered → rid | assignment answered with a pass → rid_a; observation = next row |
| not completed | session ended, undo, card suspended: rid = 0 | Again, undo, skip: rid = 0; no next row yet: pending |

- **Every selection is logged, including incomplete ones,** so analyses can be intention-to-treat. Completion can depend on the card and the user's state; the effect of randomization is estimated over assignments, not over completions.
- **Shadow controls** come free with E2: every opportunity with u ≥ q is an untreated control with a known counterfactual m. The converter can recompute both arms from the exported salt and the revlog. That allows randomized comparisons, such as the next interval's outcome or stability growth, between treated and control opportunities.
- **E1 shadow controls:** log the unrealised draw (pool size and the drawn card) on a fixed 1-in-10 sample of opportunities that were not selected. That costs one record per ten opportunities.
- **No causal claims without the randomized contrast.** In particular, "longer randomized intervals increase stability gain" is reported only as a treated-vs-shadow-control contrast of assignments. It is never read off the observational relationship between elapsed time and gain.

---

## 6. Metadata storage, sync, undo and deletion

### 6.1 Why not synced config [V]

The options considered for keeping research metadata in synced config all fail on the client's sync behaviour:

- **Whole snapshot from the newer side.** Config syncs as a whole snapshot (`changes.rs:276-282`), sent only from the side whose `col.mod` is newer (`meta.rs:81`, `changes.rs:193`, `:405`). The receiver deletes its own config and inserts what it got (`config/mod.rs:79-94`).
- **No merge when the client is newer.** A client that is newer pushes over the server without any merge; the `rwkvHistoryReset_` merge runs only on receive (`changes.rs:308-311`). Events pushed by other devices are therefore dropped from the server until those devices next sync in receive mode.
- **Full syncs never merge.** One-way full upload and full download replace the whole file (`upload.rs`, `download.rs`).
- **Size.** The config table is sent on every sync, and the client asks for "no more than a few kilobytes" (`collection.py:1103`). At q = 2% plus E1, a heavy user produces about 2–3k records a year, which is well over 100 KB a year.
- **Stale snapshots.** No grave exists for config keys, so a stale snapshot resurrects removed keys.

The `rwkvHistoryReset_` mirror merges safely only because `card.data` carries a second copy. Research events would have no second carrier.

### 6.2 Recommended: per-device single-writer store, donated rather than synced

- **Store:** a fork-owned table in the device's collection, holding only this device's selections. Its columns are the package table's (§7). Another device never writes to it.
- **Device id:** a random UUID in the local profile (prefs, not synced).
- **Writes:** inside the Rust answer transaction, after `add_revlog_entry_undoable` returns the final rid, which can be uniquified (`answering/mod.rs:644`). E1 selection records are written when the card is pinned (presentation) and completed at the answer.
- **Undo:** the revlog row disappears (`revlog/undo.rs:16-19`) and the donation join drops the event (no row, no event). No tombstone and no undo plumbing are needed. An undo can never follow a sync, because sync clears the undo queue (`normal.rs:120`).
- **Retraction:** for example, the user withdraws one review's research use. It is a new version of the same record (`status = 1`, a later `updated_ms`), written by the same device. Single writer means no conflict resolution beyond "highest `updated_ms` wins". Retracted rows become unknown (0), never ordinary (fixture-tested).
- **Stale snapshot resurrection:** packages are full snapshots of the device's store. The converter keeps the highest `updated_ms` per (device, sel_id), so an older package cannot undo a newer retraction, whatever the file order. Fixture-tested: the stale snapshot holds the record active, the newer one retracted.
- **Full download:** the table is inside `collection.anki2`, so a one-way full download would delete it.
  - The client stashes the table before the download and re-inserts it afterwards; events whose rows no longer exist are inert because of the join.
  - Alternative: keep the store outside the collection file, in the profile folder. Decide during implementation; the package format does not change.
- **Card or note deletion:** revlog rows survive. The campaign export includes only selected existing cards, so the events of deleted cards drop with their rows. The converter also keeps donated rows of deleted cards, and their events still join, which is correct: the review happened.
- **Revlog row deleted by an add-on or raw SQL:** this does not sync, and each device's export joins against its own rows. Such deletion is inherent to Anki and is reported as `rr_not_in_rows`.
- **Rid collision across devices:** `INSERT OR IGNORE` keeps one row, and the (rid, cid) join stops metadata from attaching to another card (`rr_cid_mismatch`).
- **Cost of not syncing:** events of a device that never donates are lost. Those days have no coverage from that device, so the rows become **unknown, not ordinary** (§6.3). Research participation already requires donation consent, and only desktop research builds create events.

### 6.3 Confirmed-ordinary status across mixed clients (implemented in `rr01_sidecars.py`)

A row answered at time T gets one of three statuses:

- `rr_status = 2`: the row is a randomized observation (E1 answer or E2 observation).
- `rr_status = 1` (confirmed not randomized): the donor has research metadata, **and** every device whose enrollment window contains T reported *coverage* of T's study day, **and** no retracted selection points at the row.
- `rr_status = 0` (unknown): otherwise.

How the rules apply:

- **Coverage:** a device reports a day as covered when its store holds every selection it made that day. Coverage is per device and written by the device itself.
- **Rows outside every enrollment window** are 1: no research build was enrolled, so none could randomize.
- **Rows answered on mobile, AnkiWeb, an old fork build or upstream Anki** inside an enrolled window are 1 if the enrolled devices covered that day. Those clients cannot randomize, and an E2 observation answered on them is still linked through the card's next row.
- **A donor without research metadata:** every row is 0 (fixture-tested). The 10k dataset and today's donations are therefore "unknown", never "ordinary".
- **The E2 assignment answer itself** is status 1 (an ordinary observation whose *next* interval was randomized). It has role 2, so analyses can still pick it out.

---

## 7. Donation package, scope, trigger and consent

- **Package tables** (research schema v1, optional, added to the campaign `.colpkg` by the export):
  - `rr01_meta`: schema version, consent text version, client version, salt.
  - `rr01_devices`: enrollment windows with policy, version and parameters.
  - `rr01_coverage`: (device, day).
  - `rr01_selections`: (device, sel_id, cid, mech, policy, version, p_select, presented_ms, rid, status, updated_ms, payload).
  - Exact definitions are in `scripts/rr01_sidecars.py`. No new server endpoint is needed: the tables travel inside the existing package.
- **Scope:** the export writes only selections whose `(rid, cid)` matches an exported revlog row of an exported card. It uses the same `CAMPAIGN_CARDS` filter as the revlog, with the `search_cids` join [V].
  - Undonated decks and note types leak no metadata.
  - Coverage and windows carry no card or deck identifiers.
  - The payload is numeric only: m, base and applied interval, pool size, floor flag, score and target at selection under Instant. It holds no deck names or text.
- **Trigger:** today a scheduled upload is skipped when `max(revlog.id)` is unchanged (`donation_transfer.py:95-106`), even when the deck selection changes. Replace that check with a fingerprint: SHA-256 over:
  - the sorted selected deck and note-type ids;
  - the sharing choices;
  - the consent text version;
  - the exported revlog's row count and maximum id;
  - a digest of the exported research records (sel_id, updated_ms, status) and the coverage set.
  
  It is computed in the backend with the export filter, so a metadata-only change (a retraction, a new coverage day, an E2 observation that only updates status) triggers an upload.
- **Manifest:** add the selected deck ids, the device id and a "full snapshot" flag to the package. The server can then treat each (collection id, device) upload as a replacement and remove data of decks that were later deselected. That is server policy: upstream (§12).
- **Consent:**
  - Research participation is a separate explicit opt-in, and it requires donation consent (decision recorded).
  - The consent text gets its own version, `rr-consent-v1`. It is sent in the existing consent header, logged in D1 next to `dx-consent-v1`, and stored in `rr01_meta`.
  - Enrollment windows close when consent is withdrawn.
- **Public dataset:** the sidecars are additive tables, so existing consumers are unaffected. Publishing `schedule/` and `research/` requires two things:
  - `dx_export`'s allowlist (G2/G6) must include them;
  - the consent text in force for each donor must cover publication.
  
  Both are versioned. The public dataset version is bumped when sidecars first appear.

---

## 8. Dataset plumbing (implemented, opt-in)

- **`scripts/rr01_sidecars.py`:** reads the package tables and merges a donor's files. It builds per-user sidecars aligned with the written `revlogs` frame and checks alignment on read.
- **`scripts/donations_to_dataset.py --sidecars`:**
  - Pass 1 also saves each file's `ivl`/`lastIvl`/`type` (answered rows) and its research tables.
  - Pass 2 unions them per donor, using the same file priority as `merge_donor`. It writes `schedule/user_id=N/` and `research/user_id=N/` for each layout (show time and answer time), each in that layout's row order.
  - It adds `rr_*` record-accounting columns to `sources.parquet`: selections, retracted, unanswered, attached, not in rows, card mismatch, E2 observed, pending, interrupted, and status counts.
- **Proof that the default is unchanged** (`scripts/rr01_fixture.py`, all checks pass):

  ```
  [PASS] revlogs/cards/decks parquet: base == flag off (sha256): 6 files
  [PASS] revlogs/cards/decks parquet: flag off == flag on (sha256)
  [PASS] sources.parquet: base == flag off (sha256)
  [PASS] sources.parquet: flag on = flag off + rr_* columns
  [PASS] summary.json (minus timing): base == off == on
  [PASS] user 1000001: schedule ivl/last_ivl match the source rows
  [PASS] user 1000001: research status/role/flags as expected (20 rows)
  [PASS] user 1000001: record accounting (7 selections: 1 retracted, 1 unanswered, 1 not in rows, 1 card mismatch,
         3 attached, 1 E2 observed, 1 pending, 1 interrupted)
  [PASS] user 1000002: no research metadata -> all rows unknown (0), never confirmed ordinary
  [PASS] user 1000001/1000002: get_rwkv_data identical with and without sidecars
  ```

  - "base" is the converter at `HEAD` (`git show HEAD:scripts/...`), run on the same synthetic donations.
  - The fixture has two donors. The first has two overlapping snapshots, two devices, a stale snapshot, an undone answer, a retraction, a card mismatch, an unanswered and a pending selection, a manual reschedule between assignment and observation, and a day without coverage. The second has no research tables.
  - Only legacy, uncompressed `collection.anki21` packages are used, so the fixture runs on Linux.
- **Training is untouched.** Nothing reads the sidecars: `get_rwkv_data` frames are identical with and without them. Loss masking and evaluation sets join `research/` on `review_th` as label masks (v1 §5), never as model input.

---

## 9. Analysis rules (apply to any RR01 result)

1. **Intention to treat:** the primary contrasts are between assigned and shadow-control opportunities (§5). Completion-conditioned results are secondary and labelled as such.
2. **No causal identification without the randomized contrast.** Observational relationships, such as stability gain versus elapsed time in ordinary data, are described, not interpreted causally.
3. **Uncertainty is user-clustered:** the bootstrap resamples users (or donors), never reviews. When a contrast compares models on the same reviews, it uses paired user bootstrap as in EX01.
4. **Comparing ordinary and research metric gaps.** A metric gap between ordinary and research reviews mixes two things: scheduler dependence and a different distribution of (S, t/S, D, user). It is therefore never reported raw as evidence of scheduler dependence. It is reported:
   - within matched cells (S × t/S × D), or after reweighting the ordinary set to the research set's observation distribution, using the same users;
   - with the raw gap alongside, for reference.
5. **Propensities:**
   - E1-uniform and E2 select independently of the outcome given logged history, so conditional prediction metrics need no weights.
   - Population estimands, and any mixing of policies, use self-normalised IPS with the logged propensities.

---

## 10. Permanent randomized evaluation cohort

- **Membership:** research participants whose collection id hashes below 0.2 with a fixed public salt form `RR-EVAL`. Membership is permanent across policy versions.
- **Use:** every review of those users, research and ordinary, is excluded from training in every dataset version. A versioned holdout list is kept next to `cohorts-user-holdout-v1.json`.
- **Scoring:** their randomized observations are scored with full causal histories. Results are reported per policy version (a policy change starts a new sub-cohort, never a mixed one).
- **Why independent:** the users are held out *and* the observation times were randomized. Neither the training data nor the scheduler chose what is evaluated.
- **Card-level holdouts** inside training users are allowed for in-distribution checks. They are not `RR-EVAL`.

---

## 11. Decisions recorded (from the 2026-12-01 review)

- Research participation needs explicit opt-in and donation consent.
- Research reviews are interspersed and exempt from ordinary review limits.
- Experimental reviews are not prominently identified, and normal card-info functionality stays. The E2 interval is shown truthfully on the buttons, and card info shows the real revlog.
- Experimental status is review-level metadata, not a revlog type and not a model input.
- All completed reviews enter every applicable recurrent stream.
- A permanent independent randomized evaluation cohort is reserved (§10).
- Consent and public-dataset compatibility are explicit and versioned (§7).
- The additive `research/` and `schedule/` sidecars are approved and implemented as opt-in (§8).
- SM-2 is excluded initially.

---

## 12. Upstream coordination

**Needs upstream coordination (one-way or shared state):**

| item | owner | why |
|---|---|---|
| Client: E2 display-time hook, Instant eligibility override plus custom_data hold, E1 pin, per-device store, answer-transaction writes | client fork (JSchoreels/anki) | changes production scheduling and the collection schema |
| Campaign export writes the `rr01_*` tables; fingerprint trigger; manifest | client fork | donation protocol content |
| Server: accept and log `rr-consent-v1`; replace-per-(collection, device) policy; withdrawal handling | donation worker / D1 / Dropbox owner | server policy, consent records |
| Public dataset: allowlist for sidecars, dataset version bump, consent coverage | dataset maintainers (`dx_export`) | publication |
| `RR-EVAL` holdout list format and permanence | repo maintainers | affects every future training run |
| `anki-revlogs-10k-raw` redistribution of derived `schedule/` sidecars, if ever published | open-spaced-repetition (dataset licence/terms) | gated dataset; access was granted for this analysis only |

**Reversible, done or doable without gates:** the converter sidecars (opt-in flag, byte-identical default), the fixtures, every analysis script, the proxy check, the simulation and this document. AnkiWeb, AnkiDroid and AnkiMobile need no change: they preserve unknown data and do not randomize.

---

## 13. Remaining work

1. Done: real-interval rerun (§1.5) and scheduled-vs-actual analysis across 723 users (§1.6). Optional: build `schedule/` sidecars for all 10k users from the raw export (one minute for 723 users) for use outside RR01.
2. Client prototype behind a build flag: the E2 hook for FSRS and Curve, with deterministic-draw tests and an E2E test that the revlog `ivl` equals the applied interval. Then the Instant eligibility override, with the queue, minimum, count and search tests listed in §3.4.
3. Pilot as in v1 §9, with E2 as the Phase 1 policy. Latency means about 75% of assignments are observed within 8–12 weeks.

---

## 14. Paths

- **Design and reports:**
  - `artifacts/ex/rr01/design-v2.md` (this file) and `design.md` (v1)
  - `sim-report.md`, `sim-summary.json`, `coverage-report.md`, `literature.md`
- **Analysis scripts:**
  - `scripts/rr01_sim.py`: pass 1, per-user E1 and E2 observation sets, past-only
  - `scripts/rr01_sim_report.py`: comparison, Monte Carlo cost, bootstrap CIs
  - `scripts/rr01_proxy_check.py`: proxy vs real `ivl`, on a local collection copy
  - `scripts/rr01_raw_schedule.py`: `schedule/` sidecars for 10k users from `anki-revlogs-10k-raw`, with a row-alignment check
  - `scripts/rr01_sched_vs_actual.py`: scheduled vs actual intervals across users
  - real-interval results: `sim-real-report.md`, `sim-real-summary.json`, `sched-vs-actual.md`, `sched-vs-actual.json`
- **Dataset plumbing:**
  - `scripts/rr01_sidecars.py`: package format, merge, status rules, sidecar writer and reader
  - `scripts/donations_to_dataset.py`: `--sidecars`
  - `scripts/rr01_fixture.py`: E2E fixture and bit-identity proof
- **Not committed:** per-review simulation outputs, the raw export and the derived per-user sidecars, under `/mnt/bulk/ML/anki-rwkv-work/scratch/rr01/{sim,sim-real,full,raw}`.
