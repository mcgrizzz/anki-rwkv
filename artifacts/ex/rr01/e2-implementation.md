# RR01 E2: randomized next-interval assignment, implementation design

Status: **implementation design. The dataset plumbing, analysis and fixtures are implemented. The client changes are specified here but not built.**
- Production scheduling stays unchanged until the client changes ship behind an explicit opt-in (§9).
- This document refines `design-v2.md` §2–§7 for E2. Where they differ, this document wins.

Background:
- Author: mcgrizzz, with an AI agent (Claude). Written 2026-12-01.
- Client sources: `JSchoreels/anki` @ `2203e04bc`. **[V]** means verified in code, **[I]** means inferred.
- All numbers use the real scheduled intervals of the 723 EX01 users, from `anki-revlogs-10k-raw` (`e2-policy.md`, `e2-policy.json`).

Decisions this document implements (2026-12-01):
- E2 is the primary mechanism. It starts at [0.5, 2] and is designed to expand to [0.25, 4] once pilot safety evidence supports it.
- E1 stays as a complement.
- Multipliers are log-uniform, with reciprocal multipliers equally likely.
- Assignments are logged when they occur.
- Dynamic schedulers must not silently override an assignment.
- Units and denominators are stated explicitly.
- Expansion depends on evidence; four weeks is the first assessment point, not an automatic switch.
- These stay in place: model-independent randomization, ordinary recurrent-state updates, review-level metadata, donation compatibility and the independent evaluation cohort.

---

## 0. Summary

1. **Policy E2 v1** (reference implementation: `scripts/rr01_policy.py`, test vectors in `e2-policy-vectors.json`):
   - **Selection:** q = 2% of eligible Review answers, chosen by a deterministic hash of (salt, card id, previous answer id).
   - **Multiplier:** log-uniform on [1/a, a] with a = 2, so P(m) = P(1/m).
   - **Interval caps:** at most +180 days beyond the scheduled interval, and never above the preset's maximum interval. Near either cap the range shrinks symmetrically rather than being truncated.
   - **Minimum base interval:** 4 days.
   - **Rounding:** log-stochastic, so the mean of log(assigned/scheduled) is exactly 0 at every base interval.
   - **Model independence:** no memory model's prediction enters the draw.
2. **Risk at the observation:** +0.21 pp chance of Again per assignment overall, +2.1 pp when the draw lengthens the interval. The 95th percentile per assignment is +5.2 pp. The figures are the same in every base-interval band.
   - At q = 2%, a median user (25.6 eligible passes per active day) gets one extra lapse every ~930 active days.
   - A 90th-percentile user (109 passes per day) gets one every ~220 active days.
   - Workload is neutral: −0.02 [−0.03, −0.01] answers per assignment over 365 days.
3. **Interval caps exist because a short pilot can't observe long intervals.** A lengthened card with a base interval over ~40 days cannot be observed within a 12-week pilot. Risk in those bands therefore stays unvalidated until the outcomes arrive. The +180-day cap only binds above a 180-day base interval (7% of opportunities). That is where outcomes would otherwise arrive one to three years later.
4. **Assignments are logged when they occur, treated and control alike, completed or not.**
   - One record per opportunity is written in a per-device research store when the card is displayed, and updated at the answer and at the outcome.
   - It holds the scheduled interval, assigned interval, multiplier, the three uniform draws, the selection probability, the policy and its version, the scheduler, the outcome and the reason the assignment closed.
   - The converter adds the elapsed interval, the observed `lastIvl`, override detection and a recheck of every draw from the exported salt.
5. **No silent override.** The client code shows only five mechanisms that rewrite a Review card's interval after an assignment:
   - FSRS reschedule on change;
   - the fork's RWKV Reschedule;
   - Set Due Date;
   - Forget;
   - sync last-writer-wins.

   And RWKV-Instant ignores due dates entirely. The design handles them as follows:
   - **Automatic or bulk reschedules skip** cards with a valid exploration hold.
   - **Single-card user actions win but are recorded.** The hold becomes invalid, the assignment closes as interrupted, and the action leaves a revlog row the converter flags.
   - **Instant honours the hold** through one eligibility override that also covers the daily minimum, counts and search.
   - **Anything missed is caught by the converter**, which compares the observation's `lastIvl` with the assigned interval.
6. **Expansion to [0.25, 4] needs evidence, not elapsed time** (§6).
   - The criterion is measured by randomization: the excess lapse rate of lengthened assignments over shadow controls.
   - It needs about 1,000 observed lengthened outcomes. 50 users over 12 weeks give ~620, and 100 users over 12 weeks give ~1,170.
   - Expansion goes band by band: only bands whose lengthened outcomes have been observed are widened.

---

## 1. Policy

### 1.1 Opportunity

All of these must hold:

- The answer states of a card in the **Review** state are displayed on an enrolled desktop device, in an enrolled preset, under FSRS, RWKV-Curve or RWKV-Instant. SM-2 is excluded initially.
- The card is in its home deck, not a filtered one.
- No open assignment exists on the card (§4.3).
- The chosen-grade **base interval** b allows a range: b ≥ 4 days, a_eff(b) ≥ 1.1, and b ≥ a_eff(b).
  - Under FSRS and Curve, b is the scheduler's interval after its fuzz and load balancing.
  - Under Instant, b is the due-date companion's interval (§5.3).

Every opportunity produces one record: treated (arm 1) or control (arm 0).

### 1.2 Draws (model-independent)

- u_k = SHA-256(`"rr01|<salt>|<card id>|<prev_rid>|<k>"`), with the first 8 bytes read as big-endian /2^64, for k ∈ {select, m, round}.
  - prev_rid is the id of the card's most recent revlog row with ease 1–4, or 0 if there is none.
  - The salt is a per-collection random value: synced config, 32 hex digits, exported in `rr01_meta`.
- **Why prev_rid rather than reps:**
  - Undo restores the same prev_rid, so a redisplay gets the same draw.
  - Forget resets `reps` but never reuses a revlog id.
  - prev_rid is in every donated revlog, so the converter can recompute every draw, including the shadow controls (§4.4).
- Arm = 1 if u_select < q.

### 1.3 Multiplier and interval

- **Effective range:** a_eff(b) = min(a_band(b), 1 + E/b, max_ivl/b), with E = 180 d.
  - The range shrinks symmetrically, so m stays log-symmetric, rather than being clipped on one side.
  - The cap depends only on b and the preset, never on a model, so randomization stays model-independent.
- **Multiplier:** m = exp((2·u_m − 1)·ln a_eff), log-uniform on [1/a_eff, a_eff].
- **Rounding:** x = m·b and t ∈ {⌊x⌋, ⌊x⌋ + 1}, upper with probability ln(x/⌊x⌋)/ln((⌊x⌋+1)/⌊x⌋) via u_round. Then E[ln t] = ln x exactly.
- **Exact realized distribution:**
  - P(t | b) is computed in closed form (`interval_distribution`), so propensities are exact.
  - Exact P(t) = P(b²/t) is impossible on integers. With log-stochastic rounding and b ≥ 4, P(shorter) and P(longer) differ by at most 0.024 at b = 4 and by 0.008 at b = 7. Nearest-integer rounding biased the mean log2-ratio by up to −0.05 at small b (`e2-policy.md` §A).
- **Grades:** Hard, Good and Easy use the same (u_m, u_round) quantile of their own range, so the buttons show the assigned intervals.
  - Strict Hard < Good < Easy is restored by +1 day, the client's own rule [V].
  - Again is never changed.

### 1.4 Parameters

| policy | q | bands (base interval → a) | extension cap E | min base | status |
|---|---|---|---|---|---|
| E2 v1 | 0.02 | all → 2 | 180 d | 4 d | Phase 1 |
| E2 v2 (candidate) | 0.02 | ≤ 90 d → 4; > 90 d → 2 | 180 d | 4 d | only after §6 is met for ≤ 90 d |
| later versions | | widen further bands as §6 is met per band | | | |

Each version is fixed. A change means a new version and a new evaluation sub-cohort.

---

## 2. Interval limits and forgetting-risk bounds

### 2.1 Risk by base-interval band (`e2-policy.md` §B/C)

- **Unit:** the change in the probability that the observation is answered Again, in percentage points per assignment.
- **Model:** FSRS-6 with the user's parameters, assigned interval against the real scheduled interval.

| base interval | share of opportunities | [0.5, 2] all draws | [0.5, 2] lengthened only | [0.25, 4] all | [0.25, 4] lengthened | [0.25, 4] + cap 180 d, lengthened |
|---|---|---|---|---|---|---|
| 4–6 d | 16% | +0.22 | +2.2 | +0.81 | +4.8 | +4.8 |
| 7–30 d | 38% | +0.21 | +2.1 | +0.80 | +4.5 | +4.5 |
| 31–90 d | 17% | +0.20 | +2.0 | +0.79 | +4.5 | +4.3 |
| 91–180 d | 7% | +0.19 | +2.1 | +0.76 | +4.7 | +2.8 |
| 181–365 d | 4% | +0.20 (cap: +0.12) | +2.2 (cap: +1.7) | +0.79 | +4.8 | +1.7 |
| 366–730 d | 2% | +0.18 (cap: +0.03) | +2.1 (cap: +0.9) | +0.73 | +4.7 | +0.9 |
| > 730 d | 1% | +0.21 (cap: +0.01) | +2.1 (cap: +0.4) | +0.79 | +4.7 | +0.4 |

- **Proportional risk is flat across bands,** because FSRS scales retrievability with t/S. Long intervals are not riskier per assignment in probability terms.
- **The reasons for an absolute cap are different:**
  - **Latency:** a 365-day card at m = 2 is observed two years later, beyond any pilot or evaluation window.
  - **Unvalidated risk:** a 12-week pilot observes no lengthened outcomes for base intervals over ~40 days, so the risk model is untested there.
  - **Cost of a lapse:** one lapse on a mature card costs the user more relearning, in absolute terms, than one on a young card.
- **What the +180-day cap costs:** for [0.5, 2] it only changes bands above 180 days. For [0.25, 4] it cuts late-mature coverage from 4.3% to 3.7% of observations.

### 2.2 Bounds adopted

- **Absolute:**
  - assigned t ≤ b + 180 d and t ≤ the preset's maximum interval, by shrinking the range symmetrically, never by clipping;
  - b ≥ 4 d.
- **Per-assignment risk:** bounded by construction. The 95th percentile is +5.2 pp ([0.5, 2]) and +10.3 pp ([0.25, 4] with the cap).
- **No model-based truncation in the randomization.** An R floor would make t depend on a model, so it is not part of the draw.
- **R floor as a logged safety escape, Instant only:**
  - If Instant's live score falls below 0.6 while a hold is active, the hold is released and the assignment closes with `end_reason = 4`.
  - The observation stays in intention-to-treat analyses and is flagged.
  - Expected to bind on under 2% of holds; this is monitored.
  - FSRS and Curve need no escape: once the stored due day passes, the card is due by normal rules.

---

## 3. Units and denominators

| quantity | unit | definition |
|---|---|---|
| Δlapse at observation | percentage points per assignment | P(Again at the observation answer \| assigned t) − P(Again \| scheduled b), FSRS-6 with the user's parameters |
| Δreviews (horizon H) | answers per assignment | expected number of answers to the assigned card (reviews plus relearning steps) within H days after the assignment answer, minus the same with the scheduled interval. Both arms use DR 0.9 (interval = S) after the observation, with common random numbers |
| Δlapses (horizon H) | Again answers per assignment | as Δreviews, counting Again answers |
| Δmean R | percentage points | change in the card's time-averaged retrievability over H days |
| per 100 eligible passes | ×(100·q) = ×2 | an eligible pass is a passing answer of a Review card meeting §1.1 |
| per active day | × q × eligible passes per active day | median user 25.6 passes per active day (0.51 assignments per day); 90th percentile 109 (2.2 per day); each user's last 180 days |

Results (`e2-policy.md` §D, 95% Monte Carlo intervals):

| policy | Δlapse at obs | Δreviews 365 d | Δlapses 365 d | Δmean R 365 d | Δreviews 1095 d | Δlapses 1095 d | extra lapses per active day, median user / p90 user |
|---|---|---|---|---|---|---|---|
| [0.5, 2] + cap | +0.20 pp | −0.021 ±0.011 | −0.001 ±0.002 | −0.06 pp | −0.007 ±0.014 | +0.002 ±0.003 | 0.0010 / 0.0044 (one per ~980 / ~230 active days) |
| [0.25, 4] + cap | +0.69 pp | −0.083 ±0.016 | −0.003 ±0.003 | −0.20 pp | −0.021 ±0.021 | +0.005 ±0.003 | 0.0035 / 0.015 (one per ~280 / ~66 active days) |

How to read these:
- **The window counts can mislead.** Δlapses inside a fixed window is near zero because lengthening pushes reviews, and their lapses, beyond the window; for long intervals the observation itself can fall outside it.
- **Two quantities carry the safety signal:**
  - Δlapse at the observation;
  - Δmean R, the time the user spends with a lower chance of recall.
- **Model dependence:** all downstream numbers assume FSRS-6's stability gain after a lengthened interval. Measuring that gain is what the experiment is for, so the downstream cost is a projection, not a bound.

---

## 4. Logging assignments when they occur

### 4.1 Per-device store

- **Where:** a fork-owned table `rr01_assignments` in the collection, written only by the device that made the assignment. It is outside the undo system and is not synced.
- **How it travels:** donated inside the campaign package (`design-v2.md` §6.2, §7). A one-way full download stashes and re-inserts it.
- **Keys:**
  - Natural key: (device, mech, card id, prev_rid). A redisplay after undo reuses the same record.
  - Row key: (device, seq).
- **Size:**
  - One row per opportunity, about 150 bytes compact.
  - About 2k rows a year for a median user (25.6 eligible passes per active day × 23% active days, ≈ 0.3 MB) and about 32k at the 90th percentile (≈ 5 MB).
  - Local storage only, never config sync. In the donation package it compresses well.
  - If package size matters, controls can later be logged in a 4-column compact form. The schema allows it.

### 4.2 Record (schema v2, `scripts/rr01_sidecars.py:ASSIGN_COLS`)

| field | written at | meaning |
|---|---|---|
| device, seq, mech (2), policy, version, arm | display | identity, policy and arm |
| cid, prev_rid, opp_ms | display | opportunity |
| u_select, u_m, u_round, p_select (= q), a_eff, m | display | draws, logged as computed; the converter recomputes u_select from the salt |
| base_ivl, assigned_ivl, counterfactual_ivl, max_ivl, grade | answer | scheduled (original) interval of the chosen grade; applied interval (controls: base); what a treated draw would give |
| scheduler (1 FSRS, 2 Curve, 3 Instant), hold_until_ms | answer | scheduler mode; Instant or other hold |
| rid, outcome | answer | assignment answer id. Outcome: 1 applied, 2 Again chosen (not applied), 4 displayed but not answered, 5 answered on a path that bypasses the hook (Grade Now, mobile), 6 not eligible at answer (custom_data cap, preset changed) |
| end_reason, observed_rid | observation or interruption | 0 open, 1 observed, 2 user action (Set Due Date, Forget, suspend, deck move), 3 automatic reschedule skipped or detected, 4 Instant R-floor escape, 5 card left the enrolled scope |
| status, updated_ms, payload | any | retraction (status 1, later updated_ms); payload is free JSON (Instant score and target at assignment, label intervals) |

**Converter-derived fields** (`research_assignments` sidecar):
- assign_th, observe_th;
- elapsed_days (study days) and elapsed_secs, the **actual elapsed interval**;
- last_ivl_at_obs (the revlog `lastIvl` of the observation);
- override: assigned ≠ `lastIvl` at the observation;
- manual_between: a revlog row of type 4 or 5 between the two answers;
- u_check: recomputed draw matches;
- join: the rid is a kept row of the same card.

**Per-row** `research` sidecar: status, role (treated or control, answer or observation), assignment index, and flags (early, late, override, manual, client-recorded interruption, filtered-deck observation).

### 4.3 Lifecycle

```
display ──(answer pass)──▶ applied ──(next answer of the card, any device)──▶ observed (end 1)
   │            │                 ├─(Set Due Date / Forget / suspend / deck move)──▶ interrupted (end 2)
   │            │                 ├─(bulk reschedule tried; skipped, or detected)──▶ (end 3 if it went through)
   │            │                 └─(Instant score < floor)───────────────────────▶ escape (end 4)
   │            └─(Again)──▶ outcome 2 (closed; the card is the scheduler's)
   ├─(undo of the answer)──▶ back to display (same record, same draw)
   └─(session ends / skipped)──▶ outcome 4 (closed when the card is next displayed with a new prev_rid)
```

- **One open assignment per card.** While one is open, the card cannot be selected again, by E2 or by E1.
- **Mobile, AnkiWeb and Grade Now:** if the observation is answered there, the client does not see it, so the converter closes the assignment from the revlog, which is complete across devices.

### 4.4 Shadow controls

- Controls are logged, so the control arm is observed, not reconstructed.
- The converter also recomputes `u_select` for every logged opportunity. Any mismatch (`u_mismatch`) or inconsistency between arm and draw (`arm_mismatch`) is a logging bug. Both must be 0 (fixture-tested).
- **Why the converter can't build controls from revlog alone:** it can't tell which answers were made on a research desktop. Mobile answers had probability 0 of assignment.

---

## 5. Protecting the intervention from dynamic mechanisms

### 5.1 Mechanisms (client audit, read-only)

| mechanism | trigger | revlog trace | handling |
|---|---|---|---|
| FSRS reschedule on change (`deckconfig/update.rs:421`, `memory_state.rs:507-582`), including RWKV presets | user saves options with the box ticked (default off) | type 5, ease 0 | **preserve:** skip cards with a valid hold; report the count |
| RWKV Reschedule (Rust `rwkv.rs:269-331`; deck browser and options buttons) | user, bulk | **none** | **preserve:** skip held cards in `apply_rwkv_review_reschedule`; report the count. Writing a type-5 row is optional |
| Set Due Date (`reviews.rs:132-182`) | user, per card | type 4 | **user wins:** hold invalid, end 2, flagged |
| Forget (`new.rs:146-172`) | user | type 4 | user wins; the card becomes New |
| suspend, bury, sibling bury, unbury at rollover (`bury_and_suspend.rs`) | user or automatic | none | due unchanged; the delay shows as elapsed > assigned (flag) |
| filtered decks or custom study "review ahead" | user | observation type 3 | flagged (bit 5); early observation shows as elapsed < assigned |
| sync last-writer-wins (`chunks.rs:230-236`) | automatic | revlog unioned | can drop the hold or interval; detected by the converter (observation `lastIvl` ≠ assigned) |
| answer-button redraw (`reviewer.py:446-453`, `1057-1067`, `2357-2369`) | automatic | none | **hazard:** the hook runs again on already edited states. The edit must be idempotent: store the base per (cid, prev_rid) and set absolute values |
| card-state customizer JS (`reviewer.py:802-812`) | config | none | runs before our hook; ours wins [V] |
| RWKV-Instant presentation (gathering, minimum, counts, search, deferred) | automatic | none | **hold** (§5.3) |
| Instant workload forecast (`instant_forecast_queue.rs:64-84`) | automatic | none | fill the hold field there too, or document that the forecast ignores holds |
| check database, note-type change, apkg import, params/DR change without reschedule | user | none | no due/ivl change [V]; ignore |

The fork has no automatic or model-change reschedule, and Instant never writes due/ivl [V].

### 5.2 Exploration hold (all schedulers)

- **Written** in the same transaction as the answer, through the answer state's `custom_data`. It survives the answer path, sync and Grade Now [V].
  - Format: `{"xr": reps_after_answer, "xd": due_day}`.
  - Merge with the card's existing custom_data. If the result would exceed 100 bytes, **skip the assignment** (outcome 6); otherwise the answer would fail [V].
- **Valid only if all hold:**
  - card type and queue are Review;
  - `reps == xr`;
  - the card's (original or current) due day == `xd`.

  So Set Due Date, Forget, a reschedule or a sync overwrite invalidates it automatically. User actions win, and nothing needs to clear it.
- **FSRS and Curve:** stored due already gates presentation [V]. The hold exists only so that bulk reschedules can recognise held cards and skip them.

### 5.3 RWKV-Instant

- **Base interval:** the companion interval of the chosen grade, shown on the buttons [V]. Instant has no observable natural interval, so m multiplies the companion. The analysis treats Instant observations as "interval relative to companion".
- **Eligibility override:** `rwkv_review_candidate_metadata` (`rwkv.rs:818-878`) gets `exploration_due: Option<bool>`, built from a valid hold. It is used as `metadata.review_step_due.or(exploration_due).unwrap_or(!score_above_target)`.
  - Before T the card is Blocked, including for the daily minimum, because the ignore-target path reads the same flag [V].
  - From T it is Eligible regardless of score.
  - Every Instant presentation path calls this function [V].
  - Fill the same field in `instant_forecast_queue.rs`.
- **Ranking at T:** held cards that become eligible rank first, so a tight limit or a high score doesn't push them back.
- **Queue refresh:** a queue rebuild is triggered when a hold's day arrives. Today there is no trigger like `next_review_step_due` [unresolved], so in practice this happens at rollover. T has day granularity, matching due semantics.
- **Escape:** if the live score falls below 0.6 while the hold is active, release it, record end 4, and flag the observation.

### 5.4 Idempotent display hook (FSRS, Curve, Instant companion)

On each call for card c:

1. If the states for (c, prev_rid) were already processed in this display, re-apply the stored absolute intervals and stop.
2. Otherwise read each grade's base interval from the scheduler's states.
3. Compute the assignment (`assign()`, identical to the reference) and set `scheduled_days = t` with `fuzz_delta_days = 0` (`_set_review_interval_if_present`) [V].
4. Attach the hold to each passing state's `custom_data`.
5. Write or update the display record.

The answer applies the chosen state verbatim [V].

---

## 6. Evidence-based expansion criteria

### 6.1 What a pilot can measure (`e2-policy.md` §E)

- **Statistic:** the excess Again rate of lengthened assignments (m > 1) over controls at the scheduled interval, randomized and user-clustered.
- **Simulation:** [0.5, 2] true excess ≈ +2.1 pp, q = 2%, each user's own study rate.

| users × weeks | observed assignments | observed lengthened | 95% CI half-width |
|---|---|---|---|
| 30 × 4 | 180 | 77 | ±6.6 pp |
| 50 × 4 | 290 | 115 | ±6.0 pp |
| 50 × 8 | 805 | 358 | ±3.2 pp |
| 50 × 12 | 1,340 | 617 | ±2.4 pp |
| 100 × 8 | 1,580 | 707 | ±2.3 pp |
| 100 × 12 | 2,570 | 1,165 | ±1.8 pp |
| 200 × 8 | 3,300 | 1,444 | ±1.7 pp |

**Four weeks is too early to decide with 30–100 users.** It is the first assessment point, mainly for integrity and tolerability. The safety criterion needs about 1,000 observed lengthened outcomes.

### 6.2 Criteria

Pre-registered before the pilot starts, and evaluated at 4 weeks and then every 4 weeks. All must hold for a band to move to the wider range.

1. **Integrity** (any failure stops expansion and triggers a fix):
   - `u_mismatch = 0` and `arm_mismatch = 0`.
   - The revlog `ivl` of every applied treated assignment equals `assigned_ivl`.
   - Unexplained overrides (override flag without a type 4/5 row or a client end_reason) below 1% of observations; all overrides below 5%.
   - Coverage complete on at least 95% of enrolled study days.
   - Assignment logging complete: at least 99% of treated displays have a closed or open record.
2. **Precision:** at least 1,000 observed lengthened outcomes in the bands being expanded, from at least 30 users. The CI half-width of the excess-lapse statistic must be ≤ 2 pp.
3. **Safety at the observation** (randomized):
   - The upper 95% bound of observed excess / predicted excess for lengthened draws is ≤ 1.5. The prediction is FSRS-6 with the user's parameters at assignment, frozen in the analysis plan.
   - Dose-response: the excess at m ∈ [1.5, 2] is not above its prediction by more than the same factor.
   - The projected average Δlapse at the observation for the wider range (prediction × upper bound of the ratio) is ≤ 1.5 pp per assignment. That is about 2× the model's +0.7 pp for [0.25, 4] with the cap.
4. **Downstream** (randomized, at the later assessments):
   - The next interval's recall after a lengthened observation is not worse than for controls by more than 1 pp (upper bound).
   - The time to regain the pre-lapse interval after research-induced lapses is not longer than after ordinary lapses (descriptive).
5. **Workload:** realized answers per enrolled user-day are not higher than in the pre-enrollment period of the same users, adjusted for trend, by more than 1% (upper bound). Expected: no change.
6. **Tolerability:** research opt-outs and support reports per enrolled user-month do not exceed a threshold agreed with upstream before the pilot. No user-visible malfunction (stuck cards, failed answers).
7. **Per band:** a band widens only when criteria 2 and 3 are met *within that band*. Bands whose lengthened outcomes cannot yet be observed keep the narrower range. This is why E2 v2 widens only bases ≤ 90 d.

**Possible outcomes at each assessment:**
- **expand** the qualifying bands (a new policy version and sub-cohort);
- **continue** collecting;
- **narrow or stop:** if criterion 3's upper bound exceeds 2 or any integrity failure persists, return to [0.5, 2] with the cap, or pause.

The thresholds above are proposals. Criteria 3 and 6 are value judgements that need upstream agreement (§9).

---

## 7. E1 as a complement

- **Unchanged from `design-v2.md` §4.**
- **When:** E1 runs only after E2 v1 is stable, at p = 1% and at most 5 per day.
- **Logging:** E1 uses the same table and record (mech 1, `pool_size`, `p_select = p/pool`). Unselected opportunities are logged as controls on a 1-in-10 sample.
- **Cards with an open E2 assignment are excluded from the E1 pool.**

## 8. Invariants preserved

| invariant | how |
|---|---|
| model-independent randomization | draws depend only on (salt, cid, prev_rid) and the base interval; caps depend on b and the preset; the R floor is a logged escape, not part of the draw |
| ordinary recurrent-state updates | assignment and observation answers are normal revlog rows (no new type); all completed reviews stay in every stream; research status is never a model input |
| review-level metadata | per-device store → package tables → `research`, `research_assignments` and `schedule` sidecars joined on `review_th` |
| donation compatibility | tables are optional in the package; the default converter output is byte-identical (fixture vs `23d62644` and `HEAD`); old packages and the 10k data give status 0 (unknown) |
| independent evaluation cohort | `RR-EVAL` users by salted collection-id hash (`design-v2.md` §10); each policy version is its own sub-cohort |

## 9. Changes and coordination

**Implemented in this repo** (opt-in, reversible):
- `scripts/rr01_policy.py`: the reference policy and test vectors.
- `scripts/rr01_sidecars.py`: schema v2, the assignments sidecar, override and draw checks.
- `scripts/donations_to_dataset.py --sidecars`.
- `scripts/rr01_fixture.py`: 20 checks, all pass.
- `scripts/rr01_e2_policy.py`: the analysis behind this document.

**Client fork** (behind an explicit opt-in: a research enrollment flag per profile, with consent; the build flag off by default):

1. The display hook (§5.4), using the same `assign()`, checked against `e2-policy-vectors.json` in a Rust or Python unit test.
2. The `rr01_assignments` store (§4), with writes outside undo, full-download stash and re-insert, and export into the campaign package scoped to exported cards.
3. The hold in `custom_data` (§5.2) and validity in `rwkv_review_candidate_metadata`, plus the forecast candidates.
4. Bulk-reschedule guards in `apply_rwkv_review_reschedule` and the `update_memory_state` reschedule closure, with a skipped count shown to the user.
5. Instant: eligibility override, ranking at T, queue refresh at T, R-floor escape.
6. Tests:
   - the draw matches the vectors;
   - labels equal the applied intervals;
   - revlog `ivl` equals `assigned_ivl`;
   - redraw is idempotent;
   - undo and redisplay keep the same record;
   - Set Due Date and Forget invalidate the hold;
   - bulk reschedule skips held cards;
   - Instant blocks before T and makes the card eligible at T, including the minimum, counts and search;
   - the custom_data cap leads to a skip;
   - the 100-byte custom_data limit is never exceeded.

**Donation server:**
- Accept schema v2 tables (no protocol change: they are inside the `.colpkg`).
- Log the consent text `rr-consent-v1`.
- One upload replaces the previous one per (collection, device).

**Dataset:** sidecars stay out of the public export until consent and allowlist are versioned (`design-v2.md` §7).

**Upstream agreement needed:**
- the criterion 3 and 6 thresholds;
- the +180-day cap;
- the q value;
- the pilot size: 100 users × 12 weeks reaches the precision criterion, 50 × 12 does not quite.
