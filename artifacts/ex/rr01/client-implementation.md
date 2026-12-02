# RR01 client implementation: architecture, RWKV-Instant, pilot analysis plan

Status: **client implemented as an experimental, off-by-default module of the fork (local branch `rr01-addon`, not pushed). The dataset converter reads its output.** This document covers what was built, where it deviates from `e2-implementation.md`, and the analysis rules for the pilot.

## 1. Summary

- **One small module, one generic hook.**
  - The client is a self-contained Python package, `qt/aqt/research/`. Its policy, store and adapters use only `anki` and the standard library.
  - It uses one new generic core hook, `gui_hooks.reviewer_will_commit_answer(answer, reviewer, card) -> CardAnswer`. The hook runs after the answer is built and before it is saved.
  - No Rust, scheduler, queue, search or reschedule code changes. `rslib/`, `pylib/` and `proto/` are byte-identical to the base commit.
- **Answer-time assignment.**
  - The draw is applied after the user has chosen a grade, to that grade's interval. The buttons always show the scheduler's own interval, so the grade cannot depend on the arm.
  - This replaces the earlier design, which put the assigned intervals on the button labels (§3).
- **RWKV-Instant: randomized target retention (E2T).**
  - Instant has no fixed interval to perturb, so it randomizes the card's own target retention instead. Instant keeps deciding when the card is eligible.
  - FSRS and RWKV-Curve keep randomized intervals (E2). The sampling, records, consent and donation code are shared (§4).
- **Ordinary memory events.**
  - A changed interval or target goes through ordinary answer processing. The revlog row carries the applied interval, and memory states and RWKV streams see an ordinary review.
  - The next review of the card is an ordinary answer as well.
- **Separate per-device log.**
  - The log is a SQLite file in the profile folder, `<profile>/rwkv-research/rr01.sqlite`. It adds nothing to the collection or to sync.
  - With the user's consent it is attached to campaign uploads as a package member, scoped to the exported cards.

## 2. Extension points (upstream main `7ae6c3d6` and the fork)

| Point | Upstream | Fork | Usable for |
|---|---|---|---|
| after candidate selection, before presentation | none: the v3 queue is built and popped in Rust; `card_will_show` / `reviewer_did_show_question` only observe the card | same, plus Instant's candidate refresh (Rust) | E1 needs a core hook here. Answering a card that is not at the top of the queue fails ("not at top of queue"), so insertion also needs a non-queue answer path |
| after state calculation, before commit | `reviewer_will_answer_card(ease)` runs *before* `build_answer`. An add-on can rewrite `reviewer._v3.states.<grade>` (private attribute); rslib validates only `current_state`, never `new_state` | same; `set_answer_rwkv_metadata` runs after `build_answer` | E2 without a core change (fallback). E2T needs the fork's `CardAnswer.desired_retention_override(_is_final)` |
| new generic hook | — | `reviewer_will_commit_answer(answer, reviewer, card)`, added here: 18 lines in `genhooks_gui.py`, 1 line in `reviewer.py` | E2 and E2T without private attributes |
| custom scheduling (JS `customData`) | runs before the buttons are drawn, so a treatment would show on the labels | same | rejected (preview blinding) |
| post-answer | `reviewer_did_answer_card` | same | confirm the record with the new revlog id |

**Footprint of the two implementations:**

| | Rust variant (`rr01-e2`, `4aff66df0`, reference only) | Python module (`rr01-addon`, shipped) |
|---|---|---|
| existing files changed | 11 core files: answering, revlog, FSRS reschedule, RWKV reschedule and eligibility, Instant forecast, protos, service, campaign export; about 210 lines | 5 files: hook definition (18 lines), `reviewer.py` (1), `main.py` (3), `donation_sharing.py` (16), strings (35), plus release notes |
| new code | 1,944 lines of Rust, tests included | 1,095 lines of Python, plus 553 lines of tests |
| scheduling internals touched | answer path, Instant eligibility (exploration hold), reschedule guards | none |
| UI | not built | dialog, menu entry, donation integration |
| portable to stock Anki / FSRS Helper | no | the E2 path runs on Anki ≥ 23.10 through the fallback hook |

The Rust variant's additional power was its exploration hold: Instant would block or force a card until its assigned day, and bulk reschedules would skip open assignments. That power is also why it touched eligibility, reschedule and forecast code. The Python module gives up the hold (§4, §7). In return it is reviewable as one hook plus an isolated package.

## 3. User experience and consent

- **Menu.** Support → *Randomized review research (experimental)…*. One dialog holds the following, all off by default:
  - an explanation of what is randomized, the cost, and what is logged;
  - the participation checkbox, with a confirmation prompt;
  - the rate, 0.5–10% (default 2%);
  - a separate checkbox to include the log in campaign donations;
  - a live status line: randomized and unchanged answers recorded, cards waiting, log size;
  - *Leave the study…*.
- **Preview blinding.**
  - The draw happens after the grade is chosen, and applies only to that grade's interval.
  - The buttons show the scheduler's interval. Card Info and the Browser show the real due date.
  - The consent text says the button labels are not changed, so nothing the user is shown is false.
  - Within a session, the user is never told that a particular answer was treated.
- **Eligibility.** All of these must hold:
  - the card is a Review card in the Review queue, before and after the answer;
  - the grade is not Again;
  - the card is not in a filtered deck;
  - the base interval is at least 4 days;
  - the deck is scheduled by FSRS, RWKV-Curve or RWKV-Instant (SM-2 is excluded).
- **Pausing, leaving and donation opt-out.**
  - Unticking participation pauses: no new assignments, and outstanding ones run their course.
  - Leaving can also *release* outstanding assignments and *delete* the log:
    - Randomized intervals keep their due dates. They are ordinary due dates, and the card is scheduled normally from its next review.
    - A randomized target is restored to the card's previous own target, which was logged at assignment. If something else has changed the target since, it is left alone.
  - Released records end with `end_reason = 6`. Turning donation off stops attaching the log; no other behaviour changes.
- **Changing scheduler with outstanding assignments.**
  - An interval assignment is a due date, and every scheduler honours due dates. Instant can still present the card earlier: the converter sees this as an early observation (non-compliance, §6).
  - A target assignment only acts while the deck uses Instant. Under another scheduler it is inert. ITT still counts it, which dilutes the effect; the record keeps the scheduler it was assigned under.
  - New assignments always use the mechanism of the deck's current scheduler.

## 4. RWKV-Instant: three approaches

| | (a) E2 forced intervals | (b) randomized selection at queue time (E1-like) | (c) randomized per-card target retention (E2T, chosen) |
|---|---|---|---|
| scientific value | timing randomized directly; for Instant, the fallback interval is not when Instant would show the card, so the "base" is not Instant's own counterfactual | the cleanest: the timing of the observation is exogenous at the moment of choice, independent of model predictions | the target, not the time, is randomized. Elapsed time shifts by the same log-uniform factor on the reference curve. The variation is in the policy, which is enough to identify how stability changes with R at review |
| model independence | yes | yes | yes for the assignment: the mapping uses a fixed reference decay (0.1542) and no model output. When the card is shown still depends on Instant's predictions, as all Instant scheduling does |
| workload | neutral in expectation | adds answers (insertions) unless they replace another card | neutral in expectation (log-symmetric) |
| footprint | exploration hold in Instant eligibility, forecast and reschedule (the Rust variant) | a core next-card hook, a non-queue answer path, and pool-size logging | none beyond the shared hook: uses the fork's existing `desired_retention_override_is_final`, which saves the card's own target |
| interference with Instant | high: overrides its eligibility | medium: interleaves cards Instant did not pick | low: Instant still decides; the target is clamped to [0.5, 0.99], so its natural floor still releases a card that is likely forgotten |
| add-on portable | interval part yes | no | fork only (the override field is fork-specific) |

The mapping is R′ = (1 + m·(R0^(−1/d) − 1))^(−d), with d = 0.1542 and m drawn as in E2. At R0 = 0.9: m = 0.5 → 0.940; m = 2 → 0.846.

Anki saves a card's own target to two decimals, so R′ is rounded stochastically to the 0.01 grid with the assignment's `u_round` draw. This keeps E[R′] unchanged, and the logged `assigned_target` is exactly what is saved. The base target is taken in this order:
1. a final override, if one is set;
2. otherwise the dynamic target for the chosen grade;
3. otherwise the override;
4. otherwise the preset target.

**Recommendation.** Keep (c) for Instant. (b) is scientifically the best, but it is the only option that needs scattered core changes (queue, answer path, counts). Revisit it only if E2T's dilution (§7) turns out large.

## 5. Storage, sync and donation overhead (measured)

Every opportunity is logged: treated and control, completed or not. Controls are compact; they hold only what the revlog cannot supply.

| row | store (vacuumed) | donation member (deflated) |
|---|---|---|
| control | 112.6 B | 44.9 B |
| treated interval | 170.0 B | 85.2 B |
| treated target | 181.0 B | 81.2 B |

- **Median participant:** about 2k opportunities a year. That is ≈ 0.23 MB a year on disk and ≈ 0.09 MB a year in donations.
- **90th percentile:** about 32k opportunities a year. That is ≈ 3.6 MB a year on disk and ≈ 1.5 MB a year in donations.
- **Collection and sync growth:** none. Coverage is one row per study day. Opportunity counts come from `e2-implementation.md` §5.

## 6. Pilot analysis plan

**Recruitment.**
- Target: 100 users for 12 weeks. This is a precision target, not a release gate.
- The policy stays E2 v1 / E2T v1 ([0.5, 2]) until the expansion criteria below are met. Expansion is a reviewed code change; nothing widens on elapsed time.

**Estimands.** Per opportunity, intention-to-treat by arm.
- **Lapse at observation:** an Again at the card's next answer.
- **Risk across all assignments:** R_all = P(lapse | treated) − P(lapse | control).
- **Risk among lengthened assignments:** R_long, the same comparison restricted to opportunities whose *shadow* multiplier is above 1.
  - The shadow multiplier is recomputed from the exported salt for both arms, so the subset is defined before treatment and stays randomized.
  - The shortened half is analysed the same way, as a benefit check.
- **Model-predicted values on the reference curve at DR 0.9:**
  - R_long ≈ +2.6 pp, R_short ≈ −2.1 pp, R_all ≈ +0.2 pp;
  - under the [0.25, 4] expansion, R_long ≈ +5.6 pp.

**Censoring: cohort defined before treatment.**
- At a look with data cutoff T, the analysis cohort is every opportunity with opp + max(base, counterfactual) days + 14 days grace ≤ T.
- Both intervals are known for both arms, so cohort membership cannot depend on the arm. Long intervals enter only once both arms could have been observed.
- Within the cohort, the converter's sidecars give each opportunity one of three states: observed, pending, or not observed (card deleted or suspended, user stopped studying).
- Reported for each arm:
  1. the cumulative incidence of observation (Kaplan–Meier, with leaving, card removal and released assignments as competing events);
  2. the lapse rate among observed;
  3. a composite ITT outcome: lapse, or not observed by due + grace;
  4. a tipping-point analysis: how much higher than the observed lapse rate the unobserved treated assignments would need to lapse to change the decision.

**Non-compliance.**
- What counts:
  - observation earlier or later than assigned (flags in the sidecar);
  - overrides detected from `lastIvl` (FSRS or RWKV bulk reschedule, Set Due Date, a FSRS Helper reschedule);
  - filtered-deck observations;
  - early presentation by Instant;
  - E2T assignments reset by a memory-state recompute (§7).
- Analyses:
  - Primary: ITT.
  - Per-protocol: excludes flagged observations; descriptive only.
  - CACE / instrumental variables: two-stage least squares of lapse on log(elapsed / base), instrumented by arm × log m. This estimates the effect per unit of the actually achieved timing change.

**Clustering and repeated looks.**
- **Clustering:**
  - All intervals are user-clustered: a cluster bootstrap over users (2,000 resamples) and GEE with an exchangeable working correlation as a cross-check.
  - Every decision also needs ≥ 50 users with an observed lengthened assignment.
  - No user may contribute more than 10% of the observed lengthened assignments; above that the user is down-weighted, with a leave-one-user-out sensitivity check.
- **Looks:**
  - Three looks, at information fractions 1/3, 2/3 and 1 of the planned 1,000 observed lengthened treated assignments with base ≤ 90 days. The schedule is by information, not calendar.
  - Lan–DeMets O'Brien–Fleming spending, one-sided α = 0.05.
  - The z boundaries are 3.203, 2.142 and 1.694, with cumulative α of 0.0007, 0.016 and 0.05, computed by simulation for this plan.

**Precision.**
- With 1,000 observed lengthened treated assignments, a lapse rate of 12% and a design effect of 1.5, the SE of R_long is ≈ 1.27 pp, and the final-look margin is 1.69 × SE ≈ 2.2 pp.
- A true R_long at the predicted +2.6 pp therefore gives an upper bound of ≈ 4.8 pp. The pilot is just powered for the 5 pp margin below.

**Expansion criteria: v1 → v2.** v2 is [0.25, 4] for base ≤ 90 days and is introduced only by a code change. All of the following must hold at a look:
1. The upper confidence bound of R_long (spending-adjusted) is ≤ **5 pp**. That is 2× the predicted +2.6 pp, and about the predicted R_long of v2 itself.
2. The upper bound of R_all is ≤ **1 pp**.
3. The dose–response check: the excess lapse at the top of the v1 range (shadow m ∈ (1.5, 2]) has an upper bound ≤ **4 pp**. The v2 range beyond 2 has no data until it runs, and this check limits extrapolation.
4. Workload and opt-out thresholds (below) are met.

After expansion, v2 is monitored by the same rules, with a **stop-for-harm** rule: if the lower bound of R_long at any look exceeds 5 pp at nominal 95%, revert to v1. The same rule applies to v1 during the pilot, with v1 reverted to off.

**Practical thresholds (not zero).**
- **Workload.** Extra answers per participant active day, comparing treated and control cards within 90 days of assignment, scaled by the rate.
  - The user-clustered upper bound must be ≤ **+2%** of the participant's answers per active day.
  - For the 90th-percentile participant, the projected extra lapses must be ≤ 1 per month.
  - At the default 2% the prediction is about one extra forgotten card per ~850 study days for a median user.
- **Opt-out.** The monthly leave rate among enrolled users must have an upper bound ≤ **5%**. Above that, the consent text, rate default and cost explanation are reviewed before recruiting more.

These numbers are proposals derived from the model predictions above. They should be pre-registered, or changed, before the first look.

## 7. Known limitations and deviations from `e2-implementation.md`

| Design said | Built | Why / consequence |
|---|---|---|
| assigned intervals on the buttons (§5.4) | the draw happens after grading, and the buttons are unchanged | preview blinding: the grade is pre-treatment |
| E2 forced intervals for every scheduler | E2T (target retention) for RWKV-Instant | Instant's fallback interval is not its own counterfactual. Forcing it needed a hold inside Instant's eligibility |
| exploration hold in `custom_data`, enforced by Instant | no hold | small footprint; Instant may present a card earlier (non-compliance, measured) |
| bulk reschedules skip open assignments | detect-only: the converter flags `lastIvl ≠ assigned` at the observation | the guard was scheduler-internal code; ITT is unaffected, and per-protocol excludes overrides |
| salt in synced collection config | a random salt per device, in the device's store, exported with its rows | the store is per device and never synced. Each answer happens on one device, and its record is keyed by that device |
| records confirmed in the answer transaction | written as *unconfirmed* before the commit, confirmed by `reviewer_did_answer_card` | a crash between the two leaves an unconfirmed record. The converter joins it to the answer (same card, next answer after `prev_rid`, within 120 s, interval as the arm implies) or drops it and marks the row unknown |
| E1 queue insertion available | not built | needs a core next-card hook and a non-queue answer path (§2) |

- **E2T dilution.** The fork's `update_memory_state` (memory_state.rs:489/1078/1143) resets a card's own target when memory states are recomputed, for example after optimizing a preset.
  - This silently ends an E2T assignment before its observation.
  - ITT still counts it, so the effect is diluted. The pilot should report how often an observation's saved target differs from `assigned_target`.
- **Undo and re-display.** Records are keyed by (card, previous answer, mechanism), so an undone or re-displayed answer reuses its record (tested). Leaving and rejoining opens a new enrollment window.
- **Untested in a GUI session.** The two tests that need the Qt runtime were skipped on the GPU server: it has no `libfontconfig`/X libraries. My attempt to unpack those libraries into a user directory was blocked by the session's permission policy. The dialog has not been opened in a real Anki window.

## 8. Porting to FSRS Helper

FSRS Helper `31cd5ca4` (release 26.11.30) ships the campaign donation as a port of the fork's: a `campaign/` package, export to a fresh collection, a colpkg uploaded through the broker. Supporting RR01 there would take:

1. **Copy `policy.py`, `store.py` and `adapters.py` unchanged.** Hook the fallback (`reviewer_will_answer_card` + `reviewer._v3.states`, Anki ≥ 23.10), or the new hook where Anki has it. E2 only: E2T needs the fork's override field.
2. **Attach the log in `_CampaignCopy`/export.** Append the `rr01-research.sqlite` member after the colpkg is written. The converter already reads it; donor C of the fixture uses this exact format.
3. **Keep its own reschedulers off open assignments.** `disperse_siblings_when_review` (opt-in) and auto-reschedule-after-sync both rewrite intervals without a revlog row, so they should skip cards with an open treated assignment (`store.open_treated_cards()`).
4. **Use its own strings and consent version.** Add a research consent flag to its upload headers.

## 9. Verification

| Check | Result |
|---|---|
| `rslib/`, `pylib/`, `proto/` vs base `2203e04bc` | `git diff --stat` empty: the backend, models and scheduling are byte-identical |
| pylib suite | 547 passed |
| `qt/tests/test_research.py` (pylib collections, real `answer_card`) | 15 passed, 2 skipped (need Qt: the reviewer hook call order and the donation-dialog export) |
| — not enrolled | no store file created, answers identical to an unpatched answer of an identical card |
| — treated interval | revlog `ivl` = card `ivl` = assigned interval; memory state equal to an ordinary answer's; record confirmed with the revlog id |
| — control | ordinary interval; compact row |
| — Again, base < 4, SM-2 | not logged |
| — undo / re-answer | same record reused; Again after undo retracts it |
| — next answer | closes the assignment with `observed_rid` |
| — Instant | the card's own target = logged `assigned_target` (0.01 grid), interval unchanged, dynamic per-grade base used |
| — release on leaving | prior targets restored, targets changed since are kept, due dates kept |
| — export | member present only with donation consent, scoped to exported cards; package still imports |
| — fallback hook (no `reviewer_will_commit_answer`) | applied through `_v3.states`, same result |
| policy: client vs reference (`scripts/rr01_policy.py`) | answer vectors byte-identical; 20,000 random cases identical (assign, threshold, rounding) |
| ruff, mypy (module, `reviewer.py`, `donation_sharing.py`) | clean, apart from 4 pre-existing `emptycards` errors in generated hooks |
| converter fixture vs `HEAD` and vs `23d62644` | 25/25 pass each. Default outputs byte-identical; donor C (client package member: E2T, joined and dropped unconfirmed records) as expected |
| storage | §5 |

Reproduce:
- `python scripts/rr01_fixture.py --work <dir outside the repo> --base-rev 23d62644`
- in the fork: `pytest qt/tests/test_research.py` (needs Qt for the 2 GUI tests)
