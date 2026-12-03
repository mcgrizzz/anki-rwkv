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
- **One assignment for the card's next review, whatever schedules it (unified assignments, §4c; current).**
  - One multiplier m: it sets the chosen grade's stored interval (what FSRS, RWKV-Curve and every other client use), and on RWKV-Instant it also moves the target the card is scored with to threshold(target, m), in memory, until the card's next answer on any device. Instant keeps deciding when the card is eligible.
  - Earlier versions recorded interval assignments (E2) for FSRS and RWKV-Curve and target assignments (E2T) for Instant; their records keep that meaning (§4).
- **Ordinary memory events.**
  - A changed interval or target goes through ordinary answer processing. The revlog row carries the applied interval, and memory states and RWKV streams see an ordinary review.
  - The next review of the card is an ordinary answer as well.
- **Separate per-device log.**
  - The log is a SQLite file in the profile folder, `<profile>/rwkv-research/rr01.sqlite`. Review data never enters the collection or sync.
  - Synced additions: the collection's research settings (`rr01Settings`) and one small entry per research device (`rr01Device.<id>`: windows, daily heartbeat, machine fingerprint) in config, and the record itself as immutable files in the media folder (`_rr01-<device>-d<day>-<hash>.rr01` during the current week, merged into `_rr01-<device>-w<week>-<hash>.rr01` once it is over). Windows let a donation from any device mark reviews from enrolled periods as unknown instead of ordinary (§5b).
  - With the user's consent the log is attached to campaign uploads as a package member, scoped to the exported cards.
- **Composes with scheduling customization (§2b).**
  - The draw runs last, on the final interval and target after add-ons (Dynamic Desired Retention search, field and grade rules, interval bounds) and native Dynamic DR.
  - It respects interval and target bounds. For Instant cards whose target a provider rule owns, it transforms the rule's current target through a second generic extension point (`rwkv_review_will_use_target_retentions`) until the card's next answer. No add-on is imported or required, and core Anki names neither research nor any add-on.

## 2. Extension points (upstream main `7ae6c3d6` and the fork)

| Point | Upstream | Fork | Usable for |
|---|---|---|---|
| after candidate selection, before presentation | none: the v3 queue is built and popped in Rust; `card_will_show` / `reviewer_did_show_question` only observe the card | same, plus Instant's candidate refresh (Rust) | E1 needs a core hook here. Answering a card that is not at the top of the queue fails ("not at top of queue"), so insertion also needs a non-queue answer path |
| after state calculation, before commit | `reviewer_will_answer_card(ease)` runs *before* `build_answer`. An add-on can rewrite `reviewer._v3.states.<grade>` (private attribute); rslib validates only `current_state`, never `new_state` | same; `set_answer_rwkv_metadata` runs after `build_answer` | E2 without a core change (fallback). E2T needs the fork's `CardAnswer.desired_retention_override(_is_final)` |
| new generic hook | — | `reviewer_will_commit_answer(answer, reviewer, card)`, added here: 18 lines in `genhooks_gui.py`, 1 line in `reviewer.py` | E2 and E2T without private attributes |
| new generic filter (fork only) | — | `rwkv_review_will_use_target_retentions(target_retentions)` and `rwkv_scheduler.target_retentions_did_change(mw)`, added here: 18 lines in `genhooks_gui.py`, 49 in `rwkv_scheduler.py` | E2T for cards whose Instant target a provider rule owns (§2b) |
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

- **Where.** A compact section at the bottom of the data campaign's *Sharing preferences* (Support menu), all off by default and applied with the other preferences on Save:
  - one line of explanation;
  - *Take part on this device*, with *Research settings…* beside it and a status line: `Taking part · 26 randomized · 37 control · 9 pending` (or *Paused*);
  - set apart below, *Include the research record in campaign donations*, with a one-line note.
- **Consent.** Ticking *Take part* first shows a short explanation (purpose; *What changes*: the share, half to double the usual interval, reviews coming earlier or later, later ones more likely forgotten, earlier ones adding reviews; *Your data*; how to pause or leave) and *Take part* / *Cancel*. *Research details* is collapsed: eligibility, limits, RWKV-Instant behaviour, the expected effect (labelled a simulation estimate, not a measured result), experimental limitations.
- **Research settings…** puts the share (0.5–10%, default 2%) and the exclusion search first, then the same short explanation with the details collapsed (plus pausing and leaving), *Statistics…* and *Leave the study…*.
- **Terms**, the same in every place: *randomized* review (treated), *control* review, *pending* (randomization still in effect), *cancelled*, *excluded*, *completed* (next review recorded), *ended early* (closed without a review).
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

## 3b. Card-level inspection and control (local)

Everything here uses existing extension points: the Card Info rows hook, the Browser's menus and `cid:` searches, an ordinary tag, and the device's research store. No collection fields, no backend changes.

- **Card Info.** For a card with research records: a summary (randomized, control and excluded answers), then up to five randomized reviews, newest first. Each shows the date, the usual and assigned interval or target, the multiplier, the status (active, waiting, cancelled, ended) and the next review's grade and delay.
  - While the reviewer shows that card's question, Card Info shows one neutral row instead ("Shown after you answer"), so an assignment is never identified before grading.
- **Exclusions.** The tag `research::exclude` (synced with the note), plus an optional search set in *Research settings…* (per device, validated on save: any Anki search over decks, note types, fields, tags and properties).
  - Checked only for answers that are already eligible (card state, grade, base interval), **before any draw**, and identically whatever the arm would have been.
  - An excluded answer is logged as `arm = -1`: `u_select = -1`, `p_select = 0`, no multiplier draw, and `payload {"excluded": "tag"|"search"|"invalid"}`. An unparseable search excludes everything until it is fixed (fail closed).
  - Exclusions affect future eligibility only. The review itself is ordinary: same interval, revlog row, memory state, donation and training data. Earlier assignments of the card are kept and run their course.
- **Browser.** *Cards → Randomized review research*: find cards with pending randomization or any randomization (an ordinary `cid:` search), exclude or re-allow the selected notes (adds or removes the tag), and cancel pending randomization of the selected cards. Shown only on a device with a research record.
- **Cancellation.** For each selected card with an active treated assignment:
  - interval: restored to the usual interval (and due date shifted by the difference) **only** if the card still has exactly the assigned interval and due date, is in the review queue, has no later review and is not in a filtered deck. Otherwise it is left as it is (`cancel_reason = 2`);
  - Instant target: restored to the card's previous own target only if the card still holds the assigned target; a transformation of a rule-owned target simply ends;
  - the record keeps its arm, draws, `p_select` and assigned values, gains `cancel_ms` and `cancel_reason` (1 restored, 2 left), and **stays open**: the next review is still recorded as its outcome;
  - no undo entry is created for the restoration. Re-answering the opportunity (undo, then answer) clears the cancellation with the rest of the record.
- **Statistics.** *Research settings… → Statistics…*, interval and Instant randomization in separate boxes: randomized, pending, completed, cancelled, ended-early, control and excluded counts; completion among finished randomized reviews only (completed / (completed + ended early): pending and cancelled reviews still waiting are not failures); for lengthened, shortened and control reviews the *assigned* factor (assigned interval / usual; for Instant the intended factor on the reference curve; 1 for controls) beside the *actual* time to the next review / usual interval (median, 10th–90th percentile, share of Again, reviewed / total); the record size; an empty state when nothing, or no outcome, has been recorded.

## 2b. Composition with scheduling customization (Dynamic Desired Retention audit)

Audited against Dynamic Desired Retention (`JSchoreels/anki-addon-dynamic-desired-retention`) and the fork's own provider support (`aqt/rwkv_scheduler.py`). The research code names no add-on: it reads the provider interface the fork's RWKV-Instant already consults.

**Order of events for one answer (fork reviewer):**

| step | who | effect |
|---|---|---|
| question shown | `reviewer_will_compute_desired_retention` (Dynamic DR search/field rules), native Dynamic DR | the target used to compute the scheduling states |
| states ready | `reviewer_will_update_scheduling_states` (Dynamic DR grade rules; field-rule min/max interval bounds) | per-grade intervals adjusted |
| grade chosen | `reviewer_will_answer_card` (Dynamic DR: `_desired_retention_override`, `_is_final` when a grade target was applied) | final target for the answer |
| answer built | `build_answer(..., desired_retention_override)`, `set_answer_rwkv_metadata` | the answer the core would save |
| **research** | `reviewer_will_commit_answer` (RR01 re-registers last at every profile open) | E2: the chosen grade's interval; E2T: the final target |
| saved | `answer_card` → `reviewer_did_answer_card` | RR01 confirms the record with the revlog id and the saved target |

So the baseline is always the final effective interval and target, and research randomization comes after every rule. Dynamic DR's hooks all run before the answer is built, so their registration order relative to RR01 does not matter.

**Baseline.**
- **E2:** the chosen grade's `scheduled_days` in the built answer. This includes grade rules and field-rule bounds.
- **E2T:** the target the core will save, resolved in the core's own order:
  1. a final override;
  2. else native Dynamic DR's value for the grade;
  3. else the override;
  4. else `compute_memory_state(cid).desired_retention`. This is the core's own resolution: preset, search-based preset overlays, per-deck target. It replaces the earlier preset-dict fallback, which missed overlays.
- The source is logged in `payload.base_source`. Controls now log `base_target` and `max_ivl` too, so their shadow draw can be recomputed exactly.

**Bounds.**
- **Interval bounds** `[min_ivl, max_ivl]`:
  - the preset's maximum interval;
  - plus `minimum_interval` / `maximum_interval` from a loaded provider (`sys.modules["dynamic_desired_retention"].effective_desired_retention_info`, the same interface Instant uses, never imported).
  - Dynamic DR reports bounds exactly when a matched field rule defines them, which is when it applies them.
  - The multiplier range shrinks symmetrically: `a_eff = min(a_band, 1 + 180/b, max_ivl/b, b/min_ivl)`. With less than ×1.1 of room the answer is not randomized.
- **Target bounds** for E2T: [0.5, 0.99] intersected with the preset's native Dynamic DR range when it is on. The range shrinks symmetrically in time units so the saved target stays inside; with too little room the answer is not randomized.
- Logged in `payload` (`min_ivl`, `max_ivl_rule`, `target_bounds`) for both arms.

**The conflict, and the extension point that resolves it.**
- **The conflict.** For Instant, the fork resolves each candidate card's target through the provider *before* the card's own target (`_resolve_dynamic_desired_retentions_for_inputs`). A card matched by a Dynamic DR search or field rule therefore ignores a per-card target, so a saved randomized target has no effect on it. Skipping those cards (the previous build) would exclude every rule-matched card, which can be most of a deck for Dynamic DR users.
- **The extension point.** `gui_hooks.rwkv_review_will_use_target_retentions(target_retentions: dict[int, float]) -> dict[int, float]`.
  - It is called in the one function every RWKV scoring path uses to resolve targets (`_dynamic_desired_retention_targets_for_current_retentions`), *after* normal resolution: the card's own or preset target, then the provider.
  - A filter sees the final target per card and returns any it changes temporarily: for scoring only, nothing saved on the card.
  - With no filter registered, the function takes exactly its previous path (`_provider_target_retentions`, the former body, unchanged).
  - Invalid values, unknown cards and a failing filter are ignored. A failing filter falls back to the provider's targets; Anki's generated hooks also remove a filter that raises.
  - `rwkv_scheduler.target_retentions_did_change(mw)` invalidates cached inputs and scores without the full reset Dynamic DR's own `dynamic_desired_retention_did_change` does.
  - The hook names neither research nor Dynamic DR, and `rslib` is unchanged.
- **How RR01 uses it.** For an Instant card whose target a provider rule owns:
  - The baseline is the rule's target, `effective_desired_retention_info(current_desired_retention=None)`, and the draw is the usual one (the same for both arms).
  - A treated draw saves the answer unchanged. Until the card's next answer, the filter replaces whatever target is resolved for the card with `round_target(threshold(target, m), u_round)`, inside the assignment's bounds.
  - It follows rule edits: a changed rule gives a new target, which is transformed with the same m, the "temporary transformation after normal retention resolution".
  - The filter is registered only while such an assignment is open and runs last. It uses only an in-memory table under a lock, because scoring may run on a background thread.
  - At the observation the client logs the transformed target last used on this device as `obs_target`, with `obs_flags & 8`.
  - A Card Info row ("Research target retention: 86% until the next review") shows it, because Card Info's own target field shows the card's saved target.
  - Leaving or releasing closes the assignment, which removes the transformation immediately.
- **Scope of the transformation.** The filter acts where Dynamic DR's rules act: RWKV review scoring and ordering in Python. Rust paths that read the card's saved target (counts, `is:due`-style searches) see the untransformed target, exactly as they see the untransformed rule target today. Like Dynamic DR, research changes when Instant presents the card, not the counts.
- **Without the extension point** (an older fork build): rule-owned Instant cards are skipped before the draw, as before.
- **Cards with only grade rules** use the saved-target path: a grade rule acts at answer time and is the baseline. Instant later reads the card's own target, because no base rule matches.
- **A rule added later** takes over an open saved-target assignment. The observation records `obs_flags & 1`, and the converter flags it as overridden. Transformation assignments are not affected by later rule changes, since they transform whatever the rule gives.

**Persistence (Instant).** A randomized target ends at the card's next answer on any device, and nothing else persists. Every core answer path saves the normally resolved target: the fork (`apply_normal_study_state`) and upstream, including mobile (`card.desired_retention = deck/preset target`). The target can end earlier:
- a memory-state recompute (optimizing or changing a preset: `memory_state.rs:489`);
- an RWKV or FSRS reschedule;
- clearing FSRS data;
- a Dynamic DR rule edit: the add-on invalidates the fork's caches, and the new rule wins;
- a sync bringing a newer card version.

All of these are logged rather than prevented. At the observation the client records the target in force (`obs_target`) and whether a provider rule owned it. The converter sets flag 8 when it was not the assigned one, and flag 64 when the observation happened on another device (target in force unknown).

**Release (leaving the study, or deleting the log).**
- An open randomized target goes back to *normal resolution under the current rules*, not to the value saved before the assignment: the logged final/dynamic/override value when the answer carried one, otherwise `compute_memory_state` now.
- It is changed only if the card still has the assigned target, so a user's or scheduler's change since is never overwritten.
- Randomized intervals keep their due dates: those are ordinary due dates.

**Tested (pylib collections, real `answer_card`, a provider module injected into `sys.modules`):**
- research off: the provider is not even consulted;
- control and treated arms;
- provider-owned Instant cards skipped in both arms;
- field-rule floor and cap respected, and too-tight bounds skip;
- native Dynamic DR target bounds;
- a final override plus a customized interval used as the baseline;
- the next answer ends the override and records the observation;
- release under changed rules leaves changed targets alone;
- the answer filter is re-registered last;
- provider-owned Instant cards are randomized through the target filter, in both arms. Nothing is saved on the card; the transformation follows a rule edit, ends at the next answer, and is logged with the target last used. Release removes it, and the filter is registered only while needed and last;
- the core filter itself (`qt/tests/test_rwkv_target_retention_filter.py`, needs Qt): with no filter the result is identical; an identity filter changes nothing; the filter sees provider-resolved targets and runs after the provider; invalid values are ignored; a failing filter falls back; it works without a provider; invalidation does not reset.

## 4. RWKV-Instant: three approaches

| | (a) E2 forced intervals | (b) randomized selection at queue time (E1-like) | (c) randomized per-card target retention (E2T, chosen) |
|---|---|---|---|
| scientific value | timing randomized directly; for Instant, the fallback interval is not when Instant would show the card, so the "base" is not Instant's own counterfactual | the cleanest: the timing of the observation is exogenous at the moment of choice, independent of model predictions | the target, not the time, is randomized. Elapsed time shifts by the same log-uniform factor on the reference curve. The variation is in the policy, which is enough to identify how stability changes with R at review |
| model independence | yes | yes | yes for the assignment: the mapping uses a fixed reference decay (0.1) and no model output. When the card is shown still depends on Instant's predictions, as all Instant scheduling does |
| workload | neutral in expectation | adds answers (insertions) unless they replace another card | neutral in expectation (log-symmetric) |
| footprint | exploration hold in Instant eligibility, forecast and reschedule (the Rust variant) | a core next-card hook, a non-queue answer path, and pool-size logging | none beyond the shared hook: uses the fork's existing `desired_retention_override_is_final`, which saves the card's own target |
| interference with Instant | high: overrides its eligibility | medium: interleaves cards Instant did not pick | low: Instant still decides; the target is clamped to [0.5, 0.99], so its natural floor still releases a card that is likely forgotten |
| add-on portable | interval part yes | no | fork only (the override field is fork-specific) |

The mapping is R′ = (1 + m·(R0^(−1/d) − 1))^(−d), with d = 0.1 and m drawn as in E2. At R0 = 0.9: m = 0.5 → 0.936; m = 2 → 0.856.

Anki saves a card's own target to two decimals, so R′ is rounded stochastically to the 0.01 grid with the assignment's `u_round` draw. This keeps E[R′] unchanged, and the logged `assigned_target` is exactly what is saved. The base target is the final effective target (§2b).

**Realized observation time is not equivalent to E2.**
- The mapping makes the time to reach R′ exactly m times the time to reach R0 only on a curve with the reference decay. On a power curve with decay d, the realized ratio is m_eff = (R′^(−1/d) − 1) / (R0^(−1/d) − 1).
- With the reference decay first set to FSRS-6's default 0.1542:
  - steeper curves stretched the range, up to ×2.57 at R0 = 0.8, d = 0.1, m = 2;
  - so E2T could exceed the approved ×2 / +180-day cap.
- **The reference is now d = 0.1, the steepest FSRS-6 decay.** On every power curve with d ≥ 0.1, m_eff stays within [1/m, m]: checked on a grid over R0 ∈ [0.6, 0.98] and d ∈ [0.1, 0.8], and by a regression test. Flatter curves see a compressed range (accepted: the Instant range is narrower than E2's).
- **What this bound covers.** It bounds the *curve-derived* time to reach the randomized target on a power forgetting curve. It is **not** a bound on when Instant actually presents the card. RWKV's predicted retrievability is not a power curve, and presentation also depends on Instant's daily minimum, limits, ordering and when the user studies. An actual E2T observation can therefore fall outside [base/2, 2·base], and outside the +180-day cap applied to the companion interval. Actual presentation times are measured, not assumed (§6).

| R0 | d = 0.1 | d = 0.1542 | d = 0.25 | d = 0.5 | d = 0.8 |
|---|---|---|---|---|---|
| 0.80 | 0.50–2.00 (slope 1.00) | 0.58–1.67 (0.76) | 0.64–1.49 (0.61) | 0.69–1.38 (0.50) | 0.71–1.34 (0.46) |
| 0.90 | 0.50–2.00 (1.00) | 0.54–1.78 (0.85) | 0.58–1.65 (0.76) | 0.60–1.56 (0.69) | 0.61–1.52 (0.66) |
| 0.95 | 0.50–2.00 (1.00) | 0.52–1.86 (0.92) | 0.54–1.78 (0.86) | 0.55–1.72 (0.82) | 0.56–1.69 (0.81) |

(m_eff at m = 0.5 and m = 2; slope of ln m_eff on ln m.) E[ln m_eff] stays within ±0.012, so the design stays close to log-symmetric.
- **Grid.** Saved targets are on the 0.01 grid, so a base of 0.9 has 12 reachable levels and 0.95 has 8.
- **Instant's own behaviour moves the realized time further:**
  - RWKV's curves are not power curves;
  - the daily minimum, limits and ordering delay or advance presentation.
- So the pilot measures the realized distribution instead of assuming it (§6), separately from E2:
  - log(elapsed / base_ivl) by arm and by shadow m;
  - its slope on ln m (0.5–1.0 expected on power curves);
  - its spread;
  - the share of treated observations beyond 2·base_ivl or base_ivl + 180 days, compared with controls.

  Dose–response and IV analyses for Instant use the realized log elapsed, never m. For transformation assignments the realized target is `obs_target`.

**Recommendation.** Keep (c) for Instant. (b) is scientifically the best, but it is the only option that needs scattered core changes (queue, answer path, counts). Revisit it only if E2T's dilution (§7) turns out large.

## 4c. Unified assignments (current: E2 v3, E2S/E2L/E2R v2)

Why: a target assignment acts only while the card is presented by Instant, an interval assignment only while it is presented by due date. A collection studied on several devices (a desktop with Instant, a phone without) or whose preset changes mixes the two, and the scheduler at the next review is not known when the draw is made. The draw therefore belongs to the card's next review, not to a scheduler.

- **Draw.** As E2 v1 / E2S / E2L / E2R v1 (same streams, ranges, bands, caps and rounding), so the timing distribution of the stored interval is unchanged. One record per eligible answer, mech 2, never a second one for the target.
- **Applied.** The chosen grade's stored interval becomes `assigned_ivl` (ordinary answer processing). Under Instant, while the assignment is open and not cancelled, `rwkv_review_will_use_target_retentions` replaces the target Instant resolves for the card (its own, or a Dynamic DR rule's, as at scoring time) with `unified_target(target, m, u_round, lo, hi)`: threshold on the reference curve (decay 0.1), rounded to the 0.01 grid with the assignment's draw, inside [0.5, 0.99] ∩ the preset's Dynamic DR range; a target already outside is left. Unlike E2T, m is not narrowed to keep the target inside: `m` is the intended factor, `assigned_ivl` and `assigned_target` what was applied.
- **Recorded.** `base_target` (the target the card would be scored with, at the answer) and `assigned_target` when the device ran Instant with the filter (payload `apply: filter`, `base_source`); `scheduler` at the answer; at the observation `obs_target` (target last used) and `obs_flags` 16 (presented by Instant) or 32 (presented by due date), with 8 when the filter was used, and 64 when the target Instant resolved for the card without the change (last scoring on the observing device) differed from `base_target`: a Dynamic DR rule or the preset's target changed while the assignment was pending. The change follows the target in force (intended: the factor is the treatment, not a fixed target), so 64 separates rule changes from the research change in analysis; unset when that device never scored the card.
- **Selection, not display.** The filtered targets are the ones sent with the queue scores; RWKV-Instant's queue (Rust) holds back a card whose predicted retrievability is above its target and orders by retrievability / target. A client test sends the resolved targets to the real queue: a card predicted between its usual and its research target is offered (raised target) or held back (lowered) exactly as the research target says, while an unassigned card at the same retrievability follows the usual target.
- **Lookup cost.** Open treated assignments and unconfirmed answers have partial indexes (`assignments_open`, `assignments_unconfirmed`), so the reload after each answer reads only open rows. Synthetic 10-year record (1.21M rows): 108 ms → 14 ms per answer; the target filter itself is a dictionary lookup per scored card. Other devices' open assignments are found by reading their synced records once per sync (cost grows with their record, off the answer and scoring path).
- **Lifetime.** Nothing is saved on the card, so nothing can outlive the assignment: the next answer on any device ends it (closed from the synced revlog elsewhere), as does cancelling, leaving with release, or deleting the record.
- **Other devices.** A device running Instant applies other devices' open unified assignments from their synced records (read at profile open and after a sync), skipping cards answered since; it never draws again for them. When it answers such a card, it notes (device, seq, observing answer, target in force, flags) in its own synced records (`peer_obs`); the assignment's device adds the note to its record when it closes it from the revlog (once). Without the note (a device without research support) the presenting scheduler is unknown: converter flag bit 6.
- **Degradation.** Without the filter (older build) only the interval moves, identically in both arms (decided before the draw); without RWKV metadata the record lacks the target fields; without peer records a device simply does not apply the target change.
- **Detection fix.** The fork's deck options save RWKV switches nested (`jschoreels.rwkv`, also inside `other`), which the research module read only at top level until this version: Instant presets were labelled FSRS and got E2 v1 interval assignments, which Instant ignores. On first open each store relabels its earlier records (earlier policy versions only; unified ones were always read correctly) whose card's preset uses RWKV now. A card's current preset need not be the one it had then, so the label is an inference and is marked as one: payload `recorded_scheduler` (the original), `scheduler_source: current_preset`, `preset_changed_since` (the preset was saved after the record). Reasonable for the known test records; analyses can drop inferred labels (converter bit 11). The converter keeps two separate facts for observations of such treated interval assignments under Instant: bit 9, the Instant intervention was not applied (target never changed; rr_status 0, rr_class 6), and bit 10, the stored (fallback) interval was actually changed and still held at the observation. Measured on the first participant's log: 100 of 113 records relabelled (2 treated), 13 left in an FSRS preset.

## 5. Storage, sync and donation overhead (measured)

Every opportunity is logged: treated and control, completed or not. Controls are compact; they hold only what the revlog cannot supply.

| row | store (vacuumed) | donation member (deflated) |
|---|---|---|
| control (interval schedulers) | 119.0 B | 45.1 B |
| control (Instant: also base target and its source) | 175.3 B | 50.7 B |
| treated interval (closed) | 165.7 B | 84.9 B |
| treated target (closed: saved and observed target) | 228.4 B | 89.7 B |

Measured on 20,000 synthetic rows per type with the final schema; the earlier figures were 112.6 / 170.0 / 181.0 B.

- **Median participant:** about 2k opportunities a year, almost all controls. That is ≈ 0.24 MB a year on disk (≈ 0.35 MB on Instant) and ≈ 0.09–0.10 MB a year in donations.
- **90th percentile:** about 32k opportunities a year. That is ≈ 3.8 MB a year on disk (≈ 5.7 MB on Instant) and ≈ 1.5–1.7 MB a year in donations.
- **Media and sync growth (synced record, `synced.py`, format 4):** about 12 bytes per record, measured with the client encoder on a real year of review history (121k eligible answers, 333 a day): 1.4 MB a year at that volume, about 0.8 MB at 200 a day. Card ids are left out when the answer's revlog entry names the card (readers look them up); previous-answer ids stay explicit (another device's earlier answer can arrive after a device publishes); windows store policy, version and rate, the rest coming from the client's table of policy definitions. Day files for the current week, merged weekly: about 4.7 MB of uploads a year at that volume (15 MB with weekly files). The local working log keeps the full history at about 130 bytes per record. Donation packages are unchanged: full rows (every draw) and full window parameters. Config: one settings value and one entry per device, a few hundred bytes each, changing at most daily. Coverage is one entry per study day. Opportunity counts come from `e2-implementation.md` §5.

## 5b. Cross-device studying and donation completeness

The working log is per device. Its synced copy is immutable media files (`synced.py`): one file per device and day for the current week, merged into one per week once it is over, each with its period's records (rows created or updated in it), covered days, salt and windows; a changed period gets a new file (content-hash name) and the old one is removed. Settings and windows are in collection config, repaired by every research device because config syncs as a whole snapshot (tested: another device or a stale client deleted keys written elsewhere). Investigation and observed media-sync behaviour: `rr01-sync-storage.md` (client repo docs). Every case below was checked against the code paths; the cases marked *tested* have tests.

| situation | what happens | data consequence |
|---|---|---|
| assignment made on desktop A, card reviewed on desktop B (research on or off) or on mobile | B saves an ordinary answer, and its normally resolved target replaces a randomized one. When A next opens the profile (or the dialog, or donates), `reconcile` finds the next graded revlog row after the assignment and closes it: `observed_rid`, `obs_flags = 4`. *Tested.* | the observation is known. For E2T the target in force there is unknown: B (if not running Instant) and mobile show cards by due date. The converter sets flag 64, so per-protocol E2T analyses exclude it and ITT keeps it |
| record written but the answer never saved (crash), or the answer undone and never redone | `reconcile` confirms it from the revlog (same card, next answer, within 120 s, interval as the arm implies) or retracts it. *Tested.* | no record stays unconfirmed; ambiguous rows are unknown |
| card deleted | closed with `end_reason 5` at reconcile. *Tested.* | missing outcome, counted |
| reviews on another device during this device's window | another device without research records nothing, and its rows have no coverage | rows in the windows of any enrolled device without coverage for that day stay **unknown**, never ordinary. Mobile-only study days inside a window are therefore lost as "ordinary" data (conservative) |
| two enrolled devices | each writes its own files; media sync brings both to every device | with the donating device's consent, a donation from either device carries both devices' records, salts and coverage for the exported cards; without it, both devices' windows only. *Tested* (client export with peers; converter fixture donor A has two logged devices, donor D a windows-only device) |
| two devices write between syncs; a stale client syncs last; a device with media sync off; deletion | per-file merge keeps both devices' files; the stale client changes nothing; the media-off device sees windows without records (its donations: unknown); deletion removes every device's files and writes a permanent marker file `_rr01-deleted-<time>-<device>.rr01` (also `deleted_ms` in the settings, for devices without media sync); the others delete their logs on seeing either (the marker arrives with the media even when an older config snapshot dropped the settings value), and files written before it are ignored and removed | *tested* against a local sync server with four clients |
| a record file is missing (media off, incomplete, lost) | the week's covered days are in the same file, so those days are uncovered | reviews there are unknown to research, never ordinary; still ordinary training data. *Tested* |
| profile folder copied to another machine | the store's machine fingerprint differs: it is set aside and the copy becomes a new device | no two machines write under one device id (same-name media files: first sync wins). *Tested* |
| reinstall that lost the profile folder / a device that is gone | a new store on the same machine and folder retires the old device; otherwise its open windows end 30 days after its last heartbeat (exports) | participation recovers without manual action. *Tested* |
| the local log is lost or older than the synced copy (restored profile folder) | before writing, the device's files are merged back into the local log (missing rows, newer versions, windows, coverage); its files never shrink | *tested* |
| a participant who consented to the local-only record | asked once to consent to the synced record; nothing is written to media or settings until then; declining pauses | — |
| donating from a device that never enrolled, or with the log withheld | the package gets a windows-only member: devices and windows, no assignments, no salt | the converter cannot mistake randomized reviews for ordinary ones. *Tested* |
| an older and a newer snapshot disagree on a window | windows merge by (start, policy, version); a closed copy wins | *tested* (fixture donor D) |
| paused device answers a card with an open assignment | closed locally with the observed target (the commit hook still records the observation; nothing new is randomized) | *tested* |

| a full sync replaces the collection | media is untouched by a collection full sync (tested); settings and device entries are written back by every research device after each sync | the windows are present whenever the rows are |

**Incomplete metadata fails safe.** A review is confirmed ordinary only if every listed device whose window contains it reports coverage of its study day, and the same holds for the card's previous answer, which set the review's timing. The second condition is new: before it, a review after a closed window (leaving, deletion, a device timing out), timed by an answer on an uncovered day inside the window, was read as ordinary. Anything incomplete makes rows unknown, never ordinary (converter, checked by the fixture):
- unreadable, empty or non-list windows: the device counts as enrolled at all times;
- a window with unreadable bounds: open-ended;
- a device known only from its records or its coverage, without windows: enrolled at all times;
- no device listed at all: nothing is confirmed;
- the same window in several snapshots: merged by (start, policy, version), and a closed copy wins in either order. Windows from different files and devices are unioned.

**Coverage.** A study day counts as covered when this device answered any card while taking part, or opened the profile while taking part. Previously only opportunities counted, which marked days unknown more often than needed.

## 5c. Populations: reviews, newly learned and relearned cards

Three opt-ins, each with its own rate (default 2%) and windows, decided by the card's state before the answer, so they never overlap:
- **Review passes:** E2/E2T at b ≥ 4, unchanged; E2S/E2ST at b = 1–3, in the same opt-in.
- **Graduation of a new or learning card:** E2L/E2LT, any b.
- **Graduation from relearning:** E2R/E2RT, any b. min_ivl includes the deck's minimum lapse interval, logged as payload `min_ivl`.

Learning and relearning are off by default. The new policies (`floor_cut`) cut the multiplier's range only at the minimum interval, because a symmetric range is empty at b = 1:

| b | Assigned interval distribution |
|---|---|
| 1 | {1, 2} days, ½ each |
| 2 | {1: .25, 2: .40, 3: .25, 4: .10} |
| 3 | 1–6 days; 1 day with probability .043, outside [½, 2]·b, as E2 at b = 5 |

E[log t/b] = 0 for b ≥ 2. Exact P(t | b) comes from `interval_distribution(params, b, max_ivl, min_ivl)`. The reference implementation (`rr01_policy.py`: `SHORT_POLICIES`, `SHORT_TARGET_POLICIES`, `m_range`, `target_m_range`) writes `--short-vectors`, and the client reproduces all 114. Converter labels don't depend on policy names. The coverage analyses behind this are `learning-coverage/results.md` and, for same-day steps (recommendation: not yet), `sameday-coverage/results.md`.

## 6. Pilot analysis plan

**Recruitment.**
- Target: 100 users for 12 weeks. This is a precision target, not a release gate.
- The policy stays E2 v1 / E2T v1 ([0.5, 2]) until the expansion criteria below are met. Expansion is a reviewed code change; nothing widens on elapsed time.

**Strata.** Interval exploration (E2: FSRS, RWKV-Curve) and Instant (E2T) are analysed and decided **separately**: same estimands, separate looks, separate thresholds. The realized timing of E2T differs from E2 (§4), and the curve-derived bound does not bound Instant's presentation times. Instant users are expected to be a minority. Until the Instant stratum has ≥ 50 users with an observed lengthened assignment, it is monitored for harm only, with no expansion.
- The Instant stratum also reports realized timing as its own safety quantity: the share of treated observations later than 2·base_ivl or base_ivl + 180 days, against controls. An excess is reviewed before any Instant expansion.
- Provider-owned (transformation) and saved-target assignments are reported separately as a sensitivity analysis.

**Estimands.** Per opportunity, intention-to-treat by arm.
- **Lapse at observation:** an Again at the card's next answer.
- **Risk across all assignments:** R_all = P(lapse | treated) − P(lapse | control).
- **Risk among lengthened assignments:** R_long, the same comparison restricted to opportunities whose *shadow* multiplier is above 1.
  - The shadow multiplier is recomputed from the exported salt for both arms, so the subset is defined before treatment and stays randomized.
  - The shortened half is analysed the same way, as a benefit check.
- **Model-predicted values on the reference curve at DR 0.9:**
  - R_long ≈ +2.6 pp, R_short ≈ −2.1 pp, R_all ≈ +0.2 pp;
  - under the [0.25, 4] expansion, R_long ≈ +5.6 pp.

**Cancellations and exclusions.**
- A manual cancellation is noncompliance, not attrition. ITT keeps the cancelled assignment in its arm with its outcome (the next review is still observed). Per-protocol and compliance analyses treat it as interrupted (`rr_flags` bit 4, `rr_class` 4).
- Cancellation can only happen to treated assignments, and it may be informative (a user cancels changes that look wrong). The cancellation rate is reported by mechanism and by lengthened versus shortened shadow multiplier, and the risk estimates are reported with and without the cancelled observations (sensitivity). They are never dropped silently or relabelled as controls.
- Excluded opportunities (`arm = -1`) were removed before randomization, identically for both arms, so they do not bias the comparison. They are counted (eligibility drift over time is reported), and their next reviews are ordinary timing (`rr_class` 5).

**Censoring: follow-up defined at assignment.**
- The converter derives, for every opportunity, a horizon fixed at assignment and identical for both arms: `horizon_days = ceil(a_eff × base_ivl) + max(7, 25%)`.
  - a_eff is the longest the arm could assign; it is recomputed from the policy and logged context for controls.
  - For E2T, base_ivl is the companion interval, which bounds the realized time (§4).
- `follow_up` per opportunity:
  - 1: observed within the horizon;
  - 2: observed after it;
  - 0: missing, meaning the horizon ended before the user's last data without an observation (card deleted or suspended, user stopped, assignment released);
  - −1: horizon not reached by the end of the data (administratively censored).
- At a look the cohort is every opportunity with `follow_up ≥ 0`. Membership depends only on assignment-time quantities, never on the arm or the outcome.
- Analyses never condition on "observed" alone. Missing outcomes stay in the cohort.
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
  - E2T: the target in force at the observation was not the assigned one (memory-state recompute, reschedule, a Dynamic DR rule taking over: flag 8), or is unknown because the card was reviewed on another device or mobile (flag 64);
  - the deck's scheduler changed between assignment and observation (flag 128).
- Bulk reschedules are accepted, not prevented. Their frequency is reported by arm as a non-compliance rate.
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

**Expansion criteria: v1 → v2.** v2 is [0.25, 4] for base ≤ 90 days and is introduced only by a code change. Decided per stratum. All of the following must hold at a look:
1. The upper confidence bound of R_long (spending-adjusted) is ≤ **5 pp**. That is 2× the predicted +2.6 pp, and about the predicted R_long of v2 itself.
2. The upper bound of R_all is ≤ **1 pp**.
3. The dose–response check: the excess lapse at the top of the v1 range (shadow m ∈ (1.5, 2]) has an upper bound ≤ **4 pp**.
4. **Projected v2 risk** (a model-based projection, reported separately from the observed v1 risk in items 1–3).
   - Fit the v1 dose–response of excess lapse on ln m over the lengthened half. Use a log-linear model, plus a quadratic term as a sensitivity check.
   - Project R_long of v2: m log-uniform on (1, 4] for base ≤ 90 days, (1, 2] above, weighted by v1's base distribution.
   - The projection's upper bound (cluster bootstrap, including the model uncertainty of extrapolating beyond m = 2) must be ≤ **8 pp**: 1.4× the model-predicted +5.6 pp. **This limit is retained as set.** It is not relaxed to make expansion reachable with the planned sample.
   - **It is the binding criterion.** Under linearity in ln m the v2 lengthened half has twice v1's mean dose. If the true v1 R_long is the predicted +2.6 pp, the projected upper bound is about 10.2 pp at the planned precision (SE 1.27 pp). Reaching 8 pp needs SE ≈ 0.66 pp: about 3.7× the information, or ~3,700 observed lengthened assignments per stratum.
   - **Consequence.** The planned 100 users × 12 weeks is a first look, not a decision point for expansion. Unless the observed v1 risk is well below prediction, the study continues on v1 and collects more data: more participants or a longer period, never a higher rate than consented. Expansion is considered only once the criterion is met.
   - The information-based look schedule extends to the larger target. Additional looks need recomputed spending boundaries, pre-registered before the first look.
5. Workload and opt-out thresholds (below) are met.

After expansion, v2 is monitored by the same rules, with a **stop-for-harm** rule: if the lower bound of R_long at any look exceeds 5 pp at nominal 95%, revert to v1. The same rule applies to v1 during the pilot, with v1 reverted to off.

**Practical thresholds (not zero).**
- **Workload.** Extra answers per participant active day, comparing treated and control cards within 90 days of assignment, scaled by the rate.
  - The user-clustered upper bound must be ≤ **+2%** of the participant's answers per active day.
  - For the 90th-percentile participant, the projected extra lapses must be ≤ 1 per month.
  - At the default 2% the prediction is about one extra forgotten card per ~850 study days for a median user.
- **Opt-out.** The monthly leave rate among enrolled users must have an upper bound ≤ **5%**. Above that, the consent text, rate default and cost explanation are reviewed before recruiting more.

**Projected versus observed risk.** Every report states the two separately.
- *Observed* risk is the randomized estimate for the policy that actually ran (v1), with its confidence bounds.
- *Projected* risk is a model-based extrapolation to a policy that has not run (v2). It is labelled as such, carries its model uncertainty, and is never presented as an observed outcome.
- The forgetting estimates shown to users (the dialog's "one extra forgotten card every 800–1,000 study days") are simulation-derived and are described to users that way.

These numbers are proposals derived from the model predictions above. They should be pre-registered before the first look; the safety limits may be tightened then, not relaxed to fit the sample.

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
| E2T reference decay 0.1542 | 0.1 (steepest FSRS-6 decay) | keeps the curve-derived timing inside the approved range on every FSRS-6-shaped curve (§4). Actual Instant presentation times are not bounded by this and are measured |
| no Instant-specific core change | one generic filter on RWKV target resolution | needed so rule-matched Dynamic DR cards can take part; unchanged behaviour without a filter |
| salt and log fully per device | log per device, synced as media files; settings and windows in the synced config (`rr01Settings`, `rr01Device.<id>`) | without the windows, a donation from a device without the log would present randomized reviews as ordinary |

- **E2T dilution.** Several things end an E2T assignment before its observation:
  - the fork's `update_memory_state` (memory_state.rs:489/1078/1143) resets a card's own target when memory states are recomputed, for example after optimizing a preset;
  - reschedules, and a Dynamic DR rule added later;
  - a review on mobile or on another device without Instant.

  These are now measured, not silent: `obs_target` and flags 8 and 64. ITT counts them, so the effect is diluted.
- **Dynamic DR rule-matched cards on Instant** are randomized through the target filter (§2b), which needs the fork's new extension point. Counts and searches computed in Rust do not see the transformed target, as they do not see Dynamic DR's rule targets.
- **Exclusion searches are per device and not exported.** Only their effect is: excluded opportunities are logged with the reason. The tag syncs with the note.
- **Card Info and the Browser menu are fork-only** (the Card Info rows hook). The store, exclusions and cancellation are plain Python over public collection APIs and port to an add-on; an add-on would show the history in its own dialog.
- **Mobile-only study days inside an enrollment window are unknown.** The data are conservative, not wrong.
- **Undo and re-display.** Records are keyed by (card, previous answer, mechanism), so an undone or re-displayed answer reuses its record (tested). Leaving and rejoining opens a new enrollment window.
- **Untested in a GUI session.** The tests that need the Qt runtime were skipped on the GPU server: the two in `test_research.py`, and `test_rwkv_target_retention_filter.py`. The server has no `libfontconfig`/X libraries, and unpacking them into a user directory was blocked by the session's permission policy. The dialog has not been opened in a real Anki window; desktop verification on Windows is pending.

## 8. Porting to FSRS Helper

FSRS Helper `31cd5ca4` (release 26.11.30) ships the campaign donation as a port of the fork's: a `campaign/` package, export to a fresh collection, a colpkg uploaded through the broker. Supporting RR01 there would take:

1. **Copy `policy.py`, `store.py` and `adapters.py` unchanged.** Hook the fallback (`reviewer_will_answer_card` + `reviewer._v3.states`, Anki ≥ 23.10), or the new hook where Anki has it. E2 only: E2T needs the fork's override field, and the target filter is fork-only. The provider lookup is by module name, so Dynamic DR's interval bounds are respected there too. The registry and reconcile code use only `col.get_config`/`set_config` and the revlog.
2. **Attach the log in `_CampaignCopy`/export.** Append the `rr01-research.sqlite` member after the colpkg is written. The converter already reads it; donor C of the fixture uses this exact format.
3. **Keep its own reschedulers off open assignments.** `disperse_siblings_when_review` (opt-in) and auto-reschedule-after-sync both rewrite intervals without a revlog row, so they should skip cards with an open treated assignment (`store.open_treated_cards()`).
4. **Use its own strings and consent version.** Add a research consent flag to its upload headers.

## 9. Verification

| Check | Result |
|---|---|
| `rslib/`, `pylib/`, `proto/` vs base `2203e04bc` | `git diff --stat` empty: the backend, models and scheduling are byte-identical |
| `qt/tests/test_research.py` (pylib collections, real `answer_card`) | 35 passed, 3 skipped with `test_rwkv_target_retention_filter.py` (the skips need Qt: the reviewer hook call order, the donation-dialog export, and the core target-filter tests) |
| — not enrolled | no store file created, answers identical to an unpatched answer of an identical card; a provider is not consulted |
| — treated interval | revlog `ivl` = card `ivl` = Card Info interval = assigned; due date matches; memory state equal to an ordinary answer's |
| — control | ordinary interval; compact row with `max_ivl` and `base_target` |
| — Again, base < 4, SM-2 | not logged |
| — undo / re-answer | same record reused; Again after undo retracts it |
| — Instant | card target = Card Info target = logged `assigned_target`; interval unchanged; baseline from final override, native dynamic per grade, or the core's resolution |
| — Dynamic DR provider | rule-owned Instant cards skipped in both arms; field-rule min/max respected, too-tight bounds skip; native DDR target bounds respected |
| — next answer / paused | override ends at the next answer; observation target and provider ownership recorded, also while paused |
| — other device | reconcile closes from the synced revlog (flag 4), confirms or retracts unconfirmed records, closes deleted cards |
| — leaving | applies to every device (settings are the collection's); targets return to the current rules' value; targets changed since are kept; due dates kept; deleting releases first, removes every device's record files, and each other device deletes its log; windows stay, closed |
| — export | with consent: every device's synced records for the exported cards. Without: every device's windows only (gone devices' open windows end 30 days after their heartbeat). No enrolled device: no member. Deck exports never include the record files. Package still imports |
| — filter order | answer filter re-registered last on profile open; target filter registered only while a transformation is open, and last |
| — provider-owned Instant cards | transformed through the target filter in both arms (control logged, treated transformed); follows rule edits; nothing saved on the card; ends at the next answer; released on leaving |
| — exclusions (§3b) | tag, search and unparseable search log `arm -1` with no draw, identically at q = 1 and q = 1e-12; answer unchanged; an earlier active assignment of a later-excluded card runs its course |
| — cancellation (§3b) | unchanged interval restored (ivl and due); after Set Due Date left as is (reason 2); Instant target restored; transformation ended; record keeps arm/m/p_select and stays open, the next review is its outcome; nothing left to cancel twice |
| — Card Info / Browser / statistics | history rows with usual → assigned values; one neutral row while the question is shown; Browser finds active and all changed cards; exclusion search validated before saving; statistics dialog renders. 111 tests in the four research/sharing/donation files; 3803 passed, 6 skipped in the fork's RWKV, Dynamic DR, research, Card Info, Browser and donation subset (Windows) |
| — fallback hook (no `reviewer_will_commit_answer`) | applied through `_v3.states`, same result |
| policy: client vs reference | E2 answer vectors unchanged byte for byte; E2T vectors (24 cases, bounds, interval floors) identical; realized timing bound test |
| ruff, mypy (module, `reviewer.py`, `donation_sharing.py`) | clean, apart from 4 pre-existing `emptycards` errors in generated hooks |
| converter fixture vs `HEAD` and vs `23d62644` | 50/50 pass each. Donor D also covers an excluded opportunity (role 6, no draw, no follow-up, next review class 5), a cancelled and restored assignment (flag 16, class 4, arm/m/p_select kept), and an observation that is also the next control opportunity (status 2, class 3). Default outputs byte-identical (sha256). Donor D: registry-only device unknown, window merge, E2T flags 8/64, transformation observations, follow-up 1/2/0/−1. Metadata checks: unreadable or empty windows, a device known only from records or coverage, an uncovered day, no listed device, and merges in either order all yield unknown, never confirmed ordinary |
| storage | §5 (the per-record columns added since are a few bytes for controls) |

Reproduce:
- `python scripts/rr01_fixture.py --work <dir outside the repo> --base-rev 23d62644`
- in the fork: `pytest qt/tests/test_research.py` (needs Qt for the 2 GUI tests)
