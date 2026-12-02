# RR01: opt-in randomized research reviews, research and implementation design

Status: **proposal for review, revised by `design-v2.md` (2026-12-01), which wins where they differ.** Nothing in production scheduling, persistent schema or donation protocol has been changed.
Author: mcgrizzz (fork of JSchoreels/anki-rwkv), with an AI agent (Claude). Written 2026-12-01.
This work is independent of EX01–EX03 and used no GPU. The analysis ran at nice 19 on CPU, from existing EX01 dumps.

Sources read:
- `JSchoreels/anki` main @ `2203e04bc` (the client fork, "client" below)
- `JSchoreels/anki-rwkv` `upstream/main` @ `23d62644` ("repo" below)
- `JSchoreels/srs-benchmark` @ `5c34c65`
- `JSchoreels/fsrs-rs` @ `4d829b6`
- `JSchoreels/Anki-Android` @ `158f4c96`

Clones are under `/mnt/bulk/ML/anki-rwkv-work/refs/`. **[V]** means verified in code or data. **[I]** means inference.

---

## 0. Summary

1. **Early insertion buys exogeneity and an evaluation cohort, not new coverage.** Uniform insertion of not-yet-due cards (simulated on 723 users) lands at a mean FSRS-6 R of 0.969, 76% of it above 0.95. That is mostly in the best-covered region of the existing data: t/S < 0.25 already holds 25% of all graduated interday reviews.
   - Each such observation carries about half the Fisher information about log-stability of an ordinary review (0.023 vs 0.046).
   - What it adds is within-user variation that is random rather than policy-driven, with a known propensity. That identifies what an early review does to memory (stability gain at high R). It also gives a scheduler-independent evaluation set.
2. **The thinnest coverage and the largest RWKV miscalibration are on the late side.** Mature cards reviewed well past their stability are the problem area: RWKV Small over-predicts recall by +1.1 to +5.4 pp at t/S > 2 for S > 30 d. Those cells hold only 0.08–0.7% of reviews, and as few as 18–199 of 723 users contribute.
   - Early insertion cannot reach that region. Only randomized *later* intervals can (Phase 3, a separate intervention with forgetting-risk limits).
3. **Recommended Phase 1 policy:**
   - Probability-based insertion, p = 2% per ordinary review answered, cap 10 per day.
   - Uniform, model-independent selection over eligible home-deck graduated review cards that are not yet due.
   - FSRS and RWKV-Curve presets only. SM-2 is excluded because the client gives early home-deck reviews full on-time credit. RWKV-Instant waits for Phase 1b.
   - Simulated load: median 1.6 inserts per user-day, 90th percentile 7.1, mean 2.6. The cap binds on 5.3% of user-days.
4. **Keep the review a normal review.** It keeps `revlog.type = 1`, and the scheduler and models process it exactly like an ordinary review.
   - The research metadata lives in a separate synced store keyed by revlog id.
   - **A new review type is unsafe.** Five client consumers and the dataset converter turn an unknown type into "Learning", which truncates the card's history [V].
5. **The donation pipeline drops anything it isn't told to keep, so plumbing comes first.** The client builds a minimal `.colpkg` that strips custom data and side tables. The converter reads only `id, cid, ease, time, type, factor`. Training sample construction *asserts* on unknown columns [V].
   - Proposal: copy research metadata into the campaign package explicitly. The converter emits a versioned sidecar `research/user_id=N/` keyed by `review_th`. Training and scoring join it as masks or label sets, never as a revlog column.
   - Separately, `ivl`/`lastIvl` already reach the server inside every donation and are thrown away. Keeping them, in a `schedule/` sidecar, gives scheduled-vs-actual intervals for all donated history at no client cost.
6. **The pilot measures evaluation and feasibility; it cannot show a training gain.** About 30–50 users for 8–12 weeks gives roughly 5–10k research reviews. That is enough for calibration on a randomized cohort (±0.4 pp per R bin of 2k reviews at R ≈ 0.97) and for every safety and integrity check.
   - It is about 4 orders of magnitude too small to measure a training gain against 700M ordinary reviews. That needs a larger cohort and is a Phase 2 decision.

---

## 1. Existing dataset: coverage, calibration and natural exploration

### 1.1 Method

- **Users:** the 723 users of the 732 evaluation set (`artifacts/ex/ex01/eval-users-732-fit.json`). These are validation users of the 8k split with id < 5000, unseen by the release models.
- **Data:** 42.8M revlog rows. 22.2M of them are graduated interday reviews (state 2, elapsed ≥ 1 day). RWKV predictions exist for 18.75M of those (benchmark rows).
- **FSRS-6:**
  - Per-user parameters come from srs-benchmark `result/FSRS-6-short.jsonl`.
  - Each card is replayed with the benchmark's FSRS-6 short-term rules, re-implemented in numpy.
  - Sanity check: replay LogLoss is within about 0.02 of the benchmark row for spot-checked users. The parameters are fitted on the same users, so FSRS has a mild in-sample advantage here.
- **RWKV:**
  - Release Small (SM118, w8+s8, show-time inputs): curve-head `p_ahead` and curve parameters from the EX01 dumps (`dumps/ex01/small-screen732`).
  - To evaluate at another elapsed time, the dumped curve is re-evaluated with `wt/ex01/scripts/ex01_curve.py:curve_logit`.
- **t/S:** elapsed days divided by FSRS-6 stability before the review. t/S = 1 is where FSRS predicts R = 0.9. It describes where a review sits on the forgetting curve; it is **not** the user's scheduled interval. The 10k dataset has no scheduled interval (§1.5).
- **Scripts:** `scripts/rr01_coverage.py` and `scripts/rr01_report.py`. Full tables are in `artifacts/ex/rr01/coverage-report.md`; per-review arrays stay on local disk.

### 1.2 Coverage

| t/S | share of reviews | users | recall | FSRS-6 LL | RWKV LL |
|---|---|---|---|---|---|
| < 0.25 | 24.9% | 706 | 0.981 | 0.093 | 0.083 |
| 0.25–0.5 | 16.1% | 714 | 0.955 | 0.182 | 0.170 |
| 0.5–0.8 | 12.0% | 718 | 0.930 | 0.255 | 0.242 |
| 0.8–1.25 | 11.1% | 718 | 0.901 | 0.323 | 0.308 |
| 1.25–2 | 10.1% | 717 | 0.864 | 0.399 | 0.381 |
| 2–4 | 10.7% | 716 | 0.807 | 0.492 | 0.470 |
| > 4 | 15.1% | 709 | 0.625 | 0.617 | 0.596 |

Pooled over users, the data spans the whole curve:
- 15.6% of reviews have FSRS R > 0.98.
- 9.4% have R < 0.7, and 2.7% have R < 0.5.

That breadth comes mostly from **differences between users and between maturity levels**, not from variation within one user and card:
- The per-user median t/S runs from 0.12 (10th percentile) to 4.5 (90th).
- The median user has only 6.7% of reviews below R = 0.7. The 10th-percentile user has 0.09%.

The coverage grid below (share of reviews in %, with users contributing in brackets) shows the structure:

| maturity (S before) | < 0.25 | 0.25–0.5 | 0.5–0.8 | 0.8–1.25 | 1.25–2 | 2–4 | > 4 |
|---|---|---|---|---|---|---|---|
| S < 1 d | 0 (0) | 0 (0) | 0 (0) | 0.70 | 1.36 | 2.72 | 9.21 |
| 1–7 d | 1.13 | 2.94 | 3.70 | 4.17 | 4.54 | 4.99 | 3.99 |
| 7–30 d | 4.85 | 5.71 | 4.39 | 3.66 | 2.71 | 2.00 | 1.46 |
| 30–90 d | 6.78 | 3.65 | 2.21 | 1.52 | 0.95 | 0.72 | 0.38 (449) |
| 90–365 d | 6.67 | 2.66 | 1.36 | 0.87 | 0.46 | 0.29 (324) | 0.08 (199) |
| > 365 d | 5.48 | 1.11 | 0.35 | 0.15 (183) | 0.06 (126) | 0.01 (60) | 0.00 (18) |

- **Underrepresented:**
  1. Mature cards reviewed late: S > 90 d at t/S > 1.25 is 0.9% of reviews in total, and support drops to 18–126 users.
  2. Young cards reviewed early: S < 1 d at t/S < 0.8 is empty, because of the 1-day interday minimum.
- **Over-represented:** mature cards reviewed early. 18.9% of all reviews are cards with S > 30 d at t/S < 0.25. These are probably conservative SM-2 and low-DR schedules [I].

### 1.3 Calibration (mean prediction minus observed recall, cells with ≥ 200 benchmark rows; full table in the report)

- **RWKV Small** is within ±1 pp in every cell with t/S ≤ 2. It slightly **under**-predicts there, typically −0.2 to −0.8 pp.
- RWKV **over**-predicts in the late region:

  | maturity | t/S 2–4 | t/S > 4 |
  |---|---|---|
  | 1–7 d | +0.3 pp | +2.0 pp |
  | 7–30 d | +0.7 pp | +2.3 pp |
  | 30–90 d | +1.1 pp | +1.3 pp |
  | 90–365 d | +1.3 pp | **+5.4 pp** (n = 17.7k) |

- **FSRS-6** over-predicts early reviews of young cards: +2.6 pp (S < 1 d, t/S 0.8–1.25) and +1.7 pp (1–7 d, t/S < 0.25). It under-predicts mature cards reviewed late: −3.8 pp (> 365 d, t/S 2–4, n = 2.8k).
- By previous grade, RWKV is well calibrated. By user history length, both models are within about 1 pp everywhere except < 1k reviews, where there are too few benchmark rows.

### 1.4 FSRS vs RWKV disagreement

- Median |logit difference| is 0.49; the 90th percentile is 1.45.
- The top disagreement decile is concentrated at **high R**: 55% of it is at t/S < 0.25 and 17% at 0.25–0.5.
- In that decile RWKV is much better: LogLoss 0.142 vs 0.196.
- In probability terms these are differences like 0.98 vs 0.95, so sampling for disagreement would mainly add more high-R observations of cards where FSRS is already known to be worse.
- [I] Disagreement sampling is therefore a poor *primary* criterion for RWKV improvement. It is reasonable as a minority stratum for benchmarking FSRS against RWKV.

### 1.5 Natural exploration that already exists

| source | size in the 723 users | effect |
|---|---|---|
| Missed study days (user's previous active day ≥ 2 days back) | 13.5% of graduated interday reviews; 1.8% after ≥ 7 days | median t/S rises from 0.69 (no gap) to 0.75 / 0.89 / 1.30 / 1.72 for gaps of 2 / 3–7 / 8–30 / > 30 days |
| Filtered-deck rescheduled reviews (state 4, e.g. "Review ahead") | 1.05% of interday reviews; 380 of 723 users | early reviews by user choice; mean FSRS R 0.92, recall 0.90 |
| Interval fuzz | about ±5% of long intervals | weak but exogenous |
| Between-user policy differences (desired retention, SM-2 vs FSRS, ease) | per-user median t/S from 0.12 to 4.5 (10th–90th percentile) | wide pooled coverage, confounded with the user |
| Fork only: RWKV-Instant future-due picks, RWKV daily minimum, Grade Now | not measurable in the 10k data; all write `type = 1` [V] | model-dependent early reviews, untagged |

- **Caveat:** the 10k dataset has no scheduled interval, so "early" and "late" relative to the user's actual schedule can't be measured directly.
- Donated `.colpkg` files do contain `ivl` and `lastIvl` [V], but the converter drops them (§6.3). Keeping them is the cheapest way to measure scheduled-vs-actual intervals and the true overdue/early distribution on the donated data.

### 1.6 What would random insertion observe? (simulation)

- **Method:**
  - On 24 random active days per user (15,805 user-days), the candidate pool is every card that was last answered before that day with a pass, was not answered that day, and whose next answer is a review-state answer.
  - The not-yet-due subset is approximated as FSRS R ≥ 0.9, since the data has no due dates.
  - RWKV R for a candidate is the card's next dumped curve evaluated at the candidate time.

| policy (per observation) | mean FSRS R | R > 0.95 | R < 0.8 | Fisher info on ln S | mean disagreement |
|---|---|---|---|---|---|
| ordinary scheduled reviews | 0.878 | 36% | 19% | 0.046 | 0.67 |
| uniform over not-reviewed cards (includes overdue backlog) | 0.905 | 55% | 14% | 0.034 | 0.73 |
| **uniform over plausibly not-yet-due (R ≥ 0.9)** | **0.969** | **76%** | 0% | **0.023** | 0.82 |
| stratified, equal weight per elapsed-fraction quartile | 0.904 | 55% | 14% | 0.034 | 0.73 |
| stratified, equal weight per t/S bin | 0.917 | 55% | 10% | 0.035 | 0.72 |
| 50% uniform + 50% disagreement-proportional | 0.916 | 61% | 12% | 0.031 | 1.08 |

- Fisher information about ln S under the FSRS-6 curve (median user decay 0.19):

  | R | 0.99 | 0.95 | 0.9 | 0.85 | 0.8 | 0.7 | 0.5 | 0.3 |
  |---|---|---|---|---|---|---|---|---|
  | information | 0.0095 | 0.038 | 0.059 | 0.068 | **0.069** | 0.060 | 0.034 | 0.015 |

  It peaks at R ≈ 0.8. For an exponential curve the peak is at R ≈ 0.2. The forgetting curve's *shape* (decay) is identified mainly by low-R observations (see the literature review, §B).
- **Stratification gains little:** the elapsed fraction of a random card is already roughly uniform within its interval (median 0.42–0.50). The pool is dominated by mature cards with long intervals.
- **Workload, from the same simulation:**
  - Pool size per user-day: median 428 (10th–90th percentile 29–2,589).
  - Ordinary reviews per day: median 81 (8–355).
  - p = 2% gives 1.6 inserts per day at the median (0.16–7.1). The cap of 10 binds on 5.3% of user-days, and the mean is 2.6 per day.
  - A fixed 5 per day would add +6% workload for the median user and **+60% for the 10th-percentile user**.

### 1.6b Scheduled vs actual intervals on one real fork collection (Phase 0b, done locally)

- **Data:** the author's own collection, on the RWKV fork with FSRS on and a state cache present. The analysis read a copy, and only aggregates are reported here. Script: `scripts/rr01_schedule_local.py`.
- **Method:** the full revlog is used, so `lastIvl`/`ivl` give the real schedule. The donated `.colpkg` files carry the same columns, and the converter currently drops them (§7).
- **Scope:** 269,854 graduated review answers from 2021-02 to 2026-12.

| elapsed minus scheduled | all years | since 2026-10-01 (fork period) |
|---|---|---|
| early by 8+ days | 0.7% (recall 0.86) | 0.9% |
| early by 2–7 days | 2.0% (0.85) | 3.0% |
| early by 1 day | 2.0% (0.82) | 2.6% |
| on time | 90.4% (0.82) | 89.2% |
| late by 1 day | 1.9% (0.79) | 2.1% |
| late by 2–6 days | 2.1% (0.78) | 1.9% |
| late by 7–29 days | 0.8% (0.61) | 0.3% |
| late by 30+ days | 0.1% (0.31) | 0.0% |

- **Early answers are common, and almost none are tagged.**
  - 12,761 answers were early. 12,715 of them are `type = 1` home-deck answers; only 46 are filtered-deck answers.
  - 1,394 follow a manual or rescheduled row (e.g. helper Advance or Set Due Date). Their due anchor is approximate.
  - The early share varies a lot by quarter (0.2% to 19%), and it is 5–6.5% in the last two quarters.
  - In this fork's sources, mechanisms that answer not-yet-due cards from the normal queue include RWKV-Instant future-due picks, the RWKV daily minimum and Grade Now (§4). None of them is distinguishable in the revlog [V]. Which one produced these answers isn't determined here [I].
- **Consequence 1: tag the existing early-review mechanisms too.** For a fork user, untagged, model-chosen early reviews can already outnumber the planned 2% of research reviews. Comparing "early vs on time" would mix the two. So the research store should also record a *queue reason* for every not-yet-due card the fork presents (Instant pick, daily minimum, Grade Now, research). These are deterministic, not randomized, but they become identifiable (§6.2, decision D10).
- **Consequence 2: the late region is thin.** Late reviews are rare and short here: 1% are 7 or more days late. Only randomized lengthening (E2) would observe late reviews in a diligent user's collection.
- **Workload sanity check, today:**
  - The E1 eligible pool is 4,058 cards.
  - The collection averaged about 360 graduated reviews a day since October. At p = 2% that is about 7 inserts a day, below the cap of 10.

### 1.7 Literature (full annotated bibliography in `artifacts/ex/rr01/literature.md`)

- **Scheduler-generated data is mainly an overlap/positivity problem, not unmeasured confounding.**
  - The scheduler's choice is a deterministic function of logged history plus fuzz. Within a history, one interval is observed and the rest is extrapolation by functional form.
  - Sources: Tabibian et al. 2019, PNAS, who call for interventional experiments; Schill 2026, arXiv:2610.10548, a preprint that makes this point on anki-revlogs-10k.
  - True confounding enters where *users* deviate from the schedule: backlog, review-ahead, suspension and deletion of leeches.
- **No production SRS has published randomized-interval exploration.** Duolingo (Settles & Meeder 2016) and MaiMemo (2025 experiment report) published scheduler-level A/B tests.
  - MaiMemo's offline winner (MMX-6) did not win live. That is the strongest practical argument for an evaluation cohort that doesn't depend on the scheduler.
- **Logging propensities at decision time, keeping a versioned uniform floor, and weighting targeted samples by 1/propensity** are the standard requirements for unbiased offline evaluation and consistent active learning.
  - Sources: Li et al. 2011; Bottou et al. 2013; Agarwal et al. 2016; Beygelzimer et al. 2009 (IWAL); Farquhar et al. 2021.
- **Early reviews are not free for the learner.** Stability gain grows as R at review falls (FSRS SInc(R); Pyc & Rawson 2009 on retrieval effort).
  - Example, FSRS-6 [I]: a card with S = 30 d reviewed at day 3 gains about 20–30% of an on-time review's increment. It costs one extra review and moves the card's next due date *later* than the original due date.
- **The 2% figure is a cost-bounded choice, not a literature result.**

---

## 2. Recommended exploration strategy

### 2.1 Policies

| id | intervention | what it identifies | learner cost | phase |
|---|---|---|---|---|
| **E1** | **Uniform early insertion**: random not-yet-due graduated card, first review of the day, interday | stability gain after an early review (SInc at high R); calibration at R 0.93–0.99 in a randomized cohort; per-user high-R calibration; unconfounded evaluation | about 1 review per insert; near-zero lapse risk (mean R 0.97); some stability gain forgone | 1 |
| E1-S | E1 plus a minority stratum (≤ 50% of inserts), e.g. FSRS–RWKV disagreement or under-covered maturity, with logged propensity | targeted training data | same | 2, if the pilot justifies it |
| **E2** | **Randomized interval extension**: on a random fraction of passed reviews of mature cards, multiply the assigned interval by m ∈ {1.25, 1.5, 2} | late, mature region: forgetting-curve shape, the +5 pp RWKV over-prediction | lapse risk. FSRS-6 at decay 0.19 targeting 0.9: m = 2 gives R ≈ 0.84 at due, so about +6 pp lapses on perturbed reviews | 3, separate consent |
| E3 | Same-day and post-lapse exploration | short-term model (S < 1 d cells) | high interference with learning steps | future, separate design |

- **Why uniform first:** it is the only option that stays valid for evaluation without assumptions, it has a model-independent propensity, and the simulation shows stratifying the early pool changes little.
- **Why not disagreement first:** the coverage and calibration findings argue against it (§1.4), and model-selected data creates a feedback loop.
- **Why E2 is separate:** it changes how a card is *scheduled* (it writes the due date). It needs explicit consent, a floor on predicted R at due (≥ 0.7), a per-day cap, and an exclusion for exam-critical presets.

### 2.2 E1 eligibility (all must hold at selection time)

1. The card is in a deck under the currently studied deck and is active in the queue build. Home deck only: `odid = 0`.
2. `type = 2` (review) and `queue = 2`, with no pending review/relearning step.
   - The fork keeps timed learn/relearn cards in `queue = 2` with `type in (1, 3)` [V] `storage/card/mod.rs:461-475`.
3. `due > today`: not yet due. Not suspended or buried; that follows from `queue = 2`.
4. Not answered today; the last answer was ≥ 1 day ago. That makes it the first review of the day after an interday interval.
5. Not tagged leech. Not in a preset the user excluded from research reviews.
6. The preset scheduler is FSRS (any version) or RWKV-Curve.
   - SM-2 is excluded: a home-deck early review gets `elapsed_days = interval` and no early-review formula (`answering/current.rs:25`, `due.min(today)`) [V]. The card would be treated as on time and its interval would grow as if it had waited the full interval.
   - RWKV-Instant waits for Phase 1b. There, "not due" must be defined as "not selected by Instant's eligibility", because Instant already queues some future-due cards (`queue/builder/gathering.rs:114-235`; test `rwkv_retrievability_order_can_include_future_review_cards`) [V].
7. Sibling rules: route the pick through the same bury check as due reviews (`add_due_card_for_retrievability_sort`, `get_and_update_bury_mode_for_note`). A note with a card already queued today is ineligible.

---

## 3. User-facing configuration and queue behaviour

### 3.1 Settings

- **Collection-wide opt-in**, off by default, in Preferences next to the donation settings.
  - Stored in synced collection config, so every fork desktop of the user follows it. AnkiDroid ignores it.
  - It records the consent-text version that was accepted.
- **Mode:**
  - "Probability": p, default 2%, range 0.5–5%.
  - "Daily count": N, default 5, range 1–10.
  - Cap: default 10 per day, max 20.
- **Per-preset exclusion** checkbox ("Exclude this preset from research reviews") in deck options. Exam decks are the obvious use. The policy stays collection-wide, so one policy version covers all eligible cards. Exclusions only shrink the pool, and the pool size is logged.
- **Recommendation:** allow enabling research reviews only while donation is enabled. Without donation the user carries the cost and nothing is collected. This is open decision D3.

### 3.2 Insertion mechanism (probability mode)

- An **opportunity** is each ordinary review-kind card answered from the main queue today, numbered k = 1, 2, …
- After the k-th ordinary answer:
  1. Draw u = H(salt, day, k), where H is a keyed hash, `salt` is a random per-collection value in synced config, and `day` is the scheduler day number.
  2. If u < p and fewer than `cap` research reviews are done today:
     - Build the eligible pool. Sort it by card id for determinism.
     - Pick index ⌊H'(salt, day, k) × |pool|⌋.
     - Put the card into a `research_card_ids` set held in `CardQueues` (the same pattern as `deferred_rwkv_reviews`, `queue/mod.rs:38-64`).
     - Place it at offset 1 + (H''(salt, day, k) mod 5) in the remaining main queue.
- **Why hashing instead of an RNG:** queues are rebuilt after any non-answer operation, RWKV score updates and step expiry (`queue/mod.rs:441,447,496-545`) [V]. Hashing keeps picks stable across rebuilds, reproducible from the log, and impossible to re-roll by undo or rebuild.
- **Propensity:** P(insert at k) = p and P(card | insert) = 1/|pool|. Both are logged.
- **Daily-count mode:** at the first queue build of the day, compute E_d = the number of ordinary reviews the queue will offer today (due reviews after limits; known at build time). Then use p_d = min(1, N / E_d) with cap N.
  - Inserts spread over the session like probability mode, and fall short of N if the user stops early. A fixed number placed blindly can't be spread through a workload of unknown length.
  - p_d is logged as the insertion probability.
- **Ordering:** learning, relearning and interday-learning priority are unchanged. Inserts go only into the review portion that `build()` merges (`builder/mod.rs:504-627`), before `merge_day_learning`/`merge_new`, so the existing intersperser treats them as reviews.

### 3.3 Limits, counts and non-disclosure

- **Review limit:** research answers do **not** consume the daily review limit, so no ordinary due review is displaced.
  - Today the client counts every Review/DayLearn answer (`answering/mod.rs:647-672`) [V]. The answer path would skip `review_delta += 1` when the research flag is set.
  - This is a visible behaviour change; open decision D4.
- **Display:**
  - The card is never labelled.
  - The reviewer's remaining-review count includes it only once it is queued, which is indistinguishable from a re-queued card.
  - The deck-options Session Preview (`builder/preview.rs`) and the deck list exclude research cards.
  - Statistics count them as ordinary reviews.
- **Same-day handling after the answer is fully the scheduler's:** a lapse enters relearning as usual, and siblings are buried as usual (`maybe_bury_siblings`, `answering/mod.rs:561`).

---

## 4. Scheduler integration

**Principle:** randomize *when the card is shown*, nothing else. After the answer, the preset's scheduler owns the memory update, the next interval, the lapse and the learning steps.

| scheduler | early home-deck answer today [V] | what E1 requires |
|---|---|---|
| FSRS 4–7 | `card_state_updater` uses `fsrs_elapsed_days` = real days (fractional for FSRS-7) since `last_review_time` (`answering/mod.rs:692,959`). Revlog kind is Review. Fuzz floor `minimum_review_fuzz_interval` (`states/fuzz.rs:213-231`). | Nothing beyond eligibility. **Verify** that nothing downstream uses the clamped `ReviewState.elapsed_days`/`days_late` for FSRS cards (easy days, load balancer, hard-interval floor). |
| RWKV-Curve | No early-review logic. Elapsed time is a show-time input. Intervals come from `scheduling_states_with_intervals`/`rwkv_s90` (`answering/mod.rs:396-425,562-575`). | Nothing. **Verify** the live state update (`record_reviewer_answer`, `qt/aqt/rwkv_scheduler.py:5478`) sees the true elapsed seconds. |
| RWKV-Instant | Already answers some future-due cards. | Phase 1b: eligibility = outside Instant's selection. Otherwise unchanged. |
| SM-2 | `current.rs:25` clamps due, so the answer gets on-time growth. The early formula (`passing_early_review_intervals`, `review.rs:304`) runs only in rescheduling filtered decks. | **Excluded.** Including it would need the early formula on home-deck research answers, which changes SM-2 semantics: decision D5. |
| v3 custom scheduling JS | Can rewrite states and `custom_data`. | Excluded while custom scheduling is set. |

- **Revlog:** E1 writes `type = 1` (Review). The fork's same-day relabel (`rwkv_review_kind`, `rwkv_scheduler.py:9575-9640`) can't apply, because E1 only shows a card's first review of the day.
- **What the revlog can and can't tell apart:** a research answer can't be distinguished from an ordinary early answer by revlog alone [V]. The only trace is elapsed < `lastIvl`, which RWKV-Instant and minimum-pull answers share. Hence §6.
- **Undo** deletes the revlog row and restores the queue entry (`revlog/undo.rs:15-19`, `queue/undo.rs:32-52`) [V]. The research record must be written in the same undoable operation (§6.2). Redo reuses the revlog id, which keeps the link intact.

---

## 5. RWKV recurrent-state semantics

Three separate decisions:

| decision | recommendation | mechanism |
|---|---|---|
| Updates recurrent state? | **Yes, always**, in all five streams: card, note, deck, preset, global. | Already true [V]: client replay keeps `ease 1..4, type 0..5` minus cramming (`storage/revlog/mod.rs:783-890`). Training builds all streams from every row (`rwkv/data_processing.py:get_rwkv_data`, `RWKV_SUBMODULES`). No change. |
| Contributes to loss? | **Yes, weight 1, by default.** Optionally excluded or reweighted per experiment. | Exclusion: zero `has_label` for the chosen `label_review_th`s, as `split_frame` already does (`scripts/gpu_batch1.py:70-77`). Weights would need an extra `global_labels` column through `create_sample`, `LABELS` (`scripts/gpu_r01_samples.py:26`), both `_get_loss` and the fused-loss kernels. Defer weights until there is a reason. |
| Model input? | **No.** | Research status stays metadata. It is never in `CARD_FEATURE_COLUMNS`, so release models stay bit-for-bit valid. |

- **State is never filtered.** Even when a research review is excluded from a loss or a metric, it stays in the causal history. Masking only touches labels, never rows. This also holds for the review that *follows* a research review: its label depends on the research review's effect on memory.
- **Session context:** inserts change in-day features such as `cum_reviews_today` and `diff_reviews` for later rows. This is real and is kept.
- **Distribution shift [I]:**
  - Elapsed times at R ≈ 0.97 are not out of distribution: 25% of training reviews have t/S < 0.25.
  - What is new is early reviews in users whose policy doesn't normally produce them. The user stream may have learned "early review ⇒ conservative policy".
  - At about 2% of reviews the effect should be small, but it is measured directly (§8.3). RWKV calibration is compared on research reviews against ordinary reviews in the same R bin, and on the review following a research review.
- **Other schedulers:** FSRS memory states and the FSRS optimizer read the same revlog rows (`params.rs:1868-1970`), so research reviews are ordinary history there too. Nothing on the FSRS side needs a flag.

---

## 6. Tagging and metadata

### 6.1 Where the flag can and cannot live [V]

| option | verdict | reason |
|---|---|---|
| New `revlog.type` (e.g. 6) | **No** | Each of these turns it into Learning or drops it: sync deserialisation (`revlog/mod.rs:58`); DB read (`storage/revlog/mod.rs:150`, with a test asserting the fallback); RWKV replay (`:798,845`; `rwkv_scheduler.py:313-319`); campaign count (`campaign.rs:113`); FSRS (`params.rs:1895`, where Learning starts a new history and truncates the old one); donation converter (`donations_to_dataset.py:178-182`); AnkiDroid. |
| Reuse `type = 3` (Filtered) | **No** | It already has a fork-specific second meaning (RWKV same-day relabel), and factor-0 rows are dropped as cramming. |
| Extra revlog column | **No** | Sync uses a fixed 9-tuple with insert-or-ignore by id (`sync/collection/chunks.rs:223-227`). `get.sql` reads 9 columns. |
| Card `custom_data` | **No** | Per card, not per event. Limited to ≤ 100 bytes. Replaced wholesale on answer and by custom-scheduling JS. Cleared in donations. |
| Main-DB side table | Local log only | Doesn't sync. On a multi-device user, events recorded on device A are missing from a donation made on device B. |
| **Synced collection config, one key per month, union-merged** | **Recommended** | Syncs to every fork desktop and AnkiWeb. `set_config` is undoable. Merging by revlog id on receive follows the existing `merge_rwkv_history_reset_mirrors` (`sync/collection/changes.rs:66-100`). |

- **Config sync is last-writer-wins** for the whole config (`storage/config/mod.rs:79-94`) [V]. The fork therefore needs a union merge for the `rr01:` prefix: on receive, union local and incoming events by revlog id.
- With that merge, a fork device never loses its own events, and re-sends the union on the next sync. AnkiDroid keeps unknown config keys but can overwrite them in a race. The merge on the fork side repairs this at the next fork sync [I].
- **Size:** about 80 bytes per event at about 2.6 events per day ≈ 75 kB per year, in about 12 rows per year.

### 6.2 Record schema `rr01:ev:<YYYY-MM>` (v1)

JSON: `{"v":1,"ev":[...]}`. Each event is a compact object.

| field | type | meaning | needed for |
|---|---|---|---|
| `rid` | int | revlog id of the research answer; the stable event id, unique per collection | join |
| `cid` | int | card id (integrity check) | join check |
| `pol` | int | policy code (registry in §6.4); 1 = `E1-uniform-early` | analysis |
| `pv` | int | policy version | reproducibility |
| `pi` | float | insertion probability used (p or p_d) | propensity |
| `n` | int | eligible pool size at selection | propensity (1/n) |
| `str` | int | sampling stratum (0 = uniform) | stratified designs |
| `k` | int | opportunity ordinal of the day | replaying the hash |
| `dd` | int | days until the original due date at selection (≥ 1); relative, never a date | early-ness, privacy |
| `si` | int | scheduled interval at selection (card `ivl`) | early-ness if `lastIvl` is lost |
| `rp` | object | predictions at selection where available, e.g. `{"f":0.971,"c":0.964}` (FSRS, RWKV curve), 3 decimals | model comparison |
| `sch` | string | scheduler and model at answer, e.g. `fsrs6`, `rwkv-curve:sm118` | scheduler-specific analysis |
| `st` | int | 0 = answered | status |

- **Abandonment:** a pick that is never answered (session ended, card removed by a rebuild, deck switched) is logged as `{"cid","day","k","st":1}` with no `rid`.
- **Not stored:**
  - Elapsed interval and resulting interval: derivable from the revlog (`id`, `ivl`).
  - Presentation timestamp: revlog `id − time` gives show time.
  - Anything about card content.
- **Queue reason for non-research early presentations (D10):** `rr01:why:<YYYY-MM>` holds `{rid, why}` for every answer whose card was not due when presented, with `why` ∈ {1 = RWKV-Instant future-due, 2 = RWKV daily minimum, 3 = Grade Now, 4 = other}. It has no propensity and is not randomized. It only stops these answers being confused with ordinary or research ones. Same store, merge and undo rules as events.
- **Directly randomized vs downstream:** only the research answer itself is tagged. The next review of the same card is identified in analysis from chronology (the first answer of that card after an `rid`).
- **Enrollment ledger** `rr01:enroll`: an append-only list of `{ts, on|off, pol, pv, mode, p|N, cap, consent}`. It defines when exploration was active, which is how "no record" is interpreted (§6.3).
- **Selection log:** the record is written inside the answer operation, through a new `CardAnswer` field. `CardAnswer` already carries fork extras: `rwkv_review_kind`, `rwkv_retrievability`, `rwkv_s90` (`scheduler.proto:404-427`). Undo therefore removes the record together with the revlog row.

### 6.3 Status semantics, so missing data is never read as "not experimental"

A dataset row gets `research_status`:

- `2`: research answer. There is an event with this `rid` and `st = 0`.
- `1`: confirmed ordinary. The collection has an enrollment ledger, and either the review falls outside every enrolled window, or it is inside a window and its day has ledger coverage with no event for it.
- `0`: unknown. There is no ledger: historical donations, older clients, the 10k dataset, uploads that lost the config.

Analyses of "ordinary vs randomized" use only status 1 and 2. Training treats 0 and 1 the same.

### 6.4 Policy registry

`docs/RESEARCH_POLICIES.md` in the repo maps code → name, version, eligibility, probabilities, stratum definitions, client version range and date. A policy version is frozen once shipped. Any change gets a new `pv`.

---

## 7. Donation, server and dataset-builder changes

### 7.1 The pipeline as it is [V]

1. **Review:** an answer writes a revlog row (9 columns).
2. **Persistence and sync:** the revlog is insert-only by id. Config is a last-writer-wins snapshot.
3. **Donation:** `qt/aqt/donation_campaign.py`, `donation_transfer.py` and `rslib/src/import_export/campaign.rs:write_campaign_package` build a *minimal* `.colpkg`:
   - Selected decks, all revlog rows of those cards.
   - `custom_data`, tags, deck/notetype `other` and side tables cleared.
   - Preset `other` cut to an allowlist.
   - Config holds only the donor id `donationCampaignCollectionId`.
   - Always a **full snapshot**. A scheduled upload is skipped if `max(revlog.id)` is unchanged.
   - Manual upload via Support → Upload; monthly automatic upload on profile open.
4. **Upload:** Cloudflare Worker `donation-worker/worker.mjs`, then a Dropbox temporary link or chunked session, then `/Anki Data/anki-<collection-id>-<UTC>.colpkg`.
   - The payload is never parsed.
   - Headers `X-Collection-ID`, `X-Campaign-Public-Sharing`, `X-Campaign-Consent-Text` (`dx-consent-v1`) and client labels are logged in D1. Upload rows are kept 90 days; consent rows are append-only.
5. **Ingestion and dataset build:** `scripts/donations_to_dataset.py` (`docs/DONATIONS_DATASET.md`):
   - Reads `id, cid, ease, time, type, factor` from `revlog where ease between 1 and 4`.
   - Drops cramming (type 3, factor 0). Keeps each card from its last Learning start.
   - Derives `day_offset` and elapsed times.
   - Groups files into donors by shared review ids or study windows, unions review ids, then runs review-level dedup (`scripts/review_dedup.py`).
   - Writes the 10k layout. Users are renumbered on every build.
6. **Training and evaluation:** `rwkv/data_processing.py` reads every parquet column, and `add_queries` **asserts** each column is in its keep or reject list (`:415-427`; also `scripts/gpu_r01_samples.py:59-60` and srs-benchmark's copy).
   - Evaluation labels come from the LMDB built by `rwkv/find_equalize_test_reviews.py`. The held-out scorer can read an extra label DB (`HELDOUT_EXTRA_LABEL_DB`).
7. **Public tier:** `scripts/dx_export.py`/`dx_scan.py` use a strict column allowlist (G2) and no strings (G6). It applies only to new donors who opt in (D-1202-02).

### 7.2 Required changes

| # | where | change | owner |
|---|---|---|---|
| C1 | client `rslib` scheduler/answering | `research_card_ids` in `CardQueues`; gather and insert step; hash-based selection; research flag on `CardAnswer`; skip the review-limit increment; record write via `set_config` in the answer op | JSchoreels/anki |
| C2 | client sync | union merge for the `rr01:` config prefix, modelled on `merge_rwkv_history_reset_mirrors` | JSchoreels/anki |
| C3 | client UI | preferences opt-in, mode, p/N, cap; preset exclusion; consent text | JSchoreels/anki |
| C4 | client donation `campaign.rs` | copy `rr01:*` config keys into the snapshot's config (explicit allowlist); send `X-Research-Policy: <pol>.<pv>` when enrolled; bump to consent `dx-consent-v2` naming research metadata, because the donate page currently promises "no add-on data" | JSchoreels/anki + repo `pages/` |
| S1 | `donation-worker` | optional: validate and log the `X-Research-Policy` header like `X-Campaign-Consent-Text`. Payload handling unchanged. | repo |
| D1 | `donations_to_dataset.py` | read `ivl`, `lastIvl` and the config `rr01:*` keys. Carry `rid` through `merge_donor`, dedup and `build_revlogs` (the `keep` index). Emit sidecars keyed by `review_th`: `schedule/user_id=N/` (`ivl`, `last_ivl` for every kept row) and `research/user_id=N/` (status per §6.3 plus the §6.2 fields for status-2 rows). Count dropped events in `sources.parquet`. | repo |
| D2 | dataset README / `DONATIONS_DATASET.md` | document the sidecars, their version (`research_schema = 1`) and the join on `review_th` | repo |
| T1 | training | optional `--research-sidecar` that builds a label mask (exclusion) from status. Default off, so training is bit-for-bit unchanged. | repo |
| T2 | scoring | `scripts/rr01_labels.py` builds label DBs: research reviews, matched ordinary reviews, and post-research reviews. Scored through `HELDOUT_EXTRA_LABEL_DB`. | repo |
| P1 | public export | optional int columns `research_status`, `research_policy` in `dx_export.SCHEMA`/`VALUE_RULES`, only under consent v2. Policy code is an int, as G6 requires. | repo, D-decision |
| B1 | srs-benchmark | none required. If used, join the sidecar after `create_features`, as an int column with default 0, because `dropna` deletes NaN rows in non-seconds mode. | fork only |

- **Deduplication and identity:** the event key is the revlog id, which is already the join key of donor grouping and review union.
  - Repeated snapshots repeat identical events, so the union is exact.
  - If two snapshots disagree on an event (should not happen), keep the newest snapshot's version and flag it.
  - An event whose revlog row didn't survive the rules (dedup, Learning-start truncation, deleted card) is dropped and counted.
  - The sidecar join happens **after** all row rules, so no rule needs to know about research.
- **Undo, deletion and multiple devices:**
  - Undo removes both the row and the record before any upload. Redo restores both with the same id.
  - Card deletion removes the card from the snapshot, so its events are dropped and counted.
  - Multi-device: handled by C2, and backed up on the server by the existing union across snapshots of one donor.
- **Raw preservation:** the `.colpkg` files on Dropbox are the raw record. The sidecar keeps every §6.2 field, so new training representations need no re-collection.
- **Backward compatibility:**
  - The seven core revlog columns and every existing consumer are unchanged.
  - Old clients produce no `rr01:*` keys, so their rows get status 0.
  - The FSRS-compatible 10k layout is not extended. Everything new is a sidecar.

---

## 8. Training and benchmark integration

### 8.1 Uses, in order of evidence needed

1. **Evaluation (Phase 2, highest value):**
   - Score every model on (a) ordinary benchmark reviews, (b) research reviews, and (c) the review following a research review.
   - Report LogLoss, Brier and reliability by R bin, separately per set, with paired user bootstrap as in EX01.
   - The gap between (a) and (b) shows how much a model relies on the scheduler's sampling.
   - No weighting is needed for (b) under E1-uniform: selection depends only on the due date and the hash, both functions of logged history, not on the outcome.
2. **Ordinary combined training:** research reviews are just rows (default).
3. **Propensity weighting:** only for population estimands (e.g. "mean recall of a random not-yet-due card": weight 1/(p·1/n)), or once targeted strata (E1-S) are mixed in, using self-normalised IPS. It is not needed for training a conditional predictor on E1-uniform data.
4. **Calibration objectives:** EX01's per-user corrections (θ_u, BT) can be refitted with research reviews as a calibration set. These are cheap and fit pilot-scale data.
5. **Curve vs instant head:**
   - Research reviews give the curve head labels at t well below the usual interval.
   - They give the instant head query rows whose show time was randomized.
   - Both are scored separately.

### 8.2 Independent randomized benchmark cohort

- **Users:** pilot users enrolled in policy `E1 v1` form cohort `RR-EVAL-v1`. It is held out **by user** from all training until a decision is made: add a user-level holdout list next to `cohorts-user-holdout-v1.json`.
- **Policy:** fixed and versioned. No policy changes inside a cohort; a new version means a new cohort.
- **Histories:** both the research and the ordinary reviews of those users are scored with full causal histories.

### 8.3 Incremental value of randomized data

- **Question:** does adding X research reviews help more than adding X ordinary reviews?
- **Answer:** the pilot can't settle it. Fine-tuning a release model on about 10k extra labels against about 700M training reviews won't move held-out metrics measurably.
- **Proposal:**
  - Phase 2 measures *evaluation* value only.
  - If (a) and (b) disagree materially, scale to a larger opt-in cohort, at least several hundred users.
  - Then run a matched-count training comparison: research reviews vs an equal number of random ordinary reviews from the same users, each fine-tuned from the same checkpoint with matched seeds. Evaluate on `RR-EVAL` research reviews of different users and on the standard benchmark.
- **Accuracy vs scheduling outcomes:** better prediction on research reviews is not better scheduling. Scheduling outcomes need a user-level A/B test of schedulers (retention, workload per retained item). That is outside RR01.

---

## 9. Pilot and verification

### 9.1 Pilot (Phase 2)

- **Who:** fork desktop users on FSRS or RWKV-Curve presets who opt into both research reviews and donation. Target 30–50 users for 8–12 weeks, starting with the fork owner(s) for 2 weeks of dogfood (Phase 1).
- **Expected volume:** about 2.6 per user-day × 50 × 60 active days ≈ 8k research reviews.
- **Pre-registered analysis** (a `design.md` committed before data, per repo convention):

| measure | definition |
|---|---|
| Recall and calibration | research vs ordinary reviews by FSRS-R bin and by RWKV-R bin; per-model LogLoss gap (a) vs (b) |
| Coverage gained | research reviews per t/S × maturity cell, vs the §1.2 grid |
| Information per review | mean Fisher information on ln S, and LogLoss reduction of EX01 θ_u fits with vs without research reviews |
| Workload | research reviews per day; time per research review vs ordinary (revlog `time`); share of days at cap |
| Ordinary completion | due reviews left at day end, enrolled weeks vs pre-enrolment weeks of the same users |
| Subsequent outcomes | recall and interval at the next review after a research review vs matched ordinary early reviews; lapses within 30 days |
| Participation | opt-in rate; opt-out within 2 / 8 weeks; preset exclusions |
| Integrity | events in config = research answers in revlog; events surviving to the sidecar; abandonment rate; duplicates across snapshots |

- **Stop rules:** pause the policy for all users if any of these happens:
  - research-review lapse rate > 10%, against a predicted ≈ 3%
  - ordinary completion falls > 5%
  - an integrity check fails

### 9.2 Verification plan

| area | test |
|---|---|
| Feature off is a no-op | queue build, answers, revlog, card states and config byte-identical with the feature off (golden collection); release model outputs unchanged |
| Sampling | over 10⁵ simulated opportunities, the insert rate is within the binomial CI of p; card choice is uniform over the pool (χ²); hash determinism across rebuilds; picks don't change after undo + redo |
| Caps and modes | cap never exceeded across rebuilds and restarts; daily-count p_d computed from the day-start workload |
| Eligibility | each exclusion: suspended, buried, sibling queued, learning or relearning, due ≤ today, reviewed today, filtered deck, leech, excluded preset, SM-2, Instant, custom scheduling |
| Queue | learning first; inserts never before intraday learning due; deck limits and new-card counts unchanged; Session Preview excludes research cards |
| Answer processing | per scheduler: memory state and interval after a research answer equal a direct computation with the real elapsed time (FSRS 4–7, RWKV-Curve); no `days_late` path used; revlog `type = 1` |
| RWKV state | live state after a research answer equals replay from the revlog; `history_hash` consistent; all five streams updated |
| Undo | record removed with the row; redo restores both with the same `rid` |
| Sync | two collections with events on the same day, synced both orders through a test server, end with the union; AnkiDroid-style config overwrite repaired at the next fork sync |
| Donation | campaign package contains `rr01:*` and nothing else new; consent v2 header sent; a client without the feature produces an identical package |
| Ingestion | converter on fixture `.colpkg`s: sidecar rows = events; status 0/1/2 rules; dedup across overlapping snapshots and two devices; dropped-event counts |
| Training | with the sidecar unused, sample tensors bit-identical; with exclusion, only `has_label` of the listed `label_review_th`s change; rows and state unchanged |
| Scoring | research label DB selects exactly the research answers on the curve (ahead row) and instant (query row) heads |

**End-to-end fixture** (`tests/rr01_e2e/`):
1. A scripted synthetic collection: 2 decks, siblings, an FSRS preset and an RWKV-Curve preset, 60 simulated days, the feature on from day 20, one undo, one card deletion, one second device with a sync conflict.
2. Donate twice, with overlapping snapshots.
3. Run the converter.
4. Build the label DBs.
5. Score Small on CPU.

Assertions:
- Every research answer appears exactly once with status 2 and correct `pi`/`n`.
- Ordinary rows match a feature-off control run with identical answers.
- RWKV and FSRS states reconstructed from the dataset equal the client's.

---

## 10. Phased plan

| phase | content | changes production? | gate |
|---|---|---|---|
| **0 (done here)** | coverage analysis, literature, source tracing, this design | no | owner review |
| 0b | D1/D2 sidecars incl. `schedule/` (`ivl`/`lastIvl`); scheduled-vs-actual analysis on donations (method validated on one collection, §1.6b); fixtures; T1/T2 | dataset build only (additive) | owner approves the sidecar format |
| 1 | C1–C4 behind opt-in, consent v2, policy registry; dogfood by the fork owner(s) | yes, opt-in | upstream approval of D1–D5; verification suite green |
| 2 | pilot (§9.1), pre-registered | opt-in | stop rules |
| 3 | decide: larger cohort / training comparison; E1-S strata; E2 interval extension design (separate consent, R floor at due ≥ 0.7, cap); RWKV-Instant (1b) | per decision | pilot results |

---

## 11. Risks

1. **Contamination by untagged early reviews.** A research answer whose record is lost looks like an ordinary early review. Mitigations: tri-state status, the enrollment ledger, union merge, and per-donor integrity counts (§9.1).
2. **SM-2 or other paths that treat early as on-time.** SM-2 is excluded. Any scheduler added later must pass the answer-processing test before joining the eligible set.
3. **Config growth and sync races.** About 75 kB per year. The merge only exists in the fork. Upstream Anki or AnkiDroid can overwrite config, and only the next fork sync repairs it.
4. **Non-disclosure leaks.** Count jumps, Session Preview, card-info "due in 23 days" shown while answering. The card-info view shows the due date; it is considered acceptable if not prominent: decision D6.
5. **Consent scope.** The donate page promises "no add-on data". The research keys must be named in consent v2 before upload.
6. **Model feedback.** E1 is model-independent by construction. Any model-driven stratum needs logged propensities, a uniform floor and a frozen policy per version.
7. **Small pilot.** It can support evaluation claims, not training claims (§8.3).
8. **Interaction with the fork's existing early-review mechanisms (measured in §1.6b: 5–6.5% of one fork user's recent reviews were early).** RWKV-Instant future-due picks, the daily minimum and Grade Now produce untagged model-chosen early reviews. Research analyses must use status 2 vs status 1, not "early vs on-time".

## 12. Open decisions

| id | decision | needs |
|---|---|---|
| D1 | Store events in synced collection config with a fork union merge (recommended), vs a main-DB table (local only) | upstream (JSchoreels/anki) |
| D2 | Sidecar dataset layout (`research/`, `schedule/` keyed by `review_th`) and reading `ivl`/`lastIvl` in the converter | upstream (anki-rwkv) |
| D3 | Research reviews only while donation is enabled | owner |
| D4 | Research answers exempt from the daily review limit | owner, upstream |
| D5 | Exclude SM-2 (recommended), or apply its early-review formula to research answers | owner |
| D6 | How much non-disclosure: card info, counts, Browse "due" column | owner |
| D7 | Consent text v2 wording; public-tier inclusion of `research_status` | upstream (D-1202-02 owners) |
| D8 | Whether `RR-EVAL-v1` users stay out of training until Phase 3 | owner |
| D9 | Pilot recruitment and stop-rule thresholds | owner |
| D10 | Also record a queue reason for the fork's existing not-yet-due presentations (Instant, daily minimum, Grade Now) | owner, upstream |

## 13. Paths

- **Client** (`refs/anki`):
  - queue: `rslib/src/scheduler/queue/builder/{mod,gathering,burying,intersperser}.rs`, `queue/{mod,main,undo}.rs`
  - answering: `scheduler/answering/{mod,current,revlog}.rs`, `scheduler/states/{review,fuzz}.rs`
  - FSRS: `scheduler/fsrs/params.rs`
  - revlog: `revlog/{mod,undo}.rs`, `storage/revlog/{mod.rs,get.sql,add.sql}`
  - sync: `sync/collection/{chunks,changes}.rs`, `storage/config/mod.rs`
  - donation: `import_export/campaign.rs`
  - proto: `proto/anki/{scheduler,deck_config}.proto`
  - Qt: `qt/aqt/{rwkv_scheduler,donation_campaign,donation_transfer,donation_upload,preferences}.py`
  - deck options: `ts/routes/deck-options/*`
- **Repo:**
  - `donation-worker/{worker.mjs,schema.sql,README.md}`
  - `scripts/{donations_to_dataset,donor_inventory,review_dedup,anki_dataset_proto,dx_export,dx_scan}.py`
  - `rwkv/{data_processing,find_equalize_test_reviews,get_result}.py`, `rwkv/model/srs_model.py`, `expertium/model/srs_model.py`
  - `scripts/{gpu_r01_samples,gpu_batch1,run_full_training}.py`
  - `docs/{DONATIONS_DATASET,DATA_EXPORT}.md`, `docs/decisions/DECISIONS.md`, `pages/donate.html`
- **This study:** `scripts/rr01_coverage.py`, `scripts/rr01_report.py`, `scripts/rr01_schedule_local.py`, `artifacts/ex/rr01/{coverage-report.md,coverage-summary.json,literature.md}`
