# EX02 stage 2 report: Shapley values over bypass coalitions, the reset-period curve by position since reset, random deck groups

Descriptive measurement; there is no adoption go rule. Every number here measures how the **release Small model (SM118, `w8+s8`) depends on a stream under an intervention**. None of them is a stream's intrinsic importance:

- A large reset penalty shows that the model needs that stream's state to be in distribution. It does not show that the stream carries that much useful information.
- Bypass and Shapley values are attributions under the bypass intervention. They do not show that a retrained model could drop a stream.

**Revision (2026-12-02, after independent review; wording only, no intervention or replay changed).** Two interpretations are corrected:
- late-position reset penalties are observed conditional effects, not upper bounds on the value of older history;
- q = 0 reviews measure spillover, not a clean "other streams only" pathway.

A fact on how few benchmark reviews follow a card or note reset at large K is added. All measured values are unchanged.

## Provenance

| item | value |
|---|---|
| Design | `artifacts/ex/ex02/design.md`: pre-registered at 1126e449, amendment A1 at 67445bd6 (Small's interleaved path, checks E/F), amendment A2 at 94d09482 (position since reset, wording; committed after the stage 1 report and before any stage 2 replay) |
| Stage 1 report | `stage1/report/` (1e564795) |
| Stage 2 launcher | `launch-ex02-stage2.sh` (ee47831c) |
| Scorer | `local-scorer-ex02`: stage 1 ran at 89b4c583 (EX02 hooks). Stage 2 ran at 881ac35c, which adds only the opt-in `EX02_RANK_DIR` side output (`rwkv/data_processing.py` `ex02_grouping`, 6 lines) |
| Model | release Small two-head, `weights/rwkv-family-2026-11-28/rwkv-small-two-head/.../master.pth`, tag `sm118-e26-dec2ep32k-t91s2`, `w8+s8` (int8 state), show-time inputs (`e2s-query`), deleted cards `neighbour` |
| Users | SM143's 200 pilot users (`users-pilot.json`); 8,436,090 benchmark reviews. GPU per user fixed in `gpu-by-user-ex02.json` (100 users per GPU); every replay of a user ran on that user's GPU |
| Analysis | `scripts/ex02_stage2_report.py` (CPU only; it imports stage 1's `ll`, `auc`, `masks` and `pct_ci` definitions from `scripts/ex02_report.py`), then `scripts/ex02_stage2_tables.py` |
| Outputs | `stage2/report/ex02-stage2-result.json` (everything, with CIs and slices), `ex02-stage2-headline.json` (the reported numbers), `ex02-stage2-tables.md` (every table, generated), `ex02-stage2-users.jsonl` (per-user loss sums and AUC per replay; no per-review arrays). Rows and logs are in `stage2/gpu{0,1}/`. Per-review dumps and rank files stay on the server (`dumps/ex02/stage2/`) and are not committed |

**What ran.** Each GPU ran 52 replays, one per item below, each covering that GPU's 100 users. Every replay covers all 100 users (checked against C0's user list per GPU):

- the 26 coalitions not covered by stage 1 (every kept set of 0-3 streams);
- the reset-period curve: K = 4, 16, 64, 256 × 5 streams, with ranks;
- random deck groups: seeds 0-2 in the primary form (grouping only) and seeds 0-2 in the secondary form (deck ids too). Both forms were inside the compute cap, so the conditional secondary form ran.

**Compute (GPU run time from the queue logs; there were no queue waits in stage 2):**

| | GPU 0 | GPU 1 |
|---|---|---|
| Stage 2 | 1.58 h | 1.69 h |
| Stage 1 | 0.41 h | 0.51 h |
| Fixture and checks (E, F, A2) | 0.10 h | 0.27 h |

EX02 total: 4.56 GPU-hours against the approved 6.2. Stage 1's launcher logs show longer wall times because they include queue waits behind EX01 jobs.

## Checks

| check | scope | result |
|---|---|---|
| A2 rank side output changes nothing | K = 1 card reset on the 4 check users of each GPU, with and without `EX02_RANK_DIR` | **pass on both GPUs**: the rows are identical in every field except timing and provenance (`checks/gpu{0,1}/checkA2.json`), and rank files were written |
| Ranks do not depend on K | 200 users × 5 streams × K ∈ {4, 16, 64, 256} | identical `review_th` and rank arrays across K for every user and stream; one rank file per user; ranks cover every answered row (asserted in the analysis) |
| Same benchmark reviews | every replay vs C0, per user | identical `review_th` arrays (asserted) |
| Reset with no effective cut reproduces C0 | the card reset at K = 256 (the benchmark stops at a card's 128th answer) | per-user loss sums are **bit-identical to C0 for 198 of 200 users**. The other two have cards with more than 256 answers: user 2119 has 27 such cards and user 2807 has 1. Their resets fall after the benchmark range and reach benchmark reviews only through other streams. The per-review differences are 3e-6 to 7e-6 |
| Stage 1 checks (still in force) | fixture A-D on both GPUs; E (unlimited K and no EX02 variable give rows identical to the unmodified scorer); F (bypass smoke) | pass (`checks/gpu{0,1}/`, stage 1) |
| Shapley efficiency | Σ φ_s = v(N) | residual 0 (curve) and 3e-17 (instant) |

What the A2 check proves: writing ranks does not change the scored rows. It does not prove the ranks are right. That rests on the code: `rank` is the same cumulative count of answered events per entity that defines the pieces (`piece = rank // K`, `data_processing.py:499-503`). The K = 256 card identity confirms the piece rule at a large K.

## 1. Shapley values (all 32 coalitions)

Coalition value v(S) = L(all bypassed) − L(S), summed over all benchmark reviews and reported per review. CIs come from a paired user bootstrap (2,000 resamples, seed 0) with all 32 coalitions resampled together.

**Curve head.** v(N) = 0.08156 [0.07306, 0.09126] LogLoss per review (full 0.31433, all bypassed 0.39590).

| stream | φ (LogLoss per review) | share of v(N) |
|---|---|---|
| card | 0.03110 [0.02698, 0.03590] | 38.1% [33.5, 42.6] |
| deck | 0.01429 [0.01216, 0.01667] | 17.5% [15.5, 19.5] |
| note | 0.01344 [0.01203, 0.01499] | 16.5% [14.7, 18.2] |
| preset | 0.00671 [0.00342, 0.01038] | 8.2% [4.5, 12.0] |
| user | 0.01603 [0.01382, 0.01864] | 19.7% [18.2, 21.1] |

**Instant head.** v(N) = 0.18489 [0.16577, 0.20600] (full 0.29025, all bypassed 0.47514).

| stream | φ (LogLoss per review) | share of v(N) |
|---|---|---|
| card | 0.04313 [0.03930, 0.04666] | 23.3% [20.8, 26.0] |
| deck | 0.03674 [0.03134, 0.04276] | 19.9% [18.6, 21.1] |
| note | 0.02884 [0.02579, 0.03219] | 15.6% [14.5, 16.7] |
| preset | 0.03609 [0.03074, 0.04190] | 19.5% [18.3, 20.6] |
| user | 0.04010 [0.03422, 0.04624] | 21.7% [20.3, 23.1] |

Shares by slice (point estimates; every CI is in the result JSON):

| slice | curve: card / deck / note / preset / user | instant: card / deck / note / preset / user |
|---|---|---|
| light users | 27.8 / 18.5 / 14.4 / 20.0 / 19.2 | 20.1 / 21.5 / 15.0 / 21.2 / 22.2 |
| mid users | 33.4 / 19.2 / 15.8 / 12.0 / 19.6 | 21.2 / 20.9 / 15.3 / 19.9 / 22.7 |
| heavy users | 40.5 / 17.0 / 16.9 / 5.9 / 19.7 | 24.0 / 19.5 / 15.7 / 19.3 / 21.4 |
| answer 1-3 | 26.6 / 20.2 / 13.9 / 16.9 / 22.5 | 24.2 / 20.0 / 15.6 / 18.2 / 22.0 |
| answer 4-16 | 38.3 / 18.2 / 16.3 / 7.9 / 19.3 | 22.0 / 20.4 / 15.2 / 20.5 / 21.8 |
| answer 17-128 | 50.5 / 12.5 / 20.0 / −0.5 / 17.6 | 27.5 / 17.1 / 17.2 / 17.4 / 20.7 |
| cards with 128+ answers | 56.4 / 6.3 / 18.7 / 4.8 / 13.8 | 36.9 / 19.1 / 22.9 / 12.0 / 9.1 |
| same-day re-reviews | 35.2 / 20.9 / 17.9 / 1.6 / 24.4 | 28.0 / 16.3 / 16.6 / 18.7 / 20.5 |
| after a lapse | 36.0 / 19.2 / 18.7 / 0.4 / 25.8 | 27.1 / 18.1 / 17.0 / 19.8 / 18.0 |

**Measured facts.**

- On the curve head, the card stream has the largest attribution, and its share rises with the card's answer number: from 27% at answers 1-3 to 56% on cards with 128+ answers.
- On the instant head, the five streams carry similar shares (16-23%).
- Preset's curve share falls from 20% for light users to 6% for heavy users. Its CI includes 0 on answers 17-128 [−6.6, +4.5] and on cards with 128+ answers.
- The coalitions are far from additive (full table in `ex02-stage2-tables.md`):
  - curve head: bypassing card alone costs +7.69%, bypassing note alone +0.27%, and bypassing both +14.70% (kept deck+preset+user);
  - instant head: the same three costs are +6.26%, +0.63% and +15.83%;
  - in the curve head, keeping only preset (+26.48% vs C0) is worse than bypassing every stream (+25.95%).

**Interpretation (attribution under bypass, as registered).** Under bypass, most of the note stream's contribution overlaps with the card stream's: removing note costs little while card is present and much more when card is absent. These are statements about the release model's computation when layer steps are removed. They are not statements about what a model trained without a stream would lose.

## 2. Reset-period curve (Δ% vs C0, all benchmark reviews)

K = 1 is stage 1's reset-each. K = unlimited is C0.

| stream | curve K = 1 | 4 | 16 | 64 | 256 | instant K = 1 | 4 | 16 | 64 | 256 |
|---|---|---|---|---|---|---|---|---|---|---|
| card | +149.49 | +4.94 | +0.82 | +0.05 | +0.00 | +104.14 | +6.31 | +0.99 | +0.06 | +0.00 |
| deck | +5.09 | +1.63 | +1.00 | +0.65 | +0.40 | +13.54 | +2.24 | +1.37 | +0.86 | +0.48 |
| note | +65.79 | +1.02 | +0.18 | +0.06 | +0.01 | +104.86 | +2.53 | +0.33 | +0.09 | +0.03 |
| preset | +6.70 | +5.50 | +4.28 | +3.19 | +2.27 | +4.80 | +3.79 | +2.78 | +1.82 | +1.12 |
| user | +13.57 | +7.78 | +3.16 | +1.33 | +0.70 | +23.24 | +27.24 | +13.61 | +3.95 | +1.20 |

Every cell's 95% CI excludes 0 except card at K = 256, which is identical to C0 (see Checks). Note at K = 256 on the curve head is +0.014% [+0.003, +0.030].

**Measured facts.**

- Card and note penalties collapse between K = 1 and K = 4: card falls from +149% to +4.9% on the curve head, note from +66% to +1.0%.
- Preset and user penalties fall slowly with K. Preset is still +2.3% (curve) at K = 256.
- The user stream's instant penalty is larger at K = 4 (+27.2%) than at K = 1 (+23.2%).

## 3. Position since reset (A2)

Position definitions, for reset stream s and period K:

- Instant head: p = r_i mod K, where r_i is the rank of answered event i among the answered events of its s-entity.
- Curve head: p = (r_j mod K) + 1, where j is the card's previous answer, the moment the scored curve prediction was made.

Bins are 0, 1, 2-3, 4-7, 8-15, 16-63 and 64-255. The curve's p = 256 at K = 256 is placed in the last bin.

The registered form averages over every review in a bin. It mixes two kinds of review:

- reviews whose entity has already been reset at least once, so they follow a real cut (piece q ≥ 1);
- reviews still in the entity's first piece (q = 0). The entity itself has not been reset. That does **not** mean its state equals C0's: Small's streams are interleaved by layer, so other entities' resets change the canonical representation x that this entity's later layer steps read. They can also change the state those layer steps store. q = 0 reviews therefore measure **spillover**: effects that reach a review although its own entity was not cut, partly through other streams and partly through this stream's own altered inputs and stored state. The split is not a clean separation into independent pathways.

The q split is a **supplementary, post-hoc** breakdown; it was not in A2. It selects the reviews that actually follow a reset of their own entity (it does not isolate the reset from spillover). Both forms are given below. Review counts per bin, the registered tables for both heads and every CI are in `ex02-stage2-tables.md`.

### 3a. After a reset (q ≥ 1): Δ% vs C0 by position

Curve head:

| stream, K | 1 | 2-3 | 4-7 | 8-15 | 16-63 | 64-255 |
|---|---|---|---|---|---|---|
| card, 4 | +12.14 [+11.34, +12.93] | +6.64 [+5.96, +7.39] | +3.60 [+3.24, +3.94] | | | |
| card, 16 | +13.37 [+11.80, +14.76] | +7.85 [+6.50, +9.22] | +3.03 [+2.51, +3.54] | +1.05 [+0.83, +1.25] | +0.41 [+0.21, +0.59] | |
| card, 64 | +13.19 [+8.68, +18.83] | +11.34 [+7.67, +14.42] | +5.38 [+3.75, +6.60] | +1.91 [+1.23, +2.49] | +0.51 [+0.26, +0.72] | |
| note, 4 | +1.67 | +1.17 | +1.06 | | | |
| note, 16 | +0.53 | +0.49 | +0.42 | +0.33 | +0.33 | |
| note, 64 | +0.43 | +0.39 | +0.40 | +0.30 | +0.18 | +0.14 [−0.03, +0.28] |
| deck, 16 | +1.31 | +1.20 | +1.10 | +0.94 | +0.77 | |
| deck, 256 | +0.92 | +1.28 | +1.22 | +0.87 | +0.66 | +0.40 [+0.26, +0.57] |
| preset, 16 | +5.13 | +4.89 | +4.42 | +4.01 | +3.84 | |
| preset, 256 | +4.32 | +3.95 | +4.09 | +3.64 | +2.84 | +2.02 [+1.39, +2.98] |
| user, 16 | +3.62 | +3.55 | +3.39 | +2.93 | +2.75 | |
| user, 256 | +1.97 | +1.63 | +1.44 | +1.29 | +0.88 | +0.60 [+0.48, +0.76] |

Instant head:

| stream, K | 0 | 1 | 2-3 | 4-7 | 8-15 | 16-63 | 64-255 |
|---|---|---|---|---|---|---|---|
| card, 4 | +11.04 | +11.40 | +5.84 | | | | |
| card, 16 | +9.52 | +11.96 | +6.62 | +2.79 | +1.03 | | |
| card, 64 | +7.99 | +11.30 | +9.94 | +5.03 | +1.78 | +0.54 [+0.34, +0.78] | |
| note, 16 | +1.28 | +1.02 | +0.91 | +0.66 | +0.46 | | |
| note, 256 | +1.02 | +1.05 | +1.08 | +0.80 | +0.50 | +0.22 | +0.08 [+0.05, +0.10] |
| deck, 256 | +2.07 | +1.89 | +1.86 | +1.73 | +1.34 | +0.77 | +0.40 [+0.33, +0.47] |
| preset, 256 | +3.66 | +3.20 | +3.01 | +2.71 | +2.31 | +1.45 | +0.92 [+0.79, +1.06] |
| user, 4 | +16.18 | +25.85 | +33.48 | | | | |
| user, 16 | +7.83 | +12.13 | +16.04 | +16.43 | +12.51 | | |
| user, 64 | +4.73 | +6.18 | +7.96 | +8.25 | +6.35 | +2.96 | |
| user, 256 | +3.67 [+2.62, +4.92] | +4.48 | +5.66 | +5.37 | +4.20 | +1.87 | +0.75 [+0.64, +0.89] |

For deck, preset and user, almost every review follows a reset (the entity is the deck, the preset or the user), so the registered and the q ≥ 1 forms nearly coincide.

### 3b. Reviews before their entity's first reset (q = 0): spillover

| stream, K | curve: reviews, Δ% | instant: reviews, Δ% |
|---|---|---|
| card, 1 | 1,135,619, **+75.90 [+65.07, +89.06]** | 0 (none) |
| card, 4 | 3,746,388, +0.76 [+0.55, +1.06] | 3,008,576, +0.62 [+0.54, +0.72] |
| card, 16 | 7,125,631, +0.03 [+0.01, +0.05] | 7,016,877, +0.07 [+0.05, +0.11] |
| note, 1 | 730,164, **+17.59 [+12.90, +23.01]** | 0 (none) |
| note, 4 | 2,459,129, +0.26 [+0.18, +0.34] | 1,857,875, +0.46 [+0.39, +0.53] |
| card or note, K ≥ 64 | | ≤ +0.01 |

The K = 1 curve q = 0 reviews are second answers. Their prediction was made at the card's first answer, before that card has had any reset. They still worsen by +76% (card) and +18% (note). This is **spillover** from every *other* card's (or note's) reset. It reaches the review through the interleaved layer steps:
- the deck, note, preset and user streams read the canonical x after those resets and carry the change in their own states;
- the reviewed card's own later layer steps read that altered x.

Even this card's stored state need not equal C0's. The data do not apportion the spillover among these routes, and they do not show the routes are independent.

### Measured facts (position)

1. **Card stream.**
   - After a reset, the penalty is largest in the first answers and falls to +0.4-0.5% by positions 16-63, on both heads.
   - At the same position it is similar across K. Curve p = 1 gives +12.1%, +13.4% and +13.2% for K = 4, 16 and 64.
   - The same pattern holds for note, at a smaller scale. Note's instant effect is +0.08% at 64-255.
2. **Preset, deck and user streams.**
   - The penalty decays slowly and is still clearly above 0 at 64-255 answers into a piece.
   - At 64-255 the curve penalties are preset +2.0%, user +0.60% and deck +0.40%, and the instant penalties are +0.92%, +0.75% and +0.40%.
3. **User stream, instant head.** The penalty is not largest right after the reset. It peaks at positions 2-7: K = 4 gives +16.2% at p = 0, +25.9% at p = 1 and +33.5% at p = 2-3, and K = 16 peaks at 4-7 (+16.4%). For K ≥ 16 it then decays.
4. **Spillover.** Stage 1's reset-each (K = 1) penalties for card and note include a large part (+76% and +18% on the curve head) that reaches reviews whose own entity was not reset. It arrives through the interleaved representation: other streams' states, and the entity's own inputs and stored state. It is not a separable "other streams only" pathway. On q = 0 reviews it is ≤ +0.07% from K = 16 on.
5. **Few benchmark reviews follow a card or note reset at large K.** The share of benchmark reviews that follow at least one reset of their own entity (q ≥ 1) is:

   | Stream | K = 16 | K = 64 | K = 256 |
   |---|---|---|---|
   | card (curve) | 15.5% | 1.3% | 0% |
   | note (curve) | 39.0% | 20.4% | 10.2% |
   | deck, preset, user | 85-100% | 85-100% | 85-100% |

   The benchmark stops at a card's 128th answer, so card resets at K = 256 never precede a benchmark review. The card 16-63 position bins hold only 46,501 (K = 16) and 57,236 (K = 64) reviews, 0.55-0.68% of the benchmark. Small **aggregate** card and note penalties at large K therefore mostly reflect how few reviews follow a reset, not a small per-review effect after one.

### What position since reset can and cannot separate

A2 proposed reading the late-position penalty as the sustained cost and the early-position excess as the boundary cost. These data add qualifications.

- **The early excess has two possible sources.** In a piece, a state at position p holds the p most recent answers of its entity. So a penalty that decays with p fits boundary disruption (a fresh state that is out of distribution for the layers reading it). It equally fits loss of recent information that the refilling state recovers. Position alone does not separate the two.
- **Late-position penalties are observed conditional effects, not bounds.** For example, the card stream shows about +0.4-0.5% (curve) and +0.5% (instant) at positions 16-63; preset, user and deck show the 64-255 values above. Each is the measured change for the reviews in that bin, given this intervention. It is **not** a formal upper (or lower) bound on the value of older history. It combines:
  - the missing history;
  - the changed state distribution, since a state rebuilt from p answers differs from a full-history state in more than its information;
  - interactions with the other streams (spillover, above);
  - the population of reviews that reach that position. High positions exist only for long entities, so bins differ in which cards, notes or users they contain.

  It also says nothing about reviews that never follow a reset. For card and note at large K that is most of the benchmark (fact 5).
- **Persistence also has two possible readings.** A penalty that persists at 64-255 (preset, user, deck) fits the stream's state carrying information accumulated over hundreds of answers. It equally fits a state whose statistics take hundreds of answers to return to the regime the model saw in training. The second reading is also a dependency on being in distribution, not information content. The design's deferred mean-state and donor-state controls are the intended way to separate these; they have not been run.
- **The user instant peak at p = 2-7 is a measured fact without an established cause.** One untested hypothesis: a zero user state is in distribution (every sample starts from a zero state), while a state built from a few events, next to explicit features that describe a long history, is not. Testing it would need the training sample construction (whether training samples start mid-history from a fresh state) and a state-substitution control. Neither was examined here.
- **The bins mix review populations.** High positions exist only for long entities. At q ≥ 1 for the card stream at K = 64, they are cards with 64+ answers. Comparisons across bins or across K are therefore not like-for-like.

## 4. Random deck groups

Each deck's card count is preserved, and the map is fixed per (seed, user).

| replay | curve Δ% | instant Δ% | curve / instant AUC Δ | users improved (curve / instant) |
|---|---|---|---|---|
| decks0 (grouping only) | +0.184 [−0.139, +0.394] | +0.616 [+0.483, +0.775] | −0.00244 / −0.00255 | 13% / 4% |
| decks1 | +0.172 [−0.165, +0.389] | +0.616 [+0.482, +0.773] | −0.00232 / −0.00255 | 14% / 2% |
| decks2 | +0.189 [−0.106, +0.385] | +0.612 [+0.483, +0.766] | −0.00231 / −0.00269 | 14% / 3% |
| decksid0 (grouping and ids) | +0.184 [−0.139, +0.394] | +0.616 [+0.484, +0.775] | −0.00244 / −0.00255 | 13% / 4% |
| decksid1 | +0.171 [−0.167, +0.387] | +0.616 [+0.482, +0.773] | −0.00231 / −0.00254 | 14% / 2% |
| decksid2 | +0.189 [−0.105, +0.384] | +0.613 [+0.483, +0.767] | −0.00230 / −0.00269 | 14% / 3% |

For reference: deck bypass costs +1.25% / +1.11% (curve / instant), and the deck reset-each (K = 1) costs +5.09% / +13.54%.

How random groups differ from real decks:

| grouping | groups | answered events per group (p10 / 50 / 90) | distinct review days per group | mean gap between a group's consecutive events, days (p10 / 50 / 90) | event-weighted mean gap |
|---|---|---|---|---|---|
| real decks | 14,916 | 8 / 108 / 884 | 1 / 5 / 84 | 0.00 / 0.25 / 4.14 | 0.27 |
| random, seed 0 | 14,916 | 14 / 125 / 924 | 9 / 62 / 260 | 0.97 / 6.30 / 34.5 | 1.30 |
| random, seed 1 | 14,916 | 14 / 125 / 917 | 9 / 63 / 260 | 0.95 / 6.22 / 34.5 | 1.30 |
| random, seed 2 | 14,916 | 14 / 125 / 923 | 9 / 63 / 260 | 0.99 / 6.27 / 33.7 | 1.30 |

These statistics were recomputed from the scorer's own frame (`get_rwkv_data` with deleted cards `neighbour`) using the scorer's mapping rule. Preservation of each deck's card count was asserted. They are **not a side output of the replays**; the replays did not record them. On average 68% of a user's cards move to another group (all three seeds).

**Measured facts.**

- Random groups cost +0.6% on the instant head, with a CI that excludes 0, and are not distinguishable from C0 on the curve head (CI includes 0). Both are much smaller than the deck bypass or reset effects.
- The three seeds agree within 0.02 percentage points.
- Random groups change the deck stream's temporal structure strongly. A median group spans 62 review days instead of 5, and the event-weighted gap between a group's consecutive events is 1.3 days instead of 0.27.
- As the design states, the loss change cannot be attributed to the loss of meaningful grouping alone. Preset grouping, the preset id and the `deck_id_is_nan` / `preset_id_is_nan` flags keep their real values in both forms.

**Secondary form ≈ primary form.** The per-user loss sums differ in 183 of 200 users, but by at most 9e-5 LogLoss per review. The code explains why: an id enters the model only as a random code drawn per distinct id at batch preparation (`rwkv/prepare_batch.py:28-47`). That code marks which rows share an entity within a sample and carries no identity across samples. Replacing deck ids with group ids therefore changes only which rows share a code, and those rows are already the group's rows.

## Limitations

- **Sample.** This is a 200-user pilot drawn from the 723 fit users of the 732 set, so it is not disjoint from the EX01/EX03 evaluation users. It covers one model: release Small, `w8+s8` (int8 state emulation), show-time inputs.
- **Hardware.** Each user's replays all ran on one fixed GPU. This removes hardware drift from within-user differences, but the pooled results mix two GPUs.
- **Interventions are out of distribution.** Bypass, resets and random groups were never seen in training. Every effect includes the model's response to that.
- **Slice CIs.** Shapley shares by slice have CIs in the JSON. Shares are suppressed only when v(N)'s CI includes 0, which did not occur in any slice.
- **Position analysis.**
  - The q ≥ 1 / q = 0 split is supplementary and was not registered.
  - Placing the curve's p = 256 (K = 256) in the 64-255 bin is a reporting choice, stated here.
- **Random-deck diagnostics** were recomputed, not recorded by the replays.
- **Not run:**
  - mean-state and donor-state substitutions (deferred by design: they need the recurrent scoring path and a reference population);
  - a sliding last-K window (the reset curve is not a look-back);
  - any retraining.

## Missing evidence

- Nothing separates boundary disruption from the loss of recent information at early positions, or slow-settling state statistics from long-horizon information at late positions; see "What position since reset can and cannot separate". The intended controls (mean-state and donor-state) are specified in the design but not implemented.
- There is no per-replay record of the deck-stream sequence lengths. The diagnostics above are a recomputation.
- The training sample construction (whether training histories start mid-stream from a zero state) was not examined. It bears on the user-stream instant peak.
