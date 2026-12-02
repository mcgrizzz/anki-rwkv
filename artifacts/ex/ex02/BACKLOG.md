# EX02 follow-ups: exploratory backlog (not scheduled)

Recorded 2026-12-02 after the independent review of EX02 stage 2. **Neither study is to be launched now.** EX02's measured results stay as reported ([stage2/REPORT.md](stage2/REPORT.md)). They are meant to inform later concrete model or compression experiments. The interpretations below replace those first proposed (in conversation) for these studies.

## B1. State substitution at reset points

**Motivating measurements (EX02 stage 2):**
- preset, user and deck reset penalties persist 64-255 answers into a piece (curve +2.0%, +0.60%, +0.40%);
- the user stream's instant penalty peaks 2-7 answers after a reset;
- card and note penalties are concentrated in the first answers after a reset.

All of these are conditional effects of the intervention (REPORT.md §3).

**What a substitution study could and could not show:**
- There is **no binary reading.** "Recovery means a distribution effect; no recovery means missing history" is withdrawn:
  - A **mean state** (a population average at a matched rank) may itself be unnatural: no real entity has it.
  - A **donor state** (another entity's state) may be incompatible with the recipient's inputs, its random id/day codes, and the other streams' states.
  - **Recovery** can come from useful prior information that the substituted state adds, not only from restoring a familiar distribution.
  - **Failure to recover** can reflect a poor transplant, not only missing history.
- **Required control:** any future implementation needs an **own-history restoration control**. Restoring the entity's own C0 state at the reset point must reproduce C0 exactly. That covers the WKV state, the token-shift vectors and the quantisation bookkeeping (int8 scales, carried-state precision). It shows the substitution mechanics are neutral before any foreign state is inserted.
- **Training-state exposure:** claims about which states the model saw in training must be limited to the training stages actually inspected. EX03 inspected only the release Small's final recipe stage (SM118's cool-down options: one lane per user, carry from the user's first window, `batch_chunks: 1`). Earlier stages (pre-training epochs, other `chunk_reviews` or lane settings) were not inspected, so "the model never saw a mid-history zero state" is not established for the whole training history.

## B2. Random deck groups matched on temporal structure

**Motivating measurement:** random deck groups cost +0.62% on the instant head (CI excludes 0) and change the deck stream's temporal structure strongly. The median group spans 62 review days instead of 5, and the event-weighted gap is 1.30 days instead of 0.27 (REPORT.md §4; these group statistics were recomputed, not recorded by the replays).

**Constraints on any future design:**
- **Matching time spans reduces only some temporal confounds.** The design must specify the temporal properties it matches and **audit** each of them for the real and random groupings:
  - review density: events per active day, and gaps between consecutive events in a group;
  - recency: time since the group's previous event at each review;
  - session structure: same-day clustering and the share of a group's events in multi-card sessions;
  - group size in answered events, not only in cards.
- **Retrospective intervention.** If group membership is chosen using a card's **future** activity (for example its full-history time span), the grouping uses information not available at prediction time. The study must then be labelled a **retrospective intervention**: it measures dependence on a constructed structure, not a deployable grouping.
- The preset grouping, the preset id and the `is_nan` flags stay real in such replays (as in EX02); the result cannot be attributed to grouping semantics alone.
