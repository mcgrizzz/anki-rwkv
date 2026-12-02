# EX02: what each stream contributes, separating its computation from its history

Pre-registered design, committed before any EX02 code or replay runs. Author: mcgrizzz (fork of JSchoreels/anki-rwkv), with an AI agent (Claude). Designed 2026-12-01 with the fork owner's review. Descriptive measurement; no adoption go rule. Approved compute: at most 6.2 GPU-hours (stage 1 is reported before stage 2 starts). Model: release Small two-head (SM118, `master.pth` b4fe1175...), `w8+s8`, show-time inputs, deleted cards `neighbour`, scorer 05c20ad5 + opt-in EX02 hooks. Users: SM143's pinned pilot (`users-pilot.json` on branch `sm143`, 200 users drawn with `random.Random(143)` from the 723 fit users of the 732 set, sorted; copied as `users-pilot.json`; sha256 of the sorted id list 5c9675aa76386641...). GPU per user: `gpu-by-user-ex02.json`. Every run is a full replay of each user's history from the start; C0 is the unmodified replay.

## Facts of the code this design relies on (05c20ad5)

- The five streams (card, deck, note, preset, user, in the order of `architecture.py`) run in sequence: stream i gathers its rows from the current x, its output replaces x, and stream i+1 gathers from that. A stream's output already contains its residuals (`in + out` in the time and channel mixers), so it is y = x + δ.
- Each entity (one card, deck, note, preset, or the user) is one sequence in `review_th` order. A query row (prediction for the next answer) sits just before the answered row of the same `review_th`, has `skip = True`, has the answer columns zeroed, never updates the WKV state (`where(skip, state, next)`) and is never used as a token-shift source (the shift select points at the last answered row). A sequence's first row shifts from itself.
- WKV state (and the int8 state emulation's state and counter) starts at zero for every sample; nothing persists between samples.

## Interventions (per stream s, each a separate full replay)

1. **Bypass(s):** stream s is replaced by the identity (its output = its input x) on every row. Row alignment is kept by the existing gather/concatenate; later streams receive x without s's δ. This removes both s's computation and its history.
2. **Reset-each(s) (= K = 1 below):** s keeps its computation but its recurrent state is reset before every answered event in its scope, so every query reads a fresh state: s contributes its per-row computation with no history.
3. **Reset-period curve, K ∈ {1, 4, 16, 64, 256, unlimited}:** s's sequences are cut into consecutive pieces of K answered events (counting only answered events in s's scope: the card's answers for the card stream, all the user's answers for the user stream); each query row goes with the answered event it precedes. Each piece starts from a fresh state: zero WKV state in every layer, both token-shift vectors restarted (the piece's first row shifts from itself, the model's own start-of-sequence rule), the int8 emulation's counter restarted. Query rows never advance the counter or mutate state (already so in the code). Unlimited = C0. This removes recurrent history only: the explicit historical input features (intervals, counts, workload and the other per-row inputs) keep their original values, as do labels and review identities. A query in a piece sees between 0 and K−1 earlier answered events of its scope, so this is a **reset-period curve**, not a last-K-review look-back (that would need a sliding window and is not run). Implementation: a grouping key for stream s only (entity, piece index), applied after the data is prepared; the id-based input encodings and every other stream are unchanged.
   **Reset-boundary fixture (must pass before any reset replay):** a small synthetic history with interleaved query/answer pairs across several cards, decks and notes, run through the real batch preparation and model on the scoring GPU:
   - the reset falls before the query row that belongs to the first answered event of a piece;
   - no layer's WKV recurrence or token-shift input references a row of the previous piece (checked on the gather and shift-select tensors and by perturbing the previous piece's inputs: the piece's outputs must not change);
   - query rows stay read-only: they never change state and are never another row's shift source;
   - K = 1 equals an independent event-by-event implementation (each answered event and its query run as their own one-event sequence for stream s);
   - unlimited K reproduces C0 rows exactly;
   - feature values, labels and review identities are unchanged by the regrouping.
4. **Random deck groups:** the deck stream's grouping is replaced by fixed random groups: the user's cards are permuted across the user's decks with each deck's card count preserved, one card → group map per seed, fixed for the whole replay; seeds 0, 1, 2 declared now. Review events are never regrouped individually. Primary form: grouping only (the deck-id input encodings keep the real ids); secondary: grouping and encodings both from the random groups. Preset grouping unchanged.
   Limitations, stated with the result: preserving each deck's card count does not preserve its review count, sequence length or activity pattern, so a loss change can come from those changes as well as from losing meaningful grouping; the replay reports the change in deck-stream sequence lengths (answered events per group) and per-group review-day patterns against the real decks. Inputs other than the deck id also depend on real deck membership: the preset id (and so the preset stream's grouping) comes from the deck table, and the `deck_id_is_nan` / `preset_id_is_nan` flags are deck properties; they keep their real values in both deck arms, so even the secondary arm (random ids) is not a fully consistent synthetic-deck model. The deck randomization stays a descriptive intervention.

**Coalitions (Shapley):** for every subset S of the five streams, one replay with the streams outside S bypassed (32 replays, including C0 = all kept and the all-bypassed model).

## Staging

- Stage 1 (controls): C0; Bypass(s) × 5; Reset-each(s) × 5 = 11 replays. Reported before stage 2 starts.
- Stage 2: the remaining 26 coalitions; the reset-period curve K = 4, 16, 64, 256 × 5 streams = 20; random deck groups 3 seeds (primary form) = 3. Then the secondary deck form (3) if stage 2 finishes inside the authorized compute.
- Not run now (specified first, see below): mean-state and donor-state substitutions.
- Dropped from the causal analysis: unrestricted within-stream order shuffling (it can expose later answers to earlier predictions). Not run.

## Measurement

- Per replay and user, from the scorer rows and a per-review prediction dump (local only): benchmark LogLoss sums for the curve and instant heads, label counts, within-user AUC, and the same sums per slice.
- Effect of a replay vs C0: Δ% = 100 (Σ_u L_u − Σ_u L0_u) / Σ_u L0_u, review-weighted, per head; paired user bootstrap, 2,000 resamples, seed 0, 95% percentile CI.
- **Shapley values.** Players: the five streams. Coalition value per head: v(S) = L(∅) − L(S), where L(S) is the summed benchmark LogLoss over all benchmark reviews of the 200 users in the replay that keeps S and bypasses the rest (so v(∅) = 0, v(N) = the full model's improvement over the all-bypassed model). φ_s = Σ_{S ⊆ N∖{s}} |S|! (5 − |S| − 1)! / 5! · (v(S ∪ {s}) − v(S)) (the standard Shapley weights; Σ_s φ_s = v(N)). Reported per head in LogLoss per review and as a share of v(N). Because v is a sum over users, φ is too, so the CI comes from the same paired user bootstrap (all 32 coalitions resampled together).
- Contributions can be negative and shares can exceed 100% (streams can interact); both are possible outcomes, not failures. Normalized shares are suppressed when v(N) is near zero (when its 95% CI includes 0). Interpretation, stated in the result: attribution of the release model's loss under this bypass intervention (later streams see x without s's output), not intrinsic stream importance, and not evidence that a retrained model could drop a stream.
- Slices for every quantity: users by history length (terciles of review counts) and reviews by the card's answer number (1-3, 4-16, 17-127, 128+), plus same-day re-reviews and reviews right after a lapse (as in EX01).

## Secondary corruption controls (to be specified before any implementation)

Mean-state and donor-state substitutions are not a clean test of personalization (an averaged state is not a state the model ever produces; a donor's state comes from another history). Before implementing them the design must fix: the reference population (proposal: 200 users from the gate tier's training users, disjoint from every EX evaluation set); matching by stream scope and approximately by history length (state after n answered events in that scope, n in log2 bins); read-only at prediction time (the substituted state feeds only the query row's output; real writes continue) vs persistent; and the exclusion of future information (reference states built from the reference users' histories only, never from the evaluated user). They also need the recurrent (state-carrying) scoring path, since the parallel path never materialises states.

## Hardware assignment

Each user is assigned to one GPU (0 or 1; split once, alternating within history-length deciles, pinned in a file) and every replay of that user (C0, coalitions, resets, random groups) runs on that GPU with the same numerical configuration (scorer commit, `w8+s8`, memory fraction, batch rules). EX01 showed deterministic but hardware-dependent drift in quantized recurrence; this keeps it out of within-user differences and Shapley contributions. (EX01 itself scores each model's whole set on one GPU.)

## Compute (estimate; GPUs 0 and 1, users split between them as above)

The 200 pilot users have 11,771,250 reviews (27% of the 732 set's 42.8M; the largest user 531,091). Small scores the 732 set in 15.7 min here, so one replay is about 4.3 GPU-min (about 2.2 min wall with the users split over two GPUs). Bypass replays should be faster; small-K reset replays create many short sequences and may be up to about 1.5× slower (to be measured in stage 1).

| Step | Replays | GPU-hours | Wall time |
|---|---|---|---|
| Reset-boundary fixture, bypass smoke | - | under 0.1 | 0.2 h |
| Stage 1: C0, Bypass × 5, Reset-each × 5 | 11 | 0.8-1.1 | 0.4-0.6 h |
| Stage 2: 26 coalitions, reset curve 20, random decks 3 (+3 secondary) | 49-52 | 3.5-5.0 | 1.8-2.5 h |
| **Total** | 60-63 | **about 4.4-6.2** | **about 2.4-3.3 h** |

Per-review dumps for the slices: about 0.2 GB per replay, local only.

## Amendment A1 (2026-12-01, before any measurement replay): Small's interleaved execution

Approved by the fork owner. The interventions, metrics, user set, GPU-per-user assignment and the 6.2 GPU-hour budget are unchanged; this corrects the architecture description and the bypass definition, and adds scorer-parity checks.

- **Correction.** "Facts of the code" above describes the sequential stream loop. That is the Big (fork) path. The release Small (and Tiny) models enable `interleave` (`expertium/variants.py`, w64): round r runs layer r of every stream that is deep enough, in hierarchy order, and each layer step gathers the stream's rows from the canonical x, applies one residual layer (in + δ) and scatters the rows back (`VariantSrsRWKV._interleaved_streams`). Small's depths are card 2, deck 4, note 1, preset 3, user 3: 13 layer steps, card0 deck0 note0 preset0 user0 | card1 deck1 preset1 user1 | deck2 preset2 user2 | deck3. v0 (value residual) stays stream-local. So a stream has no single output: each of its layers adds its own δ at its place in the schedule, and later layer steps of every stream see the δs already added.
- **Bypass(s) removes every interleaved layer step belonging to s** (all of s's residual branches, as SM130's depth cuts drop whole residual branches); every later layer step of any stream sees x without them; rows stay aligned (canonical order). Coalitions bypass the layer steps of every stream outside S; kept streams' steps keep their places in the schedule. Shapley values are attributions under this intervention.
- **Reset pieces** apply to every layer step of s (all of s's layers use s's gathers, token-shift selects and skips).
- **Checks through the active path (in addition to the fixture, before any measurement replay):**
  - the fixture (A-D) is rerun on GPU 0 and GPU 1 with the model executing Small's interleaved path;
  - E: through the real scorer (`scripts/small_model_heldout.py`, `w8+s8`, show-time inputs, int8 state path on CUDA) on 4 pilot users per GPU, unlimited K (`EX02_RESET=<stream>:10^9` for each of the five streams) gives rows identical to the unmodified scorer (the EX01 scorer tree without the EX02 hooks), every field except timing and provenance; the EX02 tree with no EX02 variable set gives identical rows too;
  - F: a bypass smoke through the real scorer (each single-stream bypass runs, scores every user, and changes the rows).
  Fixture success alone is not taken as scorer parity.

## Amendment A2 (2026-12-01, after the stage 1 report, before any stage 2 replay): position since reset, and wording

Asked for by the fork owner after stage 1. Stage 2's replays, users, GPUs and every stage 1 rule are unchanged.

- **Why.** Stage 1's reset-each penalties were large: card +149%, note +66%, user +14% on the curve head. A reset can hurt in two ways:
  - boundary disruption: a fresh, zero state is out of distribution for the layers that read it;
  - sustained history loss: the stream lacks the information its history would carry.

  Under reset-each, both happen at every answer, so stage 1 cannot separate them. The reset-period curve can, if its effects are reported by **position since the last reset**: positions right after a boundary carry both costs, later positions in a long piece mostly the remaining history loss.
- **Position.** Defined for reset stream s and period K, per benchmark review. The rank r of an answered event is its index among the answered events of its stream-s entity (the card for the card stream, the user for the user stream, ...).
  - The instant head's query at review i reads a state built from p = r_i mod K earlier answers of its piece.
  - The curve prediction scored at review i was made at the card's previous answer j, after p = (r_j mod K) + 1 answers of j's piece, j included.
  - Ranks come from an opt-in side output of the scorer's grouping (`EX02_RANK_DIR`, scorer-ex02 `881ac35c`). It writes `review_th` and the rank of each answered event, and changes nothing else.
- **Report.** For each reset stream and K ∈ {1, 4, 16, 64, 256}, Δ% vs C0 per head with the paired user bootstrap, by position bin: 0, 1, 2-3, 4-7, 8-15, 16-63, 64-255 (the bins up to K − 1; the curve head's positions run 1..K). Stage 1's K = 1 replays are the reference (instant position 0, curve position 1).
- **Check before reading.** Ranks are written only as a side output: a K = 1 reset replay on the 4 check users of each GPU, with `EX02_RANK_DIR` set, must give rows identical (check E rule) to the same replay without it.
- **Wording kept throughout the report.**
  - Every quantity is a dependency of the release model under an intervention, not intrinsic stream importance.
  - A large reset penalty shows that the model depends on that stream's state being in distribution. It does not show that the stream carries that much useful information.
  - Bypass and Shapley values carry the stage 1 interpretation: attribution under bypass, not evidence that a retrained model could drop a stream.
