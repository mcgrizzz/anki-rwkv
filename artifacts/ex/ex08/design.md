# EX08: a Small curve adapter reading intermediate representations (matched continued training from SM195 th-ctl)

Pre-registered design. It is committed before any EX08 training, scoring or proof result. Author: mcgrizzz (fork of JSchoreels/anki-rwkv), with an AI agent (Claude), 2026-12-04, following the owner's specification after EX07.

**Question.** In the Small two-head model, can a small, zero-initialised curve adapter lower held-out curve LogLoss by at least 0.05% against an ordinary matched continuation, without an instant-head regression? If so, does it help specifically because it can read **intermediate** representations, or would the same capacity reading only the final representation do as well?

**Unchanged:** the instant head's computation, the recurrent state and its codecs, the stored curve parameters per card (9 floats), the training recipe. **No integration, no PR.** Fork code in this experiment is test-only (parity and cost measurement).

## 1. Overlap audit (done before this design)

Searched: upstream `docs/decisions/DECISIONS-full.md`, `pages/data/factory.json`, the docs of `upstream/main`, `ideas-1123`, `expertium-catch-up`, `sm200`, `sm201`, and our EX01-EX07.

- **SM117 / SM119 / SM138 / SM200 (answer-time heads).** The closest "capture" code (`scripts/sm117_head.py`, `Capture`, `Frozen`). It reads the layer-normalised (no affine) residual after the input encoder and after each layer **round**, plus the instant head's hidden layer, at the **query** rows. It trains an answer-time head on a **frozen** trunk. It is not a recall-curve readout, does not read the update rows that produce the per-card curve, and does not fine-tune the trunk. Reused here: the canonical-row alignment of `_interleaved_streams` (x stays in canonical row order, so a tap at any step aligns with the head's rows) and the no-affine layer norm of each tap.
- **SM189 / SM195 (top-down write-back).** Writes upper-layer context back into the card and note **states** (the recurrence), +85,136 parameters. On Small two-head (SM195) the curve "does not move" (not worse) and instant gave −0.019%. This is the closest experiment on the question "does upper-layer information help Small's curve", but through the state, not a readout; it is not equivalent.
- **Others** (GRU/power curve head, curve-loss weight, grade-order hinge, ahead residual, state formats): none reads intermediate representations for the curve.

**Conclusion: no substantially equivalent experiment exists.** EX08 proceeds.

## 2. Start checkpoint and deployment codec (verified)

- **SM195 th-ctl**: Small two-head (w64, 13 layer steps, session inputs, 98 inputs) + one extra continued-training pass. Pinned `master.pth` sha256 `73eebab2a72a4e862798f2091416ad850513f5381d9b6cac27446ec18dc7557f` (1,460,301 bytes), identical in `scripts/sm117_head.py` (upstream `sm200`) and the fork package manifest (`JSchoreels/anki` branch `next-family`, `qt/aqt/rwkv_inference/sm195th/manifest.json`).
- **The original file is not available on this server** (it lives in the upstream owner's workspace). EX08 rebuilds it from the fork package's `weights.f32.bin` (sha256 `7e832af0…`, equal to the manifest's entry): 420 named tensors, the same names, shapes, order and dtype as `variants.build("w64")`, 332,279 parameters; saved by `torch.save` as SM195's trainer does, **1,460,301 bytes = the pinned size**. Its sha256 is `4459f9c9af46f5f18df832f89362003b77359d54dd82d2677bbadc1a41d5f50f`, not the pinned one: torch writes a per-file `serialization_id` (a hash of the record names with the platform's `std::hash`, plus a CRC), which differs between the upstream Windows build and this Linux build. The file hash therefore cannot be matched without the original file.
- **Functional verification (gate G0, first GPU step):** the run tree's scorer with the rebuilt checkpoint must reproduce SM195's committed `th-ctl` rows (`sm195-rows-732.jsonl`, branch `sm195`) at REF and F6 on users 2388, 4676, 1712 within SM195's tolerance (REF 3e-6 per user, 1.5e-6 on the mean; F6 3e-4 per user, 1e-4 on the mean). If G0 fails, EX08 stops before training.
- **Deployment codec:** the fork's next family runs Small from `sm195th/weights.f32.bin` with int8 per-channel weights, and its profile default state format for Big and Small is **F6 = `w8+lr2.16.4q6x8`** (low-rank card/note state, rank 2 below 16 answers then 4, int6 factors, int8 shift vectors; `docs/rwkv-next-family-2026-12-03.MD`). REF = `w8+s8hx8` is the research reference format. EX08 scores both.

## 3. Where the per-card curve comes from (traced)

- **Rows.** Each review has an update row (the answer: `skip` = 0, state committed) and a query row (`is_query` = 1, nothing committed). The per-card curve is produced by the **update row** of the card's latest answer. Its label is the card's next review: the recall outcome ("not Again") at the show-time elapsed seconds `floor(max(elapsed − duration/1000, 0))`.
- **Head input.** x after all 13 layer steps → `prehead_norm` → (training: `prehead_dropout`) → `head_w` (64 → 64, ReLU, LayerNorm, dropout 0.1, 64 → 128) → `gru_w/s/d` (3 power curves). The instant head reads the same `prehead_norm(x)` through `head_p` at the query rows.
- **Training:** `VariantSrsRWKV.get_loss`; curve BCE on rows with `(1 − is_query) · has_label` (the update rows) at `label_elapsed_seconds`.
- **Scoring:** `scripts/small_model_heldout.py` scores `p_curve` of the update rows at the actual elapsed time (the "ahead" benchmark), and `p_imm` on the query rows.
- **Fork (`next-family`, `rslib/src/rwkv/engine.rs`):**
  - `review_features` runs `feature_mlp`, `layer_steps`, `prehead_norm`, then `curve_head`, which produces (w, s, d), and `button_probabilities_head`.
  - **Answer:** one `review_features` call with state commit. The curve is cached per card.
  - **Show time:** four simulated answer rows (`simulated_answer_input`, through `review_many_borrowed` / `review_curve_with_decoded`), then the interval search on each curve.

The CPU proof P6 checks this alignment on real batches.

## 4. Arms (one checkpoint, one recipe, three models)

| Arm | Architecture key | What it adds |
|---|---|---|
| **C1 ordinary continuation** | `w64` | nothing: SM195's control recipe from SM195 th-ctl |
| **AF final-only adapter** | `w64-ex08f` | adapter reading the final representation only |
| **AT tap adapter** | `w64-ex08t` | adapter reading the shared representation after the last layer step of each stream |

**Adapter** (`expertium/model/variant_model.py`, opt-in by architecture key; every other key builds exactly as before):

- δ = fc2(ReLU(fc1(concat_k LN₀(x_k)))), where LN₀ is layer norm without affine parameters.
- δ is added to the curve head's input only: `head_w(h + δ)` with h = `prehead_dropout(prehead_norm(x))`. The instant head keeps `head_p(h)`.
- **Taps** (`ex08_taps`, layer-step indices into the schedule `card:0, deck:0, note:0, preset:0, user:0, card:1, deck:1, preset:1, user:1, deck:2, preset:2, user:2, deck:3`):
  - AT reads the last occurrence of each stream, in stream order: card:1 (step 6), deck:3 (step 13, the final step), note:0 (step 3), preset:2 (step 11), user:2 (step 12). That is 5 × 64 = 320 inputs.
  - AF reads deck:3 (step 13, the final representation), 64 inputs.
  - x_k is the shared residual in canonical row order right after step k, the same rows the head reads.

**Sizes and cost:**

| Arm | Bottleneck | Parameters | Multiply-adds per row |
|---|---|---|---|
| AF | 64 → 96 → 64 | 12,448 (+3.75%) | 12,288 |
| AT | 320 → 32 → 64 | 12,384 (+3.73%) | 12,288 |

- The two adapters cost the same; the layer norms add 1 vs 5 × 64 normalisations.
- Bytes per card: +0, since the cached curve is still (w, s, d).

**Initialisation:**
- fc2 weight and bias are zero, so δ = 0 and step 0 is the base model exactly.
- fc1 bias is zero. fc1 weight is drawn U(±1/√fan_in) from a private generator (seed 8).
- Construction restores the global RNG, so dropout draws are the same as the base model's.

## 5. Training recipe (identical for all three arms)

`scripts/ex08_train.py` = SM195's `scripts/sm195_train.py` with arms ctl / fin / tap (29 changed lines; ctl is SM195's control path, proof P7). Each arm uses the same settings:

- **Start and data:**
  - start = the rebuilt SM195 th-ctl;
  - `--arch w64 --loss both` (the stock two-head loss: curve, raw curve, instant and the curve head's regularisers; hard labels, no teacher);
  - session inputs (`SM179_INPUTS=session`, `PYTORCH_JIT=0`);
  - users = the 5,000 gate training users of `tiers.json`, in `random.Random(2025)` order;
  - each user's first 40,960 reviews (SM195's cap), show-time `e2s-query` inputs, deleted cards `neighbour`.
- **Phases:**
  - Phase A: 500 users, trunk frozen.
  - Phase B: the 5,000 users reshuffled, with the trunk.
- **Optimiser:**
  - 2,750 AdamW steps (one per 2 users), betas 0.9 / 0.99, eps 1e-8, weight decay 1e-4, joint gradient-norm clip 1.0.
  - Learning rates: lr_new 1.5e-3, head 2.5e-4, trunk 1.4e-4, with SM195's schedules.
  - The adapter is the "new" group (SM195's writer group), trained in both phases.
  - Seed 2025 (batch seed 2025 + user, + 10,000 in phase B).
  - BF16 compute copy of an FP32 master.
- **Exposure, matched:** one pass of 5,500 user passes (about 150.5 M reviews), the same order, seeds and schedule in every arm. The arms differ only in the adapter.
- **Arm differences beyond the adapter:** the adapter's gradients enter the joint clip norm (as SM195's writers did). Training is not bitwise reproducible after step 1 on the GPU in any case.
- **Training users and Big's reserved cohorts:**
  - The gate training users are Small's own training users, and the base model was trained on them.
  - 382 of them are in Big's S cohort and 605 in Big's C cohort (EX05). Training a Small model on them does not score them and does not involve any Big model.
  - **No S, C or reserved Big user, and no sealed final-test user, is scored in EX08.** The sealed final-test users are not in the training users (0 overlap).

## 6. Proofs (before training; CPU unless stated) and GPU smoke

| | Proof |
|---|---|
| P1 | **Flag off = stock.** The run tree with the EX08 code, building `w64`, gives every head output, the loss and every gradient bitwise equal to the unmodified run tree (2 users, train and eval mode) |
| P2 | **Step zero = base.** AF and AT at their initialisation give every head output, the loss and every base-parameter gradient bitwise equal to `w64` (2 users, train mode with the same seed, and eval mode). Building them leaves the global RNG state and every base tensor unchanged |
| P3 | **Taps.** Each stored tap equals an independent per-step recomputation of x after that step (bitwise), and each tap is the last step of its stream |
| P4 | **Curve only.** With fc2 set to non-zero values, the curve outputs change, and the instant logits are bitwise unchanged |
| P5 | **Causality.** With a non-zero adapter, perturbing every input row after a cut leaves every output before the cut bitwise unchanged |
| P6 | **Row alignment.** On a real batch, the curve-labelled rows are update rows; their label time is the card's next review's show-time elapsed seconds |
| P7 | **Trainer.** `ex08_train.py --arm ctl` and SM195's `sm195_train.py --arm ctl` save bitwise equal `master.pth` (2 users, both phases, CPU). `fin` / `tap` smokes run, and fc2 is non-zero afterwards |
| P8 | **Scorer.** The scorer builds AF / AT from their architecture key. Its w8 weight list includes the adapter's linear weights. With a non-zero adapter, its CPU fp32 curve and instant LogLoss equal the model forward's within 1e-6 |

**GPU smoke** (first tickets, any failure stops the launcher):
- G0: the checkpoint reproduction (§2).
- G1: the scorer at REF and F6 with AF / AT at initialisation gives C0's rows on 3 users, within SM195's zero-gate tolerances.
- G2: training memory and speed for each arm on the longest gate user at 40,960 reviews.

## 7. Screen (registered; the 732 set)

- **Set:** `eval-users-732-fit.json` (sha256 `17092f6f…`, 723 scored users), disjoint from the training users.
  - **Previously examined:** every upstream SM decision since SM72s, including SM195 and SM197 for this base; EX01, EX03 and EX04 screens.
- **Scoring:** C1, AF and AT, each at REF (`w8+s8hx8`, with `--dump-scope all` dumps) and F6 (`w8+lr2.16.4q6x8`).
  - The scorer settings are SM195's: `--inputs e2s-query --split-existing --deleted-cards neighbour --nonfinite-rows --prior-buckets 0,1,3,5,9,16,32,128,300,1000`, with session inputs.
- **Statistic** (SM195's): Δ% = 100 × (Σ users LogLoss × reviews of the arm / the same of the comparator − 1), on the benchmark rows. Paired user bootstrap, 2,000 draws, `default_rng(0)`, 95% CI. Rule users are those with a finite row for both models on both heads and equal benchmark sizes.
  - **Pending** if fewer than 720 rule users remain at either format.

**Rules for each adapter arm X ∈ {AF, AT}, against C1:**

- **Curve passes (primary):** curve Δ% ≤ −0.05% with CI upper < 0 at REF, **and** the same at F6 (the deployment codec).
- **Instant guard:** instant Δ% CI upper ≤ +0.05% at REF and at F6.
- **X passes the screen** iff the curve passes and the instant guard holds.

**Paired comparison AT vs AF** (computed whatever the outcome): curve and instant Δ% of AT against AF, at REF and F6.

- **Intermediate access is supported** iff AT passes the screen, **and** AT vs AF curve Δ% ≤ −0.05% with CI upper < 0 at REF, **and** CI upper < 0 at F6.

**Which arm is worth pursuing (the simpler model wins unless intermediate access is supported):**

| AF passes | AT passes | Intermediate access supported | Arm to pursue |
|---|---|---|---|
| yes | yes | yes | AT |
| yes | yes | no | **AF** (simpler: final representation only) |
| yes | no | (no) | AF |
| no | yes | yes | AT |
| no | yes | no | AT. Its advantage over AF is not established, so intermediate access is not shown |
| no | no | (no) | none |

- **"Worth pursuing"** means a candidate for the registered confirmation, which runs only with the owner's go-ahead. It is not adoption.
- **Confirmation (registered, not run in this step):** the 765 decisive users (`users-decisive.json` = EX01's `users-heldout-small-tiny.json`; previously examined in SM185/189/195/197 and EX01; disjoint from the 732 set and the training users), same rules, nothing refitted.

**Reported without a rule:**
- C1, AF and AT against the base (SM195's committed th-ctl rows, valid only after G0 passes), i.e. what the continuation itself does.
- Per-user share improved; within-user curve AUC.
- From the REF dumps, curve Δ% by slice: elapsed < 1 h / same day / 1-7 d / 7-30 d / > 30 d, post-lapse, card answer count 1-3 / 4-16 / 17-127 / 128+.
- Training loss curves of the three arms; adapter output norms ‖δ‖ / ‖h‖ at the end of training.

## 8. Fork parity and cost (test-only; after training; both adapters, whatever the screen says)

A test-only branch of the fork's `next-family` (`sm195th`) loads the adapter weights from a side file, records x at the tap steps in `layer_steps` (and in the bulk replay path), and adds δ before `curve_head`. Nothing is integrated.

- **Step-zero identity:** with fc2 = 0, every output (curves, intervals, button probabilities, states, cache bytes) is bitwise equal to the unmodified branch.
- **Trained parity:** with each trained adapter, the fork's curve parameters and `p_curve` match the PyTorch fp32 forward of the same checkpoint on two users within the package parity tolerance (max |Δp| ≤ 1e-5 at fp32 weights).
- **Cost** (same harness, unmodified vs AF vs AT, same CPU, repeated, median):
  - four-button show-time latency;
  - live-answer latency;
  - stored bytes per card and runtime cache bytes (expected unchanged);
  - parameter bytes.

## 9. Claims

**A pass shows:** under this matched one-pass continuation, the adapter lowers curve LogLoss on the 732 set by the registered amount, at both formats, without an instant regression. AT vs AF separates intermediate access from added capacity at equal size and cost.

**It does not show:**
- the effect under the release cool-down recipe;
- the effect on other sizes;
- retention or workload effects;
- generalisation beyond one training seed and order (SM191: seed noise of a one-pass continuation about 0.0075% instant on Tiny; curve noise not measured);
- that another tap set or injection point would not do better (one tap set, one injection point, one bottleneck per arm; no search).

## 10. Compute (GPU 0 / GPU 1 only, when the owner clears them; estimate)

| Step | GPU-hours |
|---|---|
| G0-G2 smoke | 0.3 |
| 3 trainings (about 70-90 min each) | 4.0-4.5 |
| Screen scoring (3 arms × REF + F6) | 1.8 |
| **Total** | **about 6.5; cap 9** |

## Amendment A1 (2026-12-04, after G0 failed, before any EX08 training or arm score)

**What happened.** G0 compared the rebuilt base with SM195's committed th-ctl rows on 2388, 4676 and 1712.
- REF: 2388 is exact and 4676 is within 1e-6. Instant is within 1e-6 for all three users. The **curve of user 1712 differs by 1.4e-5**, against a 3e-6 tolerance.
- F6: passes (largest difference 6.3e-5, against 3e-4).

**Diagnosis** (`gpu/g0-diagnosis/`):
1. This GPU is deterministic: two reruns of the rebuilt base are bitwise equal to the first run.
2. The release Small SM118, scored from its **original** `master.pth` in this tree and on this GPU, differs from upstream's committed SM148 REF rows on the same users. User 1712 differs by 2e-6 on the curve and 3e-6 on instant, so cross-platform differences of this order exist with a known checkpoint.
3. The rebuilt tensors are bitwise the package's `weights.f32.bin`. Its manifest records upstream's PyTorch(`master.pth`)-vs-package parity at fp32 on real users as ≤ 1.3e-6.
4. The inputs follow upstream's layout: the answer-time export as the training dataset, and `review_time` from the show-time export (`anki-revlogs-10k-id` at `93a7e824…`, via `SM179_TIME_DATA`).

The discrepancy is consistent with cross-platform GPU numerics in the int8 state path, amplified by the curve head (SM195's design notes the same mechanism at 2e-6). It is not consistent with a different checkpoint, which would move instant too.

**Change (fixed before the calibration below is run).** G0 becomes a calibration on 23 users: the 3 smoke users plus 20 users of the 732 set drawn with `random.Random(8)` (`gpu/users-g0-calibration.json`).
- **Pass at REF:** the mean |Δ benchmark LogLoss| between the rebuilt base and SM195's committed th-ctl rows is ≤ 5e-6, and the maximum is ≤ 5e-5, on both heads. Against the 0.05% bar on a LogLoss of 0.3 (1.5e-4), that is 1/30 (mean) and 1/3 (maximum).
- **Pass at F6:** SM195's tolerance (3e-4 per user, 1e-4 mean).
- **Reported, no rule:** the release SM118 at REF on the same users against upstream's committed SM148 rows, as the platform reference.

Nothing else changes. All three arms start from the same rebuilt checkpoint and are scored on this platform, so the screen's comparisons do not depend on the cross-platform offset. Only the report-only "vs base (committed rows)" lines do, at this scale.

## Amendment A2 (2026-12-04, while AT was being scored, before the screen report ran; no arm comparison had been computed or read)

**Finding** (fork parity work, `fork/NOTES.md`):
- The app runs sm195th from `weights.f32.bin` at **float32 weights**. int8-quantised linears exist only in test builds, and nothing in the app reads `weights.int8.bin`.
- Its default state format resolves to the low-rank int6 codec, i.e. F6's state.
- §2's statement that the deployment uses "int8 per-channel weights" is therefore wrong. Upstream's F6 label `w8+lr2.16.4q6x8` combines int8 weights with the shipped state codec.

**Change:**
- **The registered rules are unchanged:** REF and F6 as in §7.
- **Added, report only:** C1, AF and AT scored at **`fp32+lr2.16.4q6x8`** (float32 weights with the shipped state codec, the app's configuration) on the 732 set. AF vs C1, AT vs C1 and AT vs AF are reported with the same statistic and CIs, with no rule.
- If this format disagrees in direction with the registered F6 verdict, the report says so.
