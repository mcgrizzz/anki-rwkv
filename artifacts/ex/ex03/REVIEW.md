# EX03 review package: learned per-stream output gates on a frozen release Small

This report is for an independent reviewer. It covers the design, what actually ran, the checks, validation and selection, results, and a critical assessment. It was prepared after the screen, from existing artifacts only. Nothing was retrained or rescored for it. The only new computations are CPU analyses of saved artifacts: `ex03_review_tables.py`, `ex03_scoreproof_recheck.py` and `ex03_a0_repro.py`. Evidence that does not exist is marked **MISSING**.

**Outcome in one line.** Neither arm passed the pre-registered screen. On the 732 set (723 users, 30.48M benchmark reviews), instant LogLoss changed by **+0.0017% [+0.0008, +0.0026]** for G1 and **+0.0044% [+0.0027, +0.0061]** for G2. The rule required at most −0.05% with the CI upper bound below 0, so both arms were slightly worse than the release model. Confirmation was not run, per the registered rule.

Repository: `https://github.com/mcgrizzz/anki-rwkv` (public fork of JSchoreels/anki-rwkv). Every link below is pinned to a commit hash. Links relative to this file point into the `ex03` branch commit that contains it.

Abbreviations:
- **RT** = run tree `local-ex03-run`, training at `52609629`. Training round 1 used `97529801`, see §2.7. Screen scoring used `ed66bdf3`.
- **GH** = `https://github.com/mcgrizzz/anki-rwkv`.

---

## 1. Design and provenance

### 1.1 Design, amendments and chronology

All times are EST, 2026-12-01/02. Commits are on branch `ex03` unless marked RT.

| Time | Commit | Event |
|---|---|---|
| 12-01 14:36 | [`2420262a`](https://github.com/mcgrizzz/anki-rwkv/commit/2420262a5a2c3b0713f52984827756d276580bd8) | Pre-registered design ([design.md](design.md)): arms, grid, selection rule, go rules, budget |
| 14:57 | [`daf186eb`](https://github.com/mcgrizzz/anki-rwkv/commit/daf186ebe3d19345262741cc8196540760ccf36d) | **A1**, before any EX03 code: gate per interleaved layer step, shared per stream |
| 15:12 | [`12f5e643`](https://github.com/mcgrizzz/anki-rwkv/commit/12f5e643934e601d669d95fd9d54e81e22ddf0a8) | **A2**, before any EX03 GPU work: export the SM91s2 replay KD cache for the 944 users; cap 12.2 GPU-h |
| 20:40 | [`c6b4f865`](https://github.com/mcgrizzz/anki-rwkv/commit/c6b4f86569db246b43348ac6003ab5792189223e) | **A3**, before the export: teacher-target provenance (residual-inclusive curve target), a record with no change |
| 20:42-20:43 | `e643fc68`, `6b33260c` | Export launcher (two GPUs, disjoint users) |
| 21:08 | RT [`c1593edb`](https://github.com/mcgrizzz/anki-rwkv/commit/c1593edb1b64379096bfe5d8101498c8eef0a190) | Gate code (opt-in `EX03_GATES`) |
| 21:27-21:28 | RT [`0ba34519`](https://github.com/mcgrizzz/anki-rwkv/commit/0ba34519a0e6faa636a02faf92111940197af61c), [`ba8b5817`](https://github.com/mcgrizzz/anki-rwkv/commit/ba8b5817d150bf669270939a863df83780020488) | Fixes found by the checks: gates kept float32, gate as a module function (TorchScript binding) |
| 21:28-21:31 | — | Proofs run on RT `ba8b5817` (§3.1) |
| 21:31:37 | RT [`97529801`](https://github.com/mcgrizzz/anki-rwkv/commit/97529801fb2f237b3609e77f2ad9e06f3b23bd43) | Cherry-pick: opt-in `RWKV_HOST_TUNING=skip`. Skips the Windows-only host placement and QoS; scheduling only |
| 21:32:30 | [`ff31f897`](https://github.com/mcgrizzz/anki-rwkv/commit/ff31f897038c542118a1e9e9115b79aecb416939) | Preparation, runner, proofs committed; training round 1 starts |
| 21:36:18 | RT [`52609629`](https://github.com/mcgrizzz/anki-rwkv/commit/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24) | Scorer-only opt-in `HELDOUT_USERS_FILE_ONLY`, for validation scoring; committed while round 1 trained (§2.7) |
| 21:40-21:44 | `1611c4ec`, `a3a54440` | Validation labels and selection pipeline; screen/confirmation pipeline and reports; gate-dump patch held back |
| 22:14 | [`45fd0daa`](https://github.com/mcgrizzz/anki-rwkv/commit/45fd0daa4c8db0e13bb3af9c91b6b7408b69cd12) | Teacher export CPU recompute verify complete |
| 12-02 00:28 | — | All 8 training runs complete |
| 00:48:43 | [`1e0ee3c9`](https://github.com/mcgrizzz/anki-rwkv/commit/1e0ee3c994ddc0a844a81dcfca9f4dc406ec3eb3) | Validation scoring and **frozen selection** ([selection.json](selection.json)), before any 732 scoring |
| 00:48:47 | RT [`ed66bdf3`](https://github.com/mcgrizzz/anki-rwkv/commit/ed66bdf3b0e8bde692a4b4fef476b8edd49cec30) | Gate-dump patch applied (scorer only, opt-in `EX03_GATE_DUMP`) |
| 01:31 | [`1a740490`](https://github.com/mcgrizzz/anki-rwkv/commit/1a740490cc6d3ae7ec525447ba0ece9f471356d8) | Screen results: go for none, so no confirmation |

Ordering checks:
- Each amendment precedes the work it governs.
- The selection commit precedes the first 732-set row: screen `rows-A0.jsonl` was written at 01:03.
- No 732-set or held-out scoring of any EX03 checkpoint happened before the selection was committed.

**Design-text error, found while preparing this report.** The design's "Precision and context" paragraph says that "a user with 16 or fewer windows has only lane starts, so training context is 32,768 reviews, not full history". That is wrong for the release recipe that actually ran. The recipe uses `batch_chunks: 1`, so it has **one lane** per user:
- Each update is one 32,768-review window.
- Every window after a user's first continues from the previous window's end state. That state is carried at deploy precision (int8 card/note, fp16 others) and detached.

So the **forward context is the user's full history**, and the **backpropagation horizon is 32,768 reviews**. Evidence:
- Updates equal windows: 2,570 updates against Σ⌈reviews/32,768⌉ = 2,570; with 16 lanes there would be 961 updates.
- `updates.jsonl`: user 7112 appears at offsets 0, 32768, 65536, …
- The code: [`gpu_r01_prefetch.py:56`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/scripts/gpu_r01_prefetch.py#L56) calls `strided_layout(windows, span // chunk)` with span = chunk.
- [`check_state_carry_lane1.py`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/scripts/check_state_carry_lane1.py) is the release's check of exactly this one-lane mode.

What ran is what the design intended ("the established training path, unchanged"). Only the description of it was wrong. The design's scope sentence for a no-go ("32,768-review training context") should read: full-history forward context through carried deploy-precision state, 32,768-review gradient horizon. Of the 944 training users, 485 (10.95% of reviews) fit in one window. The other 459 users' later windows all start from carried state.

### 1.2 Code revisions

| Role | Tree / commit | Notes |
|---|---|---|
| Stock scorer and trainer (proof reference) | `local-scorer-05c20ad5` @ [`3164a840`](https://github.com/mcgrizzz/anki-rwkv/tree/3164a84056ad44f61c015b73ab81eb41771680cf) | EX01's tree; the base of RT |
| EX03 run tree, training, round 1 (2 runs) | RT @ [`97529801`](https://github.com/mcgrizzz/anki-rwkv/tree/97529801fb2f237b3609e77f2ad9e06f3b23bd43) | `source_tree_sha256` da11e0d4… |
| EX03 run tree, training, rounds 2-4 (6 runs); validation scoring | RT @ [`52609629`](https://github.com/mcgrizzz/anki-rwkv/tree/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24) | `source_tree_sha256` 3fed9f58…; `implementation_sha256` dbcbb078… identical for all 8 runs |
| Screen scoring (A0, G1, G2) | RT @ [`ed66bdf3`](https://github.com/mcgrizzz/anki-rwkv/tree/ed66bdf3b0e8bde692a4b4fef476b8edd49cec30) | Adds only the opt-in gate dump |
| Teacher export | `local-scorer-05c20ad5` (A3) | float32 weights and state |
| EX03 scripts, launchers, results | branch [`ex03`](https://github.com/mcgrizzz/anki-rwkv/tree/ex03/artifacts/ex/ex03) | This folder |

Full diff of RT against its base (6 files, +118/−2): `git diff 3164a840 ed66bdf3`. Per-run provenance (commit, dirty flag, tree hashes) is in [review/provenance.json](review/provenance.json). All runs were recorded with `git_dirty: false`.

### 1.3 Checkpoints and data (server-local files, identified by hash)

| Item | sha256 |
|---|---|
| Release Small two-head `master.pth` (SM118; A0 and the backbone of every arm) | `b4fe1175d25a7e6abff70e87ac0af1f4d76db9622d54f7cb53196fbf35117eb6` |
| Teacher: release Big two-head `master.pth` (SM91s2) | `67ee8e9b0d0169733242c40646e0d2e5637845a25775762002ffc4e6396f9590` |
| Start checkpoint G1 (release + 5 zero gates) | `b54bad7c75dc544baffbd7c8f9e43431964d0ed5f9d95c0132f51eef6b0bd55e` |
| Start checkpoint G2 (release + 5 + 5×64 zero gates) | `b58816e9a5f6782fece54ce7ffc050c84080713bc2465434b92bce4710cb9388` |
| KD replay cache manifest (944 users, 67,310,687 reviews, 674 MB) | `5f4659f1d5f7d79c14e63afdf22628d6ba82049be534fa0b8b33b7bf75e4d619` |
| Dataset | anki-revlogs-10k revision `75299740cff05894ef42d7ad990666691efdd2da` |

The final masters of all 8 runs are hashed in [review/provenance.json](review/provenance.json). Checkpoints are not committed.

### 1.4 User splits

| Set | File | Users | sha256 | Use |
|---|---|---|---|---|
| Training | [users-train-sm171.json](users-train-sm171.json) | 944 (67,310,673 reviews after the trainer's 14-review trim of user 5599) | `15b416de…` | Gate optimisation |
| Internal validation | [users-val-ex03.json](users-val-ex03.json) | 100 (10 per history decile, `random.Random(303)`) | `9fc040c4…` | Selection only |
| Screen | [ex01 eval-users-732-fit.json](https://github.com/mcgrizzz/anki-rwkv/blob/ex01/artifacts/ex/ex01/eval-users-732-fit.json) | 723 | `17092f6f…` | Screen |
| Confirmation | [ex01 users-heldout-small-tiny.json](https://github.com/mcgrizzz/anki-rwkv/blob/ex01/artifacts/ex/ex01/users-heldout-small-tiny.json) | 765 | `acf38ccc…` | Not used (no screen go) |

The sets are disjoint by construction (design "Training"). Full hashes are in [review/provenance.json](review/provenance.json).

### 1.5 The eight configurations

Common to all eight runs:
- 944 users in `random.Random(171)` order, one pass, 2,570 updates, training seed 2025.
- Replay KD cache, `RWKV_DELETED_CARDS=neighbour`, show-time inputs.
- Warm-up 0→peak over 64 updates, then `one_minus_sin` to 0 over all reviews.
- AdamW betas (0.9, 0.999), eps 1e-18, weight decay 0.

The configurations differ **only** in the arm (and hence the start checkpoint), the peak learning rate and lam. This was checked by diffing all `decay.json` and `protocol.json` files: the only other differences are folder paths and timestamps. Per-run configs, trainer results and per-update logs are in [review/runs/](review/runs/). The shared per-user protocol is [review/runs/protocol-rows-shared.json](review/runs/protocol-rows-shared.json).

| Folder | Arm | Peak lr | lam | Trainable |
|---|---|---|---|---|
| ex03-g1-lr0.0003-lam0 | G1 | 3e-4 | 0 | `ex03_gate_c` (5) |
| ex03-g1-lr0.0003-lam0.001 | G1 | 3e-4 | 1e-3 | 〃 |
| ex03-g1-lr0.003-lam0 | G1 | 3e-3 | 0 | 〃 |
| ex03-g1-lr0.003-lam0.001 | G1 | 3e-3 | 1e-3 | 〃 |
| ex03-g2-lr0.0003-lam0 | G2 | 3e-4 | 0 | `ex03_gate_c` (5), `ex03_gate_w` (5×64) |
| ex03-g2-lr0.0003-lam0.001 | G2 | 3e-4 | 1e-3 | 〃 |
| ex03-g2-lr0.003-lam0 | G2 | 3e-3 | 0 | 〃 |
| ex03-g2-lr0.003-lam0.001 | G2 | 3e-3 | 1e-3 | 〃 |

### 1.6 Launch commands and raw results

Launchers:
- [launch-ex03-export.sh](launch-ex03-export.sh)
- [ex03-proofs.sh](ex03-proofs.sh) and [ex03-score-proofs.sh](ex03-score-proofs.sh)
- [launch-ex03-train.sh](launch-ex03-train.sh)
- [ex03-val.sh](ex03-val.sh)
- [ex03-screen.sh](ex03-screen.sh)

Every GPU job went through the local queue (`r01_queue.py`), under nohup. The training command for one run, inside the RT:

```bash
RWKV_DELETED_CARDS=neighbour EX03_GATES=G1 $PY -X utf8 artifacts/ex/ex03/ex03_run.py run --out artifacts/small-model/ex03-g1-lr0.0003-lam0.001
```

The scoring command, used identically for A0 and the arms. The arms add `EX03_GATES=<arm> EX03_GATE_DUMP=1`; validation adds `HELDOUT_USERS_FILE_ONLY=1` and the validation label DB:

```bash
env -u RWKV_DELETED_CARDS -u EXPERTIUM_END_TO_START -u SM11_INPUTS RWKV_MAIN_CHECKOUT=$M RWKV_SPLIT_JSON=$COUNTS \
  HELDOUT_GPU_MEMORY_FRACTION=0.8 $PY -X utf8 scripts/small_model_heldout.py --pool 732 --users-file $USERS \
  --model sm118-e26-dec2ep32k-t91s2=expertium:w64:$MASTER --only sm118-e26-dec2ep32k-t91s2/w8+s8 \
  --inputs e2s-query --split-existing --deleted-cards neighbour --time-limit 21600 --dump $DUMP --out rows.jsonl
```

Raw results in this folder:
- `validation/rows-*.jsonl`, `validation/score-*.log` (A0 + 8 configurations)
- `screen/rows-{A0,G1,G2}.jsonl`, `screen/score-*.log`, `screen/report-*.json`, `screen/report-*.users.jsonl` (per-user aggregates), `screen/gates-*.json`
- `train-logs/*.log`
- `checks/`

Not committed: per-review dumps (no per-review arrays in git), checkpoints and caches. They are on the server:

| Item | Path | Size |
|---|---|---|
| Per-review dumps | `/mnt/bulk/ML/anki-rwkv-work/dumps/ex03/screen-{A0,G1,G2}` | 279 MB, 319 MB, 1.8 GB |
| KD cache | `/mnt/bulk/ML/anki-rwkv-work/cache/kd-replay/sm91s2-big-showtime-ex03-944-neighbour-e2s` | 530 MB on disk |
| Validation label DB | `/mnt/bulk/ML/anki-rwkv-work/cache/label-db-ex03-val` | 16 MB |

They are available on request.

---

## 2. What actually ran

### 2.1 Gate placement, sharing, initialisation, precision

Release Small (w64) runs its five streams **interleaved by layer**: 13 layer steps in hierarchy order:

`card0 deck0 note0 preset0 user0 | card1 deck1 preset1 user1 | deck2 preset2 user2 | deck3`

Each step gathers the stream's rows from the canonical row layout, applies one residual layer and scatters back. The gate is applied to the layer's output **before the scatter**: `out_l = y_l + a_s(x_l)·(y_l − x_l)`. The layer's own WKV and token-shift state writes come from its ungated computation. The state writes of **later** layers and streams see gated inputs.

[`variant_model.py:181-189`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/expertium/model/variant_model.py#L181-L189):

```python
def ex03_gate(model, i: int, x_in: torch.Tensor, x_out: torch.Tensor) -> torch.Tensor:
    a = model.ex03_gate_c[i]
    if model.ex03_mode == "G2":
        a = (a + torch.matmul(x_in.float(), model.ex03_gate_w[i])).unsqueeze(-1)
    y = x_out.float()
    return (y + a * (y - x_in.float())).to(x_out.dtype)
```

The same function is called on both paths:
- Scorer: [`variant_model.py:458-459`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/expertium/model/variant_model.py#L458-L459), inside `_interleaved_streams`.
- Trainer: [`state_carry_train.py:721-723`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/scripts/state_carry_train.py#L721-L723), inside the carried-state stream loop that the trainer installs through `CARRY_HOOK`.

```python
# scorer, _interleaved_streams
x_out, v0s[i][s] = block.forward(x_in, v0_in, ...)
if self.ex03_mode:   # EX03 (opt-in): the gate on the representation passed onward
    x_out = ex03_gate(self, i, x_in, x_out)
# trainer, StateCarry.streams
x_out, v0s[i][s], final = carry_layer(block, x_in, v0_in, ..., init, fresh)
if getattr(model, "ex03_mode", ""):
    x_out = _ex03.ex03_gate(model, i, x_in, x_out)
records.setdefault((i, layer), []).append((codes[i][s], windows[i][s], final))   # the layer's own state: ungated
```

- **Sharing (A1).** G1 uses one scalar `c_s` per stream on every layer step of that stream (5 parameters). G2 uses one affine `c_s + w_s·x_l` per stream (5×65 = 325 parameters). Its value differs between layers because `x_l` differs.
- **Initialisation.** All gate parameters start at zero, so a = 0 and the output is `y` exactly. Start checkpoints are the release master plus zero gates ([`variant_model.py:319-338`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/expertium/model/variant_model.py#L319-L338)).
- **Precision.**
  - Gate parameters are float32 in the master and in the bf16 training child, through the variant model's `VARIANT_DTYPE_EXCLUDE`; the trainer asserts each child parameter's dtype.
  - The gate is computed in float32 and cast back to the layer dtype. That is bf16 in training; in scoring it is the `w8+s8` model's activation dtype.
  - In scoring, the backbone is int8 weights and int8 state (`w8+s8`); gate parameters stay float32 and are not quantised.

### 2.2 Frozen parameters and gradient flow

- With `EX03_GATES` set, every non-gate parameter gets `requires_grad_(False)`. That is 420 tensors and 331,511 parameters.
- The runner refuses to start unless the trainable set is exactly the arm's gate tensors ([ex03_run.py](ex03_run.py), `optimizer`).
- **Verified after training:** every non-gate tensor of all 8 final masters is bitwise equal to the release master. No tensors are missing or extra ([review/checkpoints.json](review/checkpoints.json), `frozen_backbone`).
- **Gradient path.** Nothing on the path from a gate to later layer steps, streams and heads is detached. Within a 32,768-review window the backward pass runs through:
  - the WKV recurrence of every later layer step, whose inputs are gated;
  - the scatter and gather between streams;
  - both heads.

  Gradients do not cross windows: the carried state is stored at deploy precision and detached (§2.3). Proof P3 shows that all 13 layer steps' gate values receive non-zero gradients at step 0 (§3.1).

### 2.3 Training context, state carry, loss, KD, regularisation, optimiser, schedule

**Context.** Each update is one window of 32,768 consecutive reviews of one user (2,570 updates, 58,721,188 labelled reviews). A user's first window starts from zero state. Every later window starts from the previous window's end state. That state is kept in the trainer's table at deploy precision (int8 card and note, fp16 others), recomputed with the current gates, and detached. See the design-text correction in §1.1.

**Loss.** The trainer's own `get_loss` with KD mixing ([`variant_model.py:577-663`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/expertium/model/variant_model.py#L577-L663)):

```python
label_y = kd_alpha * kd_curve + (1.0 - kd_alpha) * label_y                 # curve target
target  = kd_alpha2 * kd_p2 + (1.0 - kd_alpha2) * one_hot(label_rating)    # 4-way rating target (soft CE)
loss_avg = (0.5 * ahead_avg          # curve BCE, with Small's own 128-point ahead residual
          + 1.0 * immediate_avg      # instant: soft 4-class cross-entropy on query rows
          + 0.5 * ahead_raw_avg      # curve BCE without the residual
          + 1e-5 * w_avg + 1e-4 * ahead_logits_mag_avg + 1e-3 * ahead_logits_diff_avg)
```

- **KD alpha = 0.5 for the whole run.** The options record `alpha: 0.9, decay_alpha: 0.5`. Alpha is `decay_alpha` whenever `schedule.decaying(r)` holds, which is `r >= decay_start·total` ([`expertium_options.py:139-140, 213`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/scripts/expertium_options.py#L139-L140)). Here `decay_start = 0`, so this is true from review 0. That matches the design's "alpha 0.5".
- **Teacher targets.** These are the SM91s2 replay targets as defined in A3:
  - The curve target is Big's Python `p_curve` **including** its interpolated ahead residual, clamped to [1e-5, 1−1e-5] and stored as a float16 logit.
  - The rating target is Big's 4 rating probabilities.
- **The evaluation metric differs from the training loss.** Evaluation is binary LogLoss against hard labels. For the instant head that is `p_instant` = 1 − P(again); for the curve head it is `p_ahead`. Training uses KD-mixed targets and, for instant, a 4-class soft cross-entropy.
- **EX03 L2 term.** `lam·Σθ²/2` (float32) is added once per update to the mean loss by the runner's `CatchUp.loss` hook. A depth guard is needed because `CatchUp.loss` re-enters itself once under the state-carry context:

```python
stats = original_loss(self, model, batch, reviews_done, key, labels)   # depth-guarded
if lam and depth[0] == 0 and stats is not None:
    reg = sum((p.float() ** 2).sum() for n, p in model.named_parameters() if n.startswith("ex03_gate"))
    stats = stats._replace(average_loss=stats.average_loss + 0.5 * lam * reg)
```

- **Optimiser.** A fresh `torch.optim.AdamW` over the gate tensors only, with betas (0.9, 0.999), eps 1e-18 ([`train_rwkv.py:29-34`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/rwkv/train_rwkv.py#L29-L34)) and weight_decay 0. It is installed by replacing `CatchUp.optimizer` in-process; no source file was edited.
- **Gradient clipping.** The trainer's `clip_grad_norm_(master.parameters(), CLIP=0.5)` ([`gpu_r01_training.py:789`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/scripts/gpu_r01_training.py#L789)) acts on the gate gradients only. **It was active for G2** (§4.3).
- **Schedule.** Logged peak lr is 2.88e-4 or 2.88e-3, the warm-up maximum after the decay factor; the final lr is about 2e-12 or 2e-11.
- **Dropout.** Training ran with the release recipe's dropout **enabled** (`training_dropout: "enabled"`):
  - stream dropout 0.01 (card, note) and 0.025 (deck, preset, user);
  - layer dropout 0.005;
  - pre-head dropout 0.01 ([`variants.py:60-62`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/expertium/variants.py#L60-L62)).

  Dropout masks are seeded per update (`torch.manual_seed(item.seed)`, [`gpu_r01_training.py:728`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/scripts/gpu_r01_training.py#L728)). So all 8 runs saw identical batches, seeds and masks (verified, §4.3). Scoring has no dropout.
- **Precision.** float32 master and bf16 child, as in the release recipe. TF32 was off and `float32_matmul_precision` was "highest".

### 2.4 Planned vs actual

| Item | Design | Actual | Status |
|---|---|---|---|
| Arms, grid, users, order, seed, one pass | as registered | as registered | match |
| Gate form and placement | A1: per layer step, shared per stream | as A1 | match |
| Backbone frozen | yes | yes, verified bitwise after training | match |
| Optimiser | fresh AdamW, wd 0, gates only | as designed; trainer betas/eps | match |
| Learning-rate schedule | warm-up 64, then one_minus_sin to 0 | as designed | match |
| L2 | lam·Σθ²/2 on every update's mean loss | as designed, once per update (depth guard) | match |
| KD | SM91s2 replay targets, alpha 0.5 | replay export of A2/A3, `decay_alpha` 0.5 throughout | match |
| Training context | "32,768 reviews, not full history" | **full-history forward context through carried deploy-precision state; 32,768-review backprop horizon** (1 lane) | **design text wrong; the run is the release path as intended** (§1.1) |
| Dropout during gate training | not mentioned | release recipe's dropout on | **not stated in design** (release-path behaviour) |
| Gradient clipping | not mentioned | trainer's CLIP 0.5 on gate gradients; clipped 30-54% of G2 updates | **not stated in design** (release-path behaviour) |
| Release manifest optimiser name | — | manifest's `muon-iter53` is the trainer option `expertium-iter53` (SM118 extra-options.json). Moot: EX03 replaces the optimiser | naming fix, no effect |
| Code during training | — | RT commit `52609629` (scorer only) landed during round 1. `implementation_sha256` is identical across all 8 runs; round 1 ran at `97529801` | **deviation in process, not in training code** (§2.7) |
| Proof tree | proofs on the training tree | proofs on `ba8b5817`. Training added `97529801` (Windows-only host tuning skip, opt-in) and `52609629` (scorer only) | **deviation in process**; neither touches the training arithmetic |
| Screen scoring | the EX01 scorer, GPU 0 | RT `ed66bdf3` (adds opt-in gate dump), GPU 0; A0 reproduces EX01's rows exactly (§3.4) | match |
| Confirmation | only for screen-go arms | not run (no go) | match |
| Compute cap | 12.2 GPU-h | about 7.25 GPU-h (§4.4) | within cap |

### 2.5 Sizes

| Arm | Added parameters | float32 bytes | Scorer `weight_bytes` |
|---|---|---|---|
| A0 | — | — | 410,459 |
| G1 | 5 | 20 | 410,479 |
| G2 | 325 | 1,300 | 411,759 |

No state is added for either arm.

### 2.6 Validation scoring path

The validation users are outside every scorer pool. `HELDOUT_USERS_FILE_ONLY=1` ([`small_model_heldout.py:595`](https://github.com/mcgrizzz/anki-rwkv/blob/52609629a0c3bdb5d4f4e18f52e1861d2f6f9a24/scripts/small_model_heldout.py#L595)) scores exactly the listed users. Their labels come from a separate label DB built by [ex03_val_labels.py](ex03_val_labels.py). Validation used the same device (GPU 0), `w8+s8` and show-time inputs as the screen.

### 2.7 Code changes during training (process deviation)

Round-1 training (two G1 runs) started at 21:32 on RT `97529801`. RT `52609629` was committed at 21:36 while round 1 ran. It adds the opt-in `HELDOUT_USERS_FILE_ONLY` branch to `scripts/small_model_heldout.py`, a scorer file that the trainer does not import.
- Rounds 2-4 started on `52609629`.
- `implementation_sha256` (the trainer's hash of its implementation files) is `dbcbb078…` for all 8 runs.
- `source_tree_sha256` differs (`da11e0d4` vs `3fed9f58`) only because of that scorer file.

No training-path file changed between any two runs.

---

## 3. Validation and selection

### 3.1 Identity, gradient and teacher-cache checks

| Check | Scope | Result | Output |
|---|---|---|---|
| **P1** flag off = stock, training path | 2 users (8632, 6115) × 3 real updates each, window 256 reviews, stock optimiser, GPU 0; stock tree `3164a840` vs RT `ba8b5817` with `EX03_GATES` unset | loss (float hex), model input sha256, every parameter gradient sha256: **bitwise equal** (6/6 updates) | [checks/proofs/](checks/proofs/) `p1-*.json`, [summary.json](checks/proofs/summary.json) |
| **P2** zero gates = stock, training path | G1 and G2 start checkpoints, same users, first update | loss and input **bitwise equal** to stock | `p2-G1.json`, `p2-G2.json` |
| **P3** gate gradients at step 0 | G1 and G2, first update | ∂L/∂c_s finite and non-zero for all 5 streams (card 5.79e-3, deck −3.31e-3, note 3.89e-3, preset 3.12e-3, user 1.44e-3). Eager per-step: all **13** (stream, layer) gate values get non-zero gradients (G1 4.5e-5 … 7.6e-3; G2 6.5e-3 … 4.8e-2) | `p3-G1.json`, `p3-G2.json` |
| **Scoring path** off / zero gates = stock | 8 Small check users (EX01's `users-check-small.json`), `w8+s8`, show-time inputs, GPU 0 | every non-metadata field equal for `off`, `G1@0`, `G2@0` | [checks/score-proofs/recheck.json](checks/score-proofs/recheck.json) |
| **Trainer smoke** | `ex03_run.py smoke`, 2 users × 512 reviews per arm | complete, 2 updates each | `checks/score-proofs/smoke-G*.log` |
| **Teacher cache: export completeness** | 944 users | 67,310,687 / 67,310,687 reviews, 0 errors | [checks/export-status.json](checks/export-status.json) |
| **Teacher cache: CPU recompute** | 350 users ≤ 20,000 reviews, full recompute vs export | 350 OK / 0 failed. Max \|Δ\| curve 1.18e-4 (bound 2.2e-4), rating 2.51e-4 (bound 3.5e-4), i.e. within float16 storage | [checks/export-verify.log](checks/export-verify.log) |
| **Trainer replay guard** | every update | the trainer's KD replay alignment guard passed for every window (all 8 runs `status: complete`) | `review/runs/*/result.json` |
| **Backbone frozen** (post hoc) | all 8 final masters | 420/420 non-gate tensors bitwise equal to release | [review/checkpoints.json](review/checkpoints.json) |
| **A0 reproducibility** (post hoc) | screen A0 vs EX01's scoring of the same release model on the same 723 users | 0 users differ, 0 fields differ | [review/a0_reproduces_ex01.json](review/a0_reproduces_ex01.json) |
| **Gate dump vs checkpoint** (post hoc) | G1, all 30.48M dumped values | max \|dump − (1 + c_s)\| = 4.9e-7 (float32 storage) | [review/gates_extended.json](review/gates_extended.json) |

Notes on scope and record-keeping:
- **Proof windows were 256 reviews**, not the production 32,768. Proofs were 3 updates × 2 users. P2 compares only the **first** update; later updates differ by design, because the optimisers differ.
- **Stale summary, re-checked.** The committed `checks/score-proofs/summary.json` (21:27) was computed from an earlier set of proof rows, written before the TorchScript fix `ba8b5817`. The rows now on disk were rewritten at 21:30-21:31 by the re-run on `ba8b5817`. `summary.json` was not regenerated then. It has now been regenerated as [recheck.json](checks/score-proofs/recheck.json), with the same rule applied to the current rows: ALL PASS.
- **Queue ticket 000087 exited with code 1.** Its four scoring runs completed; the trailing trainer-smoke step failed. The smoke log of that attempt was overwritten by the re-run, so the error text is **MISSING**. The timing matches the Windows-only host-tuning call that `97529801` makes skippable: the fix was committed 14 s after the failure, and smokes 000088/000089 passed right after it. But the cause is not recorded.
- **Not checked (MISSING):**
  - Equality of trained (non-zero) gates between the trainer's forward and the scorer's forward. Only zero gates were checked on both paths.
  - That `EX03_GATE_DUMP=1` leaves predictions unchanged. By construction the dump computes `a` on a detached side branch and never feeds the forward, but no row-equality test was run. It is a one-minute GPU check: score the G1 checkpoint on the 8 check users with and without the flag.

### 3.2 All eight configurations on the validation users (100 users, 5,110,380 benchmark reviews)

Review-weighted benchmark LogLoss. A0: curve **0.2754465**, instant **0.2447582**.

The Δ% columns are the registered selection quantities. The CIs (paired user bootstrap, 2,000 resamples, seed 0) are **supplementary**: the rule does not use them.

| Configuration | Curve LogLoss | Curve Δ% [95% CI] | Users improved | Instant LogLoss | Instant Δ% [95% CI] | Users improved |
|---|---|---|---|---|---|---|
| G1 lr3e-4 lam0 | 0.2754235 | −0.0083 [−0.0222, +0.0036] | 33% | 0.2447644 | +0.0025 [+0.0004, +0.0050] | 37% |
| **G1 lr3e-4 lam1e-3** | 0.2754237 | −0.0082 [−0.0215, +0.0032] | 34% | **0.2447635** | +0.0022 [+0.0001, +0.0045] | 36% |
| G1 lr3e-3 lam0 | 0.2754299 | −0.0060 [−0.0178, +0.0039] | 33% | 0.2447673 | +0.0037 [+0.0017, +0.0065] | 29% |
| G1 lr3e-3 lam1e-3 | 0.2754298 | −0.0060 [−0.0170, +0.0031] | 33% | 0.2447657 | +0.0031 [+0.0013, +0.0055] | 28% |
| G2 lr3e-4 lam0 | 0.2755623 | +0.0420 [+0.0012, +0.0908] | 42% | 0.2447607 | +0.0010 [−0.0189, +0.0131] | 30% |
| **G2 lr3e-4 lam1e-3** | 0.2755621 | +0.0420 [+0.0012, +0.0907] | 41% | **0.2447605** | +0.0010 [−0.0187, +0.0129] | 31% |
| G2 lr3e-3 lam0 | 0.2755838 | +0.0498 [+0.0208, +0.0807] | 26% | 0.2447833 | +0.0103 [−0.0033, +0.0197] | 31% |
| G2 lr3e-3 lam1e-3 | 0.2755797 | +0.0484 [+0.0203, +0.0774] | 26% | 0.2447856 | +0.0112 [−0.0005, +0.0201] | 30% |

Source: [selection.json](selection.json) (registered) and [review/validation.json](review/validation.json) (independent recomputation from `validation/rows-*.jsonl`, with the bootstrap).

### 3.3 Feasibility, tie set and selection, reproduced

The rule ([ex03_select.py](ex03_select.py)):
1. Feasible if curve ≤ A0·(1 + 5e-4).
2. Among feasible configurations, best instant; the tie set is every configuration within 1e-4 relative of it.
3. Choose the smaller peak lr, then the larger lam.

**G1.**
- Curve relative to A0: −8.32e-5, −8.25e-5, −6.01e-5, −6.03e-5, so all 4 are feasible.
- Best instant: lr3e-4 lam1e-3.
- Relative gaps to it: lam0 3.4e-6; lr3e-3 lam0 1.53e-5; lr3e-3 lam1e-3 8.8e-6. All 4 are in the tie set.
- The smaller lr (3e-4) leaves two; the larger lam picks **ex03-g1-lr0.0003-lam0.001**.

**G2.**
- Curve relative to A0: +4.204e-4, +4.198e-4, +4.984e-4, +4.836e-4. All 4 are feasible; lr3e-3 lam0 clears the bound by 1.6e-6.
- Best instant: lr3e-4 lam1e-3.
- Gaps: lr3e-4 lam0 4.8e-7; lr3e-3 lam0 9.29e-5 (in the tie set); lr3e-3 lam1e-3 1.023e-4 (out, by 2.3e-6).
- The smaller lr leaves lr3e-4 lam0 and lr3e-4 lam1e-3; the larger lam picks **ex03-g2-lr0.0003-lam0.001**.

The independent recomputation matches the committed feasible sets, tie sets and picks (`matches_committed_selection: true`). In both arms the pick is also the best-instant configuration, so the tie-break did not change the outcome. Two items sat close to a boundary: G2 lr3e-3 lam0's feasibility, and G2 lr3e-3 lam1e-3's tie-set exclusion. Neither affected which configuration was selected.

### 3.4 Did A0 outperform the selected configurations?

- **Validation, instant head (primary).** Yes. A0's instant LogLoss is lower than **every one** of the 8 configurations, by 0.001% to 0.011%. All four G1 configurations are worse with supplementary CIs excluding 0.
- **Validation, curve head.** The G1 configurations are 0.006-0.008% better than A0, with CIs including 0. The G2 configurations are 0.042-0.050% worse, with CIs excluding 0.
- **Screen.** A0 is better than both selected arms on both heads (point estimates). The G1 curve difference is not resolved (CI includes 0). The other three differences have CIs above 0.
- The selection rule picks the best configuration among the trained ones. It does not require beating A0; that is the go rule's job.

---

## 4. Results

### 4.1 Screen: selected arms vs A0 (732 set: 723 users, 30,479,310 benchmark reviews, GPU 0, `w8+s8`, show-time inputs)

Paired user bootstrap, 2,000 resamples, seed 0, 95% percentile intervals. Δ% is review-weighted: 100·(ΣL − ΣL0)/ΣL0. Source: [screen/report-G1.json](screen/report-G1.json), [screen/report-G2.json](screen/report-G2.json) ([ex03_report.py](ex03_report.py)).

| | A0 LogLoss | Arm LogLoss | Δ% [95% CI] | User-averaged Δ% [CI] | Users improved | Within-user AUC Δ [CI] | Go |
|---|---|---|---|---|---|---|---|
| **G1 instant** | 0.278623 | 0.278628 | **+0.0017 [+0.0008, +0.0026]** | +0.0012 [+0.0003, +0.0020] | 44.0% | −1.0e-5 [−1.9e-5, −2e-6] | |
| G1 curve | 0.301980 | 0.301984 | +0.0013 [−0.0028, +0.0049] | +0.0017 [−0.0014, +0.0049] | 43.6% | −2.8e-5 [−4.6e-5, −1.0e-5] | **no** |
| **G2 instant** | 0.278623 | 0.278636 | **+0.0044 [+0.0027, +0.0061]** | +0.0033 [+0.0015, +0.0052] | 39.7% | −2.8e-5 [−6.2e-5, −4e-6] | |
| G2 curve | 0.301980 | 0.302002 | +0.0071 [+0.0012, +0.0142] | +0.0049 [−0.0014, +0.0116] | 48.1% | −1.8e-5 [−6.2e-5, +2.5e-5] | **no** |

The go rule required instant Δ ≤ −0.05% with CI upper < 0, and curve Δ point ≤ +0.05%. Both arms fail the instant condition: their instant CIs lie entirely above 0. The required improvement (−0.05%) is about 30× the size of the observed G1 effect, in the opposite direction.

**Registered slices, Δ% [95% CI]:**

| Slice | Reviews / users | G1 instant | G1 curve | G2 instant | G2 curve |
|---|---|---|---|---|---|
| Same-day re-reviews | 8,669,870 | +0.0007 [−0.0009, +0.0023] | +0.0041 [−0.0001, +0.0095] | +0.0028 [+0.0001, +0.0054] | −0.0050 [−0.0122, +0.0012] |
| Review right after a lapse | 5,457,845 | +0.0017 [+0.0001, +0.0033] | +0.0021 [−0.0001, +0.0046] | +0.0028 [−0.0000, +0.0057] | +0.0031 [−0.0022, +0.0086] |
| A card's first 3 reviews | 7,946,630 | +0.0014 [+0.0001, +0.0027] | +0.0014 [−0.0085, +0.0112] | +0.0029 [+0.0002, +0.0058] | +0.0009 [−0.0092, +0.0103] |
| Cards that eventually accumulate 128+ answers | 237,843 | −0.0094 [−0.0143, −0.0014] | +0.0077 [+0.0003, +0.0227] | +0.0133 [−0.0137, +0.0276] | +0.0557 [+0.0295, +0.0789] |
| Light users | 241 | +0.0005 [−0.0014, +0.0025] | −0.0027 [−0.0078, +0.0020] | +0.0000 [−0.0040, +0.0039] | −0.0022 [−0.0126, +0.0082] |
| Mid users | 241 | +0.0008 [−0.0007, +0.0023] | +0.0038 [−0.0005, +0.0087] | +0.0044 [+0.0014, +0.0075] | +0.0066 [−0.0011, +0.0150] |
| Heavy users | 241 | +0.0020 [+0.0010, +0.0032] | +0.0010 [−0.0039, +0.0056] | +0.0047 [+0.0026, +0.0069] | +0.0079 [−0.0004, +0.0168] |

Slices are descriptive and were not part of the go rule; no multiplicity correction was applied. The only slice with a CI below 0 is G1 instant on long cards (−0.0094%, 0.8% of reviews). G2 curve on the same slice is clearly worse (+0.056%).

### 4.2 Effective gate multipliers (1 + a) on the screen set

These are per benchmark review, at the review's query row, for all 13 layer steps of the selected checkpoints. Sources:
- [screen/gates-G1.json](screen/gates-G1.json) and [screen/gates-G2.json](screen/gates-G2.json): registered report, quantiles 1-99.
- [review/gates_extended.json](review/gates_extended.json): sd, min, max, 0.1/99.9 percentiles, shares, by slice.

**Magnitude is not importance**: a multiplier scales one layer's residual, and downstream layers can compensate.

**G1** (constant per stream, identical on all of its layers and rows):

| Stream | card | deck | note | preset | user |
|---|---|---|---|---|---|
| 1 + c_s | 0.98956 | 0.97674 | 0.97458 | 1.01681 | 0.99702 |

**G2** (input-dependent):

| Step | Mean | SD | Min | p0.1 | p99.9 | Max | Share outside [0.9, 1.1] |
|---|---|---|---|---|---|---|---|
| card0 | 0.9636 | 0.0046 | 0.9499 | 0.953 | 0.981 | 0.9901 | 0 |
| deck0 | 0.9649 | 0.0133 | 0.8920 | 0.912 | 1.001 | 1.0514 | 0.001% |
| note0 | 0.9642 | 0.0367 | 0.7143 | 0.829 | 1.064 | 1.1099 | 4.37% |
| preset0 | 0.9863 | 0.0205 | 0.8835 | 0.927 | 1.059 | 1.1486 | 0.002% |
| user0 | 0.9754 | 0.0172 | 0.8685 | 0.918 | 1.031 | 1.1031 | 0.005% |
| card1 | 0.9901 | 0.0240 | 0.8656 | 0.916 | 1.083 | 1.1886 | 0.04% |
| deck1 | 1.0006 | 0.0273 | 0.8263 | 0.898 | 1.094 | 1.1937 | 0.18% |
| preset1 | 0.9918 | 0.0325 | 0.8322 | 0.900 | 1.096 | 1.1994 | 0.18% |
| user1 | 0.9810 | 0.0348 | 0.8132 | 0.879 | 1.081 | 1.1533 | 0.76% |
| deck2 | 0.9797 | 0.0440 | 0.7455 | 0.850 | 1.139 | 1.2543 | 3.16% |
| preset2 | 1.0035 | 0.0415 | 0.7723 | 0.881 | 1.136 | 1.2534 | 1.43% |
| user2 | 0.9837 | 0.0410 | 0.7783 | 0.859 | 1.124 | 1.2138 | 2.19% |
| deck3 | 0.9421 | 0.0623 | 0.6766 | 0.785 | 1.183 | 1.2960 | 28.4% |

- **No multiplier is negative**, on any step, in any slice, for either arm. No layer's residual was reversed. The smallest G2 value is 0.677 (deck3).
- **Variation grows with depth.** It is largest on the last deck layer (deck3, SD 0.062, 28% of rows outside ±10%) and on note0 (SD 0.037). Per-step means are mostly 0.94-1.00, i.e. mild shrinkage, which is the same direction as G1 for card, deck and note.
- **By slice** (full tables in `gates_extended.json`):
  - deck3 is lowest and most variable on same-day re-reviews (mean 0.927, 41.7% outside ±10%) and on first-3 reviews (0.930, 37.5%).
  - note0 is lowest on a card's first 3 reviews (0.943).
  - On long cards (128+ answers), note0 sits near 1 (0.996) and user1/user2 are lowest (0.966/0.964).

  These are descriptions of where the gates vary, not evidence of benefit: G2's overall effect is negative.

### 4.3 Did the gates learn? Training-loss and gradient summaries

Sources: [review/checkpoints.json](review/checkpoints.json) (gate values, trajectories at every 100 users) and [review/training.json](review/training.json) (per-update loss and gradient-norm summaries from `review/runs/*/updates.jsonl.gz`).

**Final gate values c_s.** G2 also has w; its L2 norm per stream is shown.

| Run | card | deck | note | preset | user | G2 ‖w_s‖₂ (card / deck / note / preset / user) |
|---|---|---|---|---|---|---|
| G1 lr3e-4 lam0 | −0.0109 | −0.0245 | −0.0276 | +0.0173 | −0.0034 | |
| **G1 lr3e-4 lam1e-3** | −0.0104 | −0.0233 | −0.0254 | +0.0168 | −0.0030 | |
| G1 lr3e-3 lam0 | −0.0053 | −0.0226 | −0.0327 | +0.0113 | −0.0093 | |
| G1 lr3e-3 lam1e-3 | −0.0050 | −0.0204 | −0.0269 | +0.0104 | −0.0080 | |
| G2 lr3e-4 lam0 | −0.0031 | −0.0000 | −0.0021 | +0.0019 | −0.0014 | 0.0056 / 0.0066 / 0.0107 / 0.0058 / 0.0063 |
| **G2 lr3e-4 lam1e-3** | −0.0029 | +0.0000 | −0.0018 | +0.0017 | −0.0013 | 0.0056 / 0.0065 / 0.0105 / 0.0058 / 0.0063 |
| G2 lr3e-3 lam0 | −0.0860 | +0.0509 | +0.0055 | +0.0853 | −0.0054 | 0.0122 / 0.0100 / 0.0205 / 0.0117 / 0.0109 |
| G2 lr3e-3 lam1e-3 | −0.0560 | +0.0251 | −0.0004 | +0.0519 | +0.0025 | 0.0119 / 0.0096 / 0.0206 / 0.0110 / 0.0110 |

**Trajectories (G1).** The gates move steadily for about 400-700 users and then change little. For G1 lr3e-4 lam1e-3, note goes −0.0052 (100 users) → −0.0204 (400) → −0.0256 (700) → −0.0254 (944). The 10× learning rate gives similar end values but larger swings on the way: preset goes −0.011 → +0.026 → +0.011.

**How far Adam could have moved them.** An Adam step is about lr per coordinate. The schedule's summed lr is about 0.28 for peak 3e-4 (mean lr ≈ 1.1e-4 × 2,570 updates). The selected G1 run moved by at most 0.025, about 10% of what a consistently signed gradient would allow. That is consistent with the gradient sign alternating across updates, i.e. the gates hovering near a stationary point of the *training objective*. It does not show that this point is the optimum of the *evaluation metric*.

**Per-update loss.** All 8 runs see identical batches, seeds and dropout masks (checked: same user, offset and seed for every update), so per-update loss differences between runs are paired.
- The first update's loss is 0.8623297 in all 8 runs (gates at zero).
- Within G1, the mean paired difference between any run and the selected run is ≤ 4.2e-6 on a loss of about 0.81 (all ten tenths ≤ 1.6e-5). The training objective is nearly flat across the G1 solutions found.
- Within G2, the lr3e-3 runs have higher training loss than lr3e-4: +0.0071 in the first tenth, shrinking to +0.00007 in the last tenth as the lr anneals. lam has no visible effect (≤ 3e-6).
- The raw loss falls from about 0.823 (first tenth) to 0.806 (last tenth) in **every** run. This reflects which users fall in which part of the order, not learning: the backbone is frozen, and the shape is identical across runs.

**Gradient norms** (total norm of the gate gradients before clipping; CLIP = 0.5):

| Run | Median | p90 | p99 | Max | Updates clipped |
|---|---|---|---|---|---|
| G1 (all 4) | 0.0025-0.0026 | 0.006 | 0.018 | 0.12 | 0 |
| G2 lr3e-4 (both) | 0.37 | 0.79 | 1.98 | 10.7 | 780-783 (30%) |
| G2 lr3e-3 (both) | 0.54 | 1.40 | 3.91 | 17.7 / 33.9 | 1,373-1,398 (53-54%) |

- G2's norm is dominated by ∂L/∂w = Σ ∂L/∂a · x: the residual-stream rows x have large magnitude, so a w step moves `a` much more per unit of lr than a c step does.
- There were no non-finite losses in any run.

**MISSING: the zero-gate (A0) training loss on the same batches.** Without it, this report cannot say whether the trained gates lowered the training objective relative to a = 0. The paired differences above compare trained runs only. One run with lr = 0 would give it: same batches, seeds and dropout masks, about 44 min of GPU time.

### 4.4 Runtime and storage costs

| Step | GPU | Wall time | GPU-hours |
|---|---|---|---|
| Teacher export (2 GPUs, disjoint users) | 0, 1 | 11.2 + 11.0 min | 0.37 |
| Training-path proofs | 0 | 2.1 min | 0.03 |
| Scoring-path proofs and smokes | 0 | about 1.5 min | 0.03 |
| 8 training runs (4 rounds × 2 GPUs; 25,700-25,900 reviews/s; 5.5-5.8 GiB allocated) | 0, 1 | 43.3-43.7 min each | 5.81 |
| Internal validation scoring (A0 + 8, 100 users) | 0 | 20.2 min | 0.34 |
| Screen scoring (A0, G1, G2, 723 users, with dumps) | 0 | 39.4 min | 0.66 |
| **Total** | | | **about 7.25** (cap 12.2) |

CPU-only work (no GPU-hours): the export recompute verify, validation labels, and the reports in this package.

**Inference cost.** Scorer `model_seconds` summed over the 723 users:

| Arm | model_seconds | vs A0 |
|---|---|---|
| A0 | 388.8 | — |
| G1 | 404.8 | +4.1% |
| G2 | 407.3 | +4.8% |

These are single runs, so timing noise is unknown. G1 and G2 ran with the gate-dump trace on and A0 without, so the difference **overstates** the gate's own cost; a dump-off timing is **MISSING**. The gate adds 13 elementwise operations per row per forward, plus one 64-d dot product per row per step for G2. It adds no state.

**Storage.**
- Gates add 20 bytes (G1) or 1,300 bytes (G2) of float32 parameters.
- Per-review screen dumps: 279 MB (A0), 319 MB (G1), 1.8 GB (G2, which includes 13 gate values per review). They are server-only.
- KD cache: 530 MB on disk.

### 4.5 Why confirmation was not run

The design scores the held-out confirmation set "only for arms that pass the screen; nothing is refitted". [ex03-screen.sh](ex03-screen.sh) runs confirmation only `if [ -n "$PASS" ]`, and `PASS` was empty. Running it anyway would add a test outside the registered rule for arms that already failed. The confirmation users (`users-heldout-small-tiny.json`) remain unexamined by EX03.

---

## 5. Critical assessment

### 5.1 Measured facts

1. Both selected arms were slightly **worse** than A0 on the primary (instant) head on the 732 set. Their CIs lie entirely above 0: G1 +0.0017%, G2 +0.0044%. G2 is also worse on the curve head (+0.0071%). Within-user AUC fell slightly for both arms.
2. On the validation users, A0's instant LogLoss was lower than every one of the 8 configurations.
3. The gates were active: they moved away from zero, changed predictions measurably, and the backbone stayed bitwise frozen.
   - G1 multipliers are 0.975-1.017.
   - G2 per-row multipliers range from 0.68 to 1.30, with means 0.94-1.00.
   - None is negative.
4. The trained G1 solutions differ from one another, but their paired training losses differ by ≤ about 5e-6 per update.
5. G2's gate-gradient norm was clipped at 0.5 on 30% (lr 3e-4) and 53-54% (lr 3e-3) of updates. Its lr 3e-3 runs had higher paired training loss early in the run.
6. Training used dropout, bf16 activations, KD-mixed targets (alpha 0.5) and a 4-class soft instant loss. Evaluation used `w8+s8`, no dropout and binary LogLoss against hard labels. Both are the release recipe's own regimes.
7. The pipeline reproduces itself: screen A0 equals EX01's scoring of the release model on all 723 users. The selection recomputes identically from the raw rows.

### 5.2 Proposed explanations (not established)

Each is a hypothesis that is consistent with the facts. None is tested here.

- **H1, objective mismatch.** The gates minimise a KD-mixed, 4-class, dual-head training loss. The go rule scores binary instant LogLoss against hard labels. A gate setting that lowers the training loss, for example by moving Small toward Big's ratings, need not lower the evaluation metric.
  - Consistent with: G1 curve slightly improved on validation while instant got slightly worse.
  - Test: an lr = 0 run, plus the training-objective value on validation users for A0 and each arm; or gates trained with alpha 0 on a binary instant loss.
- **H2, train/eval regime gap.** Gates fitted under dropout noise and bf16 activations may be tuned to that regime, for example shrinking residuals by 2-3% to damp dropout noise, and not transfer to the deterministic int8 evaluation.
  - Test: gate training with dropout off.
- **H3, the effect is small in either direction for this gate family.** Every |Δ| measured (validation and screen, both heads, both arms) is ≤ 0.05%, and most are ≤ 0.01%.
  - The data cannot separate "no useful gating exists" from "this parameterisation and objective cannot find it".
- **H4, G2 conditioning.** Large activation magnitudes make w far more sensitive than c, so clipping was frequent and the high-lr runs were noisier.
  - The selected lr 3e-4 run still clipped 30% of updates.
  - Test: normalise x inside the gate (for example by a LayerNorm-free scale or a fixed 1/‖x‖ factor), or use a smaller w learning rate.

### 5.3 Claims this report does **not** make

- **"The backbone is already optimal."** Not tested. EX03 kept the backbone frozen and tried two restricted gate families. It says nothing about what other architectural changes or joint training could gain.
- **"The gates were under-trained."** Partly addressed, not established. The G1 gates plateau by about 700 users, and a 10× learning rate reaches similar values with an equally flat training loss. That argues against simple under-training *with respect to the training objective*. A longer schedule or a second pass was not tried. The zero-gate training loss (§4.3) is **MISSING**, so whether the gates lowered the training objective at all is not shown.
- **"Gating is ineffective."** Not established. The gates were active and changed predictions; they did not help under this objective and regime. Per-layer (unshared) gates, gates under joint training, and gates trained on the evaluation objective are untested.

### 5.4 Methodological limitations

- **One training seed and one user order.** Run-to-run training variance is not estimated. The four configurations per arm share their batches, so they are not independent replicates.
- **Selection on 100 users.** Supplementary CIs are wide (curve ±0.01-0.05%). G2's feasibility margins were 0.042-0.050% against a 0.05% bound. In both arms the selected configuration was the best-instant one, so the tie rule did not matter.
- **Gate sharing across a stream's layers (A1)** is a deliberate constraint. A per-layer optimum could differ: the G2 means differ by step, e.g. deck0 0.965 vs deck3 0.942 vs deck1 1.001.
- **The design text misstated the training context** (§1.1). The run used the intended release path. The no-go scope now reads: full-history forward context through carried deploy-precision state, 32,768-review gradient horizon.
- **Teacher targets were recomputed on this machine's GPUs** (A2), not the RTX 5080 that made the release cache. They were verified within float16 storage bounds against a CPU recompute of 350 users. Cross-hardware drift relative to the release cache is not quantified for this cache. (EX01 A1 discusses such drift for scoring.)
- **Repeated use of the 732 set** across EX01, EX03 and other work increases the chance of a spurious pass. Here it can only have made a go more likely; there was none.
- **Slices** are descriptive, with no multiplicity control.
- **Proof scope** (§3.1): 256-review windows, 2 users, the first update for P2. Trained-gate path equality between trainer and scorer is not tested.
- **Process deviations** (§2.7, §3.1): a scorer-only commit during training, proofs on `ba8b5817`, and a stale score-proof summary (re-checked, passes). None changes the training arithmetic, as shown by the identical `implementation_sha256` and the bitwise frozen backbone.

### 5.5 Implementation failure modes considered

| Failure mode | Evidence | Status |
|---|---|---|
| Gates not applied at scoring | Arms' predictions differ from A0 (non-zero Δ, CIs exclude 0); zero gates reproduce A0 exactly (score proofs) | ruled out |
| Backbone changed during training | 420/420 tensors bitwise equal to release in all 8 finals | ruled out |
| Gates silently trained or stored in bf16 | gate tensors float32 in masters; trainer dtype assert; `VARIANT_DTYPE_EXCLUDE` | ruled out |
| Gate gradient blocked on some layer step | P3: all 13 steps get non-zero gradients at step 0 | ruled out (at step 0, 256-review windows) |
| L2 added twice (re-entrant loss) | depth guard; lam 1e-3 vs 0 changes c by about 5% in the expected direction (toward 0) and the paired loss by ≤ 3e-6 | ruled out |
| Wrong teacher targets / misaligned replay | export complete, CPU recompute within float16 bounds, trainer alignment guard on every window; residual-inclusive per A3 | ruled out within the checks' scope |
| Configurations not identical except lr/lam/arm | `decay.json`/`protocol.json` diff; identical user, offset and seed sequence across all runs' updates | ruled out |
| Selection computed wrongly or on the wrong users | independent recomputation from rows; user sets checked equal to A0's | ruled out |
| Screen A0 not the release baseline | equals EX01's release rows on all 723 users | ruled out |
| Trained gates behave differently in the trainer's forward than in the scorer's | same `ex03_gate` function on both paths; zero-gate identity on both; **no non-zero-gate cross-path test** | **not tested** |
| Gate dump perturbs predictions | side computation on detached values; **no with/without test** | **not tested** (affects only §4.2 and the timing, since the go decision used rows from the same run) |
| G2 dump reads the wrong rows | the dump computes `a` on the canonical x at the step, and the forward computes it on the gathered x_in of the same canonical rows ([`variant_model.py:449-455`](https://github.com/mcgrizzz/anki-rwkv/blob/ed66bdf3b0e8bde692a4b4fef476b8edd49cec30/expertium/model/variant_model.py#L449-L455)); G1 dump = checkpoint to 4.9e-7 | by construction; G2 not independently tested |

### 5.6 What this experiment rules out, and what remains untested

**Ruled out (within this regime):** a gain of ≥ 0.05% in instant LogLoss on the 732 set from either gate family:
- per-stream constant output gates (G1);
- per-stream affine, input-dependent output gates (G2);
- in both cases shared across a stream's interleaved layer steps, added to the frozen release Small (SM118) and trained for one pass over 944 users (67.3M reviews);
- with the release recipe's KD-mixed objective (SM91s2 replay targets, alpha 0.5), dropout on, full-history carried-state forward context and a 32,768-review gradient horizon;
- with AdamW at peak lr ∈ {3e-4, 3e-3} and L2 lam ∈ {0, 1e-3}.

The observed effects are 0.0017-0.0044% in the wrong direction, with CIs excluding even a zero effect in the favourable direction.

**Untested:**
- Joint backbone + gate training and its matched fine-tune control (the separately specified follow-up).
- Unshared per-layer gates.
- Gates trained on the evaluation objective (hard labels, binary instant) or without dropout.
- G2 with normalised inputs or separate learning rates for c and w.
- Longer or repeated schedules.
- Other models (Tiny, Big).
- Gate quantisation.
- The held-out confirmation set.
- The zero-gate training-loss baseline and the two missing path checks (§3.1).

---

## 6. File index (this folder)

| File | Content |
|---|---|
| [design.md](design.md) | Pre-registered design, A1-A3, and the erratum on the training context |
| [RESULT.md](RESULT.md) | Short result |
| [selection.json](selection.json) | Registered selection (frozen before the screen) |
| [screen/](screen/) | Rows, logs, reports, per-user aggregates, gate distributions |
| [validation/](validation/) | Rows and logs of A0 + 8 configurations |
| [checks/](checks/) | Proofs, score proofs (+ `recheck.json`), export status and verify |
| [train-logs/](train-logs/) | Queue and trainer logs of the 8 runs |
| [review/](review/) | Tables for this report: `provenance.json`, `checkpoints.json`, `training.json`, `validation.json`, `gates_extended.json`, `costs.json`, `a0_reproduces_ex01.json`; `runs/<folder>/` (decay.json, protocol `full_run`, result.json, label-windows.json, updates.jsonl.gz) |
| `ex03_*.py`, `*.sh` | All EX03 code: prepare, run, proofs, labels, select, report, gates report, review tables |
