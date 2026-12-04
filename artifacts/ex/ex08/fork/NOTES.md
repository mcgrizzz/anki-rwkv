# EX08 fork parity and cost (design section 8; test-only, nothing integrated)

## Branches (fork checkout `fork/anki`, local only; nothing pushed to the fork's remote)

| Branch | Commit | On | What |
|---|---|---|---|
| `ex08-adapter-parity` | `a61425a5f` | `next-family` `d7d8f8c0f` | the adapter (test-only loading) + harness `ex08_bench.rs` |
| `ex08-adapter-base` | `5ec1dcb89` | `next-family` `d7d8f8c0f` | the harness alone (pristine baseline build) |

Patches: `branch-0001-…patch`, `baseline-0001-…patch`. Worktrees `fork/wt-ex08`, `fork/wt-ex08-base`; target dirs
`fork/target-ex08`, `fork/target-ex08-base`.

## Implementation

- `SrsModel` gains `ex08: Option<Ex08Adapter>`, always `None` outside test builds. In tests, `SrsModel::load` attaches
  the side file `EX08_ADAPTER` when the loaded weights file is `EX08_ADAPTER_TRUNK`.
- Side file: `ARWKVWEIGHTS1` with `ex08_adapter.fc1/fc2.{weight,bias}` (`ex08_export.py`; the same script writes the
  trunk `weights.f32.bin` from a master in the package's tensor order: from the rebuilt SM195 th-ctl it reproduces the
  package's `weights.f32.bin` byte for byte, sha256 `7e832af0…`).
- Taps from fc1's width: 64 → the last layer step [12]; 320 → the last step of each module [5, 12, 2, 10, 11]
  (card:1, deck:3, note:0, preset:2, user:2), the same as the training code.
- The residual after the tap steps is recorded in `layer_steps` (used by `review_features`, so the live answer and the
  four simulated answer-button rows of `review_many_borrowed`, and `review_curve_with_decoded`) and in the bulk warm-up
  (`run_interleaved`, every row). delta = fc2(relu(fc1(concat layer_norm(taps)))) (layer norm without affine, eps
  1e-5) is added to the prehead-normed input of `curve_head` only; the button head reads the unmodified input.
- **Weights: float32.** The app loads `sm195th/weights.f32.bin` (`qt/aqt/rwkv_model.py`, `RWKV_NEXT_SMALL_TWO_HEAD_MODEL`)
  and keeps float32 weights; quantised (packed) linears exist only in test builds, and no app path reads
  `weights.int8.bin`. The adapter's two linears are therefore float32 too. (The research scorer's F6 label
  `w8+lr2.16.4q6x8` uses int8 weights; the app's state policy `compact_lowrank` resolves to the same low-rank int6
  state for Small, `precision.rs`.)

## Results (`fork-results.json`)

See the report in the agent's handoff; numbers are in `fork-results.json` (identity, parity, cost) and
`parity/*.json`.
