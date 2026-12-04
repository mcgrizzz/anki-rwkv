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


### Step-zero identity (bitwise, against the pristine next-family build)

Users 9793 (5,024 reviews) and 9394 (25,037), app state policy `compact_lowrank` (low-rank int6 for Small): the branch
without an adapter, with AF at its init and with AT at its init (fc2 = 0) give byte-identical live outputs (every
field of the show-time query with its four intervals and of the answer, including the five recurrent states), live and
bulk runtime caches, and bulk retrievabilities. The fixture rows (`sm195th-vectors`, 2 synthetic users, 1,000 rows) are
also identical with and without the zero adapters.

### Parity (fp32 state; max |difference|)

| Checkpoint | fork vs NumPy reference, fixture rows: p_curve / s_raw | PyTorch (training forward) vs reference, p_curve, users 9793 / 9394 (first 1,500 reviews) |
|---|---|---|
| base (rebuilt SM195 th-ctl) | 8.9e-7 / 2.1e-5 (reference vs published fixture 3.6e-7) | 3.1e-7 (9793) |
| base + random non-zero AF / AT | 8.3e-7 / 1.7e-6 (adapter moves p_curve by up to 0.17 / 0.08; buttons bit-identical) | 4.2e-7 / 4.5e-7 (9793) |
| trained C1 (`ex08-ctl`) | 1.1e-6 / 1.9e-5 | 3.2e-7 / 4.0e-7 |
| trained AF (`ex08-fin`) | 1.7e-6 / 1.9e-5 | 3.7e-7 / 3.5e-7 |
| trained AT (`ex08-tap`) | 1.3e-6 / 2.5e-5 | 3.5e-7 / 4.5e-7 |

All within the 1e-5 target. The reference is the package's NumPy one-review reference with the adapter added
(`ex08_ref.py`); the PyTorch leg feeds the reference the trainer batch's own inputs, entity sequences and skip flags.

### Cost (AMD EPYC 7313P, RAYON_NUM_THREADS=8, both GPU trainings running alongside: load about 6; medians of runs)

| User (rows), config | show-time query (4 answer buttons), median of per-run medians | answer | bulk rebuild | curve bytes per card | runtime blob |
|---|---|---|---|---|---|
| 9394 (25k), pristine, 5 runs | 663 µs | 144.5 µs | 1.03 s | 61 | 1,060,058 B |
| 9394, AF | 672 µs (+1.4%) | 146.7 µs (+1.5%) | 1.05 s | 61 | 1,060,058 B |
| 9394, AT | 682 µs (+2.9%) | 147.9 µs (+2.3%) | 1.03 s | 61 | 1,060,058 B |
| 8820 (80k), pristine, 2 runs | 677 µs | 148.4 µs | 3.06 s | 61 | 2,860,350 B |
| 8820, AF | 686 µs (+1.3%) | 150.1 µs (+1.1%) | 3.27 s | 61 | 2,860,350 B |
| 8820, AT | 707 µs (+4.4%) | 154.1 µs (+3.8%) | 3.09 s | 61 | 2,860,350 B |

Cost runs used random non-zero fc2 (the P8 checkpoints; the compute does not depend on the values). Bulk differences
are within run-to-run noise. Parameter bytes added (float32): AF 12,448 x 4 = 49,792 B, AT 12,384 x 4 = 49,536 B
(+3.7% of `weights.f32.bin`, 1,354,625 B). Stored bytes per card and the runtime cache are unchanged (the cached curve
is still (w, s, d)). Not measured: whole-application memory; the tap snapshots in the bulk path hold 5 x rows x 64
floats per warm-up chunk (test-only code, not optimised).
