# Big cache cleanup: stop computing and caching the unread ahead logits

Follow-up to EX07 (owner: "Continue the Big cache cleanup on its own branch"). A reviewable fork branch, **not integrated, no PR opened**. Release model outputs are bitwise unchanged.

## Branch

- Fork branch `big-curve-cache` = release `595ad7fb6` + one commit `78b028ec9` (`rslib/src/rwkv/engine.rs` only; patch: [0001-big-curve-cache.patch](0001-big-curve-cache.patch)). Local to the server (`fork/wt-big-cache`); the fork checkout's only remote is upstream (`JSchoreels/anki`), so nothing was pushed.
- Measurement branches (test-only, ignored tests; not for merge):
  - `bc-release-measure` `13adce1eb` = `595ad7fb6` + EX01 replay harness + EX07 measurement harness + a cross-build compatibility check ([0002](0002-test-only-cache-compat-check.patch));
  - `bc-branch-measure` `717ab64c1` = `78b028ec9` + the same three commits (cherry-picked; the two trees differ only by `78b028ec9`).

## The change

- `ReviewCurve` drops `ahead_logits`. `predict_curve` never read it (release `engine.rs:6719`): the shipped Big curve is the monotone basis mixture of the weights.
- The ahead-logit head (`head_ahead_logits.0`, `ahead_linear`) is no longer loaded or evaluated. The weights files are unchanged (the tensors are simply not read).
- **Cache layout kept, no version bump.** The writer writes the former ahead-logit slot as an empty vector (`engine.rs:4887` on the branch), which is what power curves (Small, Tiny) always wrote. The reader skips whatever the slot holds (`engine.rs:4900`).
  - Why not a new magic/version: every existing reader already accepts an empty slot. Release `read_cache_state` reads the slot as a vector of any length (release `engine.rs:4913`) and never uses it. A bump would make release builds reject new caches and force a rebuild for every existing collection, for no benefit.
  - Existing v4 caches (128 logits in the slot) are read by the branch with the logits skipped: no rebuild, no change to recurrent states, history hash or replay key.

## Verification (all on eregion, AMD EPYC 7313P 16-core, `RAYON_NUM_THREADS=16`)

**Unit tests** (`cargo test -p anki --lib --release rwkv::`): branch 461 passed, 0 failed, 47 ignored; release baseline 459 passed (each test runs twice, primary and `alternate` engine).
- Changed: `predict_curve_ignores_ahead_logits_and_is_monotonic` → `predict_curve_is_monotonic` (the field no longer exists); 5 test constructors lose their `ahead_logits:` line.
- New: `curve_cache_skips_legacy_ahead_logits_and_keeps_the_layout`: the written record equals the legacy record with an empty slot (power curves byte-identical); a legacy record with 128 logits and the new record read back to the same weights/power and bitwise-equal predictions and intervals; a basis record is 521 bytes.

**Release vs branch replay** (EX01 harness, every output field as raw bits; [compare.json](compare.json) `replay_identity`):
- Big 1273, 1603, 912 (live + bulk) and 4441 (bulk): `live.bin` and `bulk.bin` **bitwise equal** (retrievability, curve retrievability, the four button probabilities, current interval, S90, the four answer-button intervals and S90s, and all five recurrent states per review; 2.8 GB, 14.0 GB and 43.2 GB of outputs).
- Big runtime blobs: magic, model byte and feature section bitwise equal; per curve, ids, flags and weights bitwise equal; release slot length 128, branch 0.
- Small and Tiny 9793, 9394, 8820 (live + bulk): outputs **and runtime blobs** bitwise equal.

**Cross-build store compatibility** (`cache_compat_bench`, [compare.json](compare.json) `cross_build_compat`): each build replays the first half of a user live, writes a state-cache store segment with `write_warm_up_state_checkpoint` (as the app does), and each build restores each store with `restore_warm_up_state_checkpoint` (as at profile open), then continues the live replay over the second half.
- Big 1273, 1603, 912, Small 9793, Tiny 9793: all four combinations (release←release, **release←branch**, branch←release, branch←branch) restore without error.
- For each user, the restored curves' predictions at 13 delays and intervals at 5 targets × 2 maximums, and the continued live outputs (2,500 to 38,679 show-time queries, every button interval non-NaN), are bitwise equal across all four combinations.
- Re-emitted blobs: a release build holding a branch-written cache writes the branch format back (the slot stays empty); the branch re-emits a release cache in the new format.

**Old app reading a new cache: works, verified by test** (release←branch above). For completeness, the release's handling of an unreadable cache, by code reading: `_restore_reviewer_backend_cache` catches the error and returns None (`qt/aqt/rwkv_scheduler.py:18895-18897`, "failed to restore RWKV state cache"); the caller (`:11282`) then resets the snapshot and rebuilds from the review history (`:11312`, "Loading RWKV review history..."). That path is not exercised by this change.

## Measurements (release vs branch, same harness; medians of runs)

| User (rows) | runtime blob | of which curves | per card | feature (recurrent-input) section | show-time query median, µs (runs) | answer median, µs (runs) | bulk rebuild, s |
|---|---|---|---|---|---|---|---|
| 1273 (5k) | 1,336,605 → 792,861 (−40.7%) | 1,105,542 → 561,798 | 1,041 → 529 B | 231,043 (same) | 3201-3510 → 3107-4538 | 581-638 → 561-839 | 0.59 → 0.49 |
| 1603 (25k) | 21.13 → 12.49 MB (−40.9%) | 17.58 → 8.93 MB | 1,041 → 529 B | 3.55 MB (same) | 2967-3018 → 3017-3171 | 499-524 → 518-564 | 2.27 → 2.23 |
| 912 (77k) | 12.16 → 7.20 MB (−40.8%) | 10.09 → 5.13 MB | 1,041 → 529 B | 2.07 MB (same) | 2911-2939 → 2932-3003 | 492-498 → 494-510 | 6.78 → 7.19 |
| 4441 (263k) | 100.50 → 59.12 MB (−41.2%) | 84.14 → 42.76 MB | 1,041 → 529 B | 16.37 MB (same) | — | — | 23.39 → 22.74 |

- **Latency and rebuild time: no measurable change.** Differences are within run-to-run variation (the server was shared; 1273's runs vary by up to 45%). The removed head is about 131k multiply-adds per curve-head call, small next to the trunk.
- `predict_curve` 1.54-1.67 µs and `interval_for_curve` (ρ 0.9) 40-78 µs per call: unchanged (same code).
- **The on-disk state-cache store barely shrinks.** In the compatibility stores (one full segment after half the history) the runtime blob is 1.3-1.4% of the file and the recurrent-state deltas are 98.3-98.6%: 62.19 → 61.87 MB (1273), 753.2 → 748.9 MB (1603), 556.5 → 553.3 MB (912), −0.5% to −0.6%. EX07's "curves are 82-84% of the runtime cache" holds for the runtime blob only, not for the persisted store.
- **Resident memory, computed, not measured:** 512 B of ahead logits plus a 24-byte vector header per cached Big curve (about 43 MB for user 4441's 80,823 cards), and 131,712 f32 (527 KB) of ahead-head weights per loaded Big model. Whole-application memory was not measured.

## Not done / limits

- No integration, no PR, nothing pushed (no fork remote of the owner's).
- The Python side needs no change (`_RWKV_STATE_CACHE_VERSION` unchanged, model key unchanged because the weights files are unchanged); not exercised in a running app.
- `rslib/src/bin/rwkv_bench.rs` (a standalone forward benchmark) still evaluates the ahead head; left as is.

## Draft PR description (not opened)

> **RWKV: stop computing and caching the unread ahead logits of the Big curve**
>
> `predict_curve` only reads the basis weights of Big's recall curve; the ahead-logit head was evaluated on every review and its 128 outputs were stored per card in memory and in the runtime cache, but never used. This removes the field, stops loading and evaluating the head, and writes the cache slot empty.
>
> - Predictions, intervals, S90s, button probabilities and recurrent states are bitwise unchanged (release vs branch replays of three Big, three Small and three Tiny users, live and bulk paths).
> - The cache layout (`ARWKVPROCSTATE4`) is unchanged: the slot is written empty, as Small and Tiny always did. Existing caches load (the slot is skipped) and older builds load new caches; checked both ways with real state-cache stores, including continuing the replay after restore.
> - Big runtime cache blob about −41% (1,041 → 529 bytes per card; 100.5 → 59.1 MB for a 263k-review collection). The persisted store is dominated by recurrent states, so it shrinks by about 0.5%. No measurable latency change.
> - Small and Tiny: no change (byte-identical caches).
