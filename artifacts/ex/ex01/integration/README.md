# EX01 T: opt-in integration into the Anki fork (amendment A5)

**Status: reference only, not integrated.** The integration is built and passes R1, R2 and R4. The registered R3 regression rule fails on all three models: with the θ in force when an interval is set, predictions are worse than no correction. Decision (fork owner, 2026-12-01): T is not integrated into scheduling. No Python settings glue is added and the feature is not exposed. A display-only variant is not display-only, because the explicit Reschedule action reads current retrievability. See `../RESULT.md`.

## What is here

- `patches/`: the fork branch `ex01-time-scale` on top of release `595ad7fb6` (JSchoreels/anki), as `git format-patch` output. It is not pushed anywhere.
  - `0001`: test-only replay harness (`time_scale_bench.rs`, ignored test), so the release and the branch run the same harness.
  - `0002`: the feature.
    - `curve_time_scale.rs`: the accumulator, f64 grid losses, prior, refit and cache trailer.
    - `engine.rs`: θ-scaled curve functions; the accumulator lives in `FeatureState`.
    - `bulk.rs`: per-row curves and loss rows in row order when the option is on.
    - `workload_forecast.rs`: the scaled interval.
    - Tests: `time_scale_tests.rs`.
  - `0003`: the ignored R2 parity test.
- `r1-r4-fork-replays.json`: R1 and R4 evidence (sha256 per output file, timings, θ and fit-review counts).
- `../result/r2/`: R2 per model. `../result/r3/`: R3 reports, paired comparisons and the C0/T consistency checks.
- Scripts: `scripts/ex01_integration.py` (R3 replay, R2 export/compare, self-test), `scripts/ex01_fork_rows.py` (fork bench rows), and the scorer's opt-in `EX01_DUMP_CURVE_SCOPE=all`.

## Timing semantics (A5, with its timing correction)

- **Fit reviews.** An answer (rating 1-4) of a card that already has a curve from an earlier answer counts, unless it is a learning start (`card_type` 0) or has a negative elapsed time. Each fit review adds the log loss of its stored curve at the real elapsed time, for each of 97 θ values. Accumulation is in f64, in canonical order (revlog id, cid), from the first review.
- **Refit.** Every 500th fit review: θ = argmin of C + 30 (ln θ)²/2.
- **When θ takes effect.** From the next curve evaluation. An answer's interval is computed at show time, so it uses the θ fitted on fit reviews strictly before that answer.
- **Due dates.** Automatic paths never move an existing due date. A new θ reaches a card at its next answer. Current retrievability (display, search, stats, the explicit "Reschedule with RWKV-Curve") always uses the latest θ.
- **Off (default).** No accumulator, no extra work, no new cache bytes. Turning it on needs one replay of the canonical history to fill C (the Python glue would add the option to the replay-semantics key; that glue is not written yet).

## Results

| Check | Result |
|---|---|
| Fork RWKV unit tests | release 459 passed / 0 failed; branch 473 passed / 0 failed (the 459 unchanged plus 14 new, on both engines) |
| **R1** option off = release | **pass**: 12 replays (Small, Tiny, Big; 5k to 626k reviews; live answer path and bulk warm-up). Every output byte (intervals, S90s, retrievabilities, button probabilities, model states) and every cache blob is identical (sha256) |
| **R2** fork accumulator vs EX01 T on EX01's inputs | **pass**: 11 users per model (the check users and the 3 largest). Max per-user mean-LogLoss difference: 1.0e-8 (Small), 9.1e-10 (Tiny), 4.8e-10 (Big, residual-free curve); tolerance 1e-5. 0 θ-choice disagreements |
| **R3** integration-rule replay (held-out, 765 users per model) | **fail on all three models** (table below) |
| **R4** costs | see below |

**R3, curve LogLoss Δ vs C0 [95% CI], held-out:**

| Model | IT: latest θ (EX01 timing) | IT_assign: θ when the interval was set (**regression rule**) | T: EX01 protocol | T_assign |
|---|---|---|---|---|
| Small | −0.109% [−0.145, −0.076] | **+0.109% [+0.060, +0.160]** | −0.144% | +0.153% [+0.102, +0.204] |
| Tiny | −0.114% [−0.157, −0.075] | **+0.111% [+0.059, +0.165]** | −0.153% | +0.149% [+0.096, +0.205] |
| Big (fork curve) | −0.274% [−0.428, −0.166] | **+0.103% [−0.048, +0.243]** | −0.318% | +0.129% [−0.015, +0.269] |
| Big (scorer curve) | −0.238% [−0.387, −0.139] | +0.124% [−0.023, +0.268] | −0.267% | +0.166% [+0.026, +0.302] |

- **Within-user AUC with assignment-time θ:** −0.0017 (Small, Tiny) and −0.0021 (Big fork); every CI excludes 0.
- **Integrity checks:**
  - The recomputed EX01 C0 and T rows equal the recorded ones (max relative difference 1e-13).
  - The vectorized replay equals a one-answer-at-a-time walk.
- **Reading.**
  - Fitting on every review from the start (D1) costs a little: IT vs T is +0.03% to +0.04% on every model.
  - The timing (D2) decides the result. With latest θ the gain holds; with the θ that set the interval, the predictions are worse than no correction on Small and Tiny, with point estimates above zero on Big too.
  - The loss is broad: 676 of 765 Big users are worse with assignment-time θ than with latest θ.
  - It is concentrated in reviews whose previous answer is several refits old. Those reviews carry an early θ, often from before θ settled, for the whole interval.
  - EX01's T result therefore holds for predicting current retrievability. It does not hold for the predictions that set intervals.

**R4 costs (server CPU, loaded machine, single runs):**

| | Off | On |
|---|---|---|
| Storage | release | +804 bytes per collection (trailer: tag, 97 f64, count, index); undo snapshots carry the same ~0.8 kB |
| Live answer path | release | no measurable change (Big, 77k answers with queries: 277.5 s off, 278.5 s on) |
| Bulk warm-up (full replay) | release | Small 626k reviews 20.2 → 22.5 s (+12%); Tiny 626k 10.1 → 10.9 s (+8%); Big 263k 21.8 → 26.9 s (+23%); Big 77k 6.6 → 7.9 s (+19%) |

The bulk overhead is the per-row curve head plus 97 curve evaluations per fit review (Big: 97 × 128 basis terms). Run-to-run noise is about ±10%.

## Deliberately not done

- The Python glue (collection config key, `rsbridge` setter, replay-semantics key, θ in Card Info): not added, by decision.
- A PR to the fork: none. The patches are a tested reference for an assignment-time follow-up (RESULT.md section 4).
