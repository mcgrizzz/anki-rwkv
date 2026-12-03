# EX07 result: the table representation of the shipped Big curve fails non-inferiority on both registered grids

**Status: stopped after phase D (2026-12-02), as registered.**
- G129 and its single registered fallback, G257, both fail the non-inferiority budget.
- Per the design: no further grids, no fork implementation, no confirmation cohort.
- EX05's S and C cohorts are untouched, and the final-test users were not used.
- No integration, no PR.

**This is a representation/efficiency experiment, separate from EX06.**

**Provenance.**
- Design: [design.md](design.md) (a90825ca), amendment A1 (eb391242, before any G257 accuracy result: f32 ties in check C3).
- Checks: `checks/` (99fc7da8, eb391242).
- Phase D: G129 in `phase-d-g129/` (8ace00ab); G257 in `phase-d-g257/` (dc9839d9).
- Fork measurements: `fork/` (release path only; the test-only harness patch is included).

## 1. Correctness (both grids pass C1-C4)

| Check | G129 | G257 |
|---|---|---|
| C1 table = fork `predict_curve` at the grid points, bitwise (Rust f32, fork code copied verbatim; 9,915 curves) | pass, 0 mismatches, 0 guard activations | pass, same |
| C2 monotone on a dense grid | pass (0 increases in 20.3M points) | pass (40.6M points) |
| C3 fork search on the table = exact inverse | pass (84 of 495,750 differ, all at day boundaries) | pass after A1 (70 differ: 67 at day boundaries, 3 at an exact f32 tie, P(315 d) = ρ) |
| C4 edge cases (ρ = 0 → D_max; ρ = 1 → 1 day; ρ ≥ P(1 s) → 1 day; D_max 1 and 30; ρ out of range → none) | pass | pass |
| Python (f64) table vs Rust (f32) table | 5.4e-7 | 6.3e-7 |
| C0 rows reproduce EX01 R3 | pass | pass |

C5 (fork Small/Tiny identity) was not run, because no fork implementation was built.

## 2. Non-inferiority (EX01 Big held-out: 765 users, 31.37M reviews; developmental)

| Criterion (budget) | G129 | G257 |
|---|---|---|
| N1 aggregate Δ% (CI upper ≤ +0.005%, \|point\| ≤ 0.005%) | **pass**: +0.0009 [+0.0005, +0.0014] | **pass**: +0.0003 [+0.0001, +0.0004] |
| N2 per-user \|Δ%\| (p99 ≤ 0.02%, max ≤ 0.05%) | fail: p99 0.070, max 0.166 | **pass**: p99 0.018, max 0.042 |
| N3 slices (each CI upper ≤ +0.01%) | fail: cards with 128+ answers +0.0046 [−0.0022, +0.0202] | **pass**: worst CI upper +0.0079 (128+); same-day, < 1 h and post-lapse at most +0.0009 |
| N4 \|Δp\| at benchmark delays (p99.9 ≤ 2e-4, max ≤ 2e-3) | fail: p99.9 2.2e-3, max 0.0144 | **fail**: p99.9 7.1e-4, max 0.0064 |
| N5 intervals (share beyond max(1 d, 1%) ≤ 0.1%; none beyond max(2 d, 3%)) | fail at ρ = 0.70 (1.16%; 532 beyond; max 747 d) | **fail** at ρ = 0.70, D_max 36,500 only (0.96%; max 267 d) |

**Where G257 fails (measured).**
- **N4 is confined to delays under 1 minute** (0.84M reviews, 2.7%): p99.9 6.3e-3, max 6.4e-3.
  - Every other delay band has a maximum of 1.6e-4 or less.
  - Reason: the grid has few points in the first minute, where the mixture's fastest components (s down to 0.1 s) fall quickly.
- **N5 fails only at ρ = 0.70 with a 100-year maximum.** 0.96% of curves move by more than max(1 day, 1%), by up to 267 days.
  - These curves have nearly flat tails near 0.70, where a tiny probability difference moves the crossing a long way. The ill-conditioning belongs to the shipped curve itself; the table only exposes it.
  - Every other ρ (0.75-0.99) passes at D_max 36,500.
  - Every ρ passes at D_max 365, where 99.2-99.7% of intervals are identical and the rest differ by 1 day.

**Other G257 results.**
- Intervals at ρ = 0.90, D_max 36,500: 92.8% identical, 5.6% ±1 day, max 4 days.
- Within-user AUC change: mean −4.5e-7.

## 3. Fork-path measurements (release behaviour; test-only harness; AMD EPYC 7313P; Big two-head)

Table timings were **not** measured in the fork, because the representation failed before implementation. The release numbers below show what a representation change could address.

| User (rows) | show-time query (4 answer-button intervals), median | answer, median | runtime cache blob | of which curves | of which recurrent state (features) | bulk rebuild |
|---|---|---|---|---|---|---|
| 1273 (5k; 3 runs) | 3.06 ms | 0.55 ms | 1.34 MB | 1.11 MB (1,062 cards) | 0.23 MB | 0.47 s |
| 1603 (25k; 3 runs) | 2.95 ms | 0.49 ms | 21.1 MB | 17.6 MB (16,887) | 3.55 MB | 2.23 s |
| 912 (77k; 1 run) | 2.92 ms | 0.49 ms | 12.2 MB | 10.1 MB (9,696) | 2.07 MB | 7.31 s |
| 4441 (263k; bulk, 2 runs) | — | — | 100.5 MB | 84.1 MB (80,823) | 16.4 MB | 22.3 s |

- **Curves dominate the runtime cache.** They are 82-84% of the blob, at 1,041 bytes per card: 128 weights, 128 ahead logits, and headers plus the card id.
- **Recurrent state is 16-18%.** Whole-application memory was not measured.
- **Lookups in the real fork:** `predict_curve` 1.52-1.55 µs per call; `interval_for_curve` (ρ = 0.9) 40-65 µs per card.

**Estimates (not measured in the fork; from the standalone EX06 benchmark).**
- The four-button search costs about 0.26 ms of the 3 ms show-time query, about 9%.
- A table would cost about 0.07 ms, including construction.

**Compatibility and versioning (designed, not implemented).**
- The runtime cache carries the magic `ARWKVPROCSTATE4` and a curve flag byte, so a new curve format can be read alongside the old one.
- Whether an older app that rejects a new blob falls back to a rebuild was not verified. It must be verified before any format change.

## 4. Conclusion

- **Registered outcome: not non-inferior.**
  - The aggregate, per-user and slice accuracy budgets are met at G257 (+0.0003%).
  - The registered tail budgets for sub-minute predictions and ρ = 0.70 long-horizon intervals are not.
  - The representation is not adopted. No fork implementation was prepared.
- **Fact for the next decision.** Half of each cached Big curve (the 128 ahead logits, 512 of 1,041 bytes) is never read by the fork. Dropping it would cut the curve cache by about 49%, and the runtime blob by about 41% (e.g. 100.5 → about 59 MB for user 4441).
  - Predictions would stay **bit-identical**, because nothing about the curve changes.
  - The ahead head would also no longer need evaluating on each answer.
  - This needs no accuracy trade-off, unlike the table.
