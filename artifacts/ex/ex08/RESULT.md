# EX08 result: neither curve adapter improves Small's curve over a matched continuation; no evidence for intermediate access

**Status: closed (2026-12-04).** Screen decided, registered outcome "none worth pursuing". Closed at the main session's request; no follow-up recipe is planned.
- No confirmation run; nothing selected; no integration, no PR.
- Big's reserved cohorts and the sealed final-test users were not scored.

**Provenance.**
- Design: [design.md](design.md) (20fae241), amendment A1 (1bddb65b: G0 as a 23-user calibration) and amendment A2 (3eec42c0: the app runs float32 weights; a report-only format added). Both amendments were committed before any training (A1) or before any arm comparison was computed (A2).
- Run tree `local-ex08-run` (EX08 code 3c004725, trained at 07e1377d, clean).
- Proofs: `check-cpu.json`, `check-p7.json`, `gpu/` (2a65593a).
- Screen: `screen/ex08-screen.json` (fe67b446).
- Fork parity and cost: `fork/NOTES.md` (bbe5e1f9).

## 1. What ran

- **Start:** SM195 th-ctl, rebuilt from the fork package's `weights.f32.bin`.
  - The tensors are bitwise the package's, and the fork exporter reproduces the package file byte for byte from the rebuilt master.
  - Its file sha256 cannot equal the pinned `73eebab2…`, because torch's serialization id differs across platforms.
  - It reproduces SM195's committed rows within the A1 calibration: on 23 users at REF, mean |Δ| curve 1.0e-6 and instant 3.9e-7, maximum 1.4e-5 on one user. The release SM118, from its original file, shows the same kind of offset on this platform.
- **Three arms** with an identical recipe (SM195's control recipe; 2,750 steps; 150,546,886 reviews each; about 71 minutes per arm on one RTX PRO 6000; peak 8.1 GB):

| Arm | What it adds | Parameters |
|---|---|---|
| C1 | ordinary continuation | +0 |
| AF | final-only adapter, 64 → 96 → 64 | +12,448 |
| AT | adapter reading the last step of each stream (card:1, deck:3, note:0, preset:2, user:2), 320 → 32 → 64 | +12,384 |

- **Proofs P1-P8, G0-G2 all pass:**
  - with the flag off the code is the stock model bitwise, and step zero = base bitwise;
  - the taps equal an independent recomputation, the adapter moves the curve only, and causality holds;
  - the curve rows are the update rows labelled at the next review's show-time elapsed;
  - the trainer's ctl arm equals SM195's trainer bitwise;
  - with a non-zero adapter, the scorer matches the model loss within 1.5e-8.

## 2. Screen (732 set, 723 rule users; Δ% vs the comparator, 95% CI)

| Comparison | Format | Curve Δ% | Instant Δ% |
|---|---|---|---|
| AF vs C1 | REF | +0.0073 [−0.0007, +0.0215] | +0.0001 [−0.0005, +0.0008] |
| AF vs C1 | F6 | +0.0066 [−0.0012, +0.0197] | +0.0004 [−0.0008, +0.0015] |
| AT vs C1 | REF | +0.0048 [+0.0001, +0.0118] | −0.0001 [−0.0006, +0.0004] |
| AT vs C1 | F6 | +0.0053 [+0.0001, +0.0129] | +0.0004 [−0.0007, +0.0015] |
| AT vs AF | REF | −0.0024 [−0.0102, +0.0026] | −0.0002 [−0.0007, +0.0003] |
| AT vs AF | F6 | −0.0012 [−0.0075, +0.0031] | +0.0000 [−0.0010, +0.0012] |

Curve LogLoss at REF: C1 0.301852, AF 0.301874, AT 0.301866.

**Rules:**
- AF: curve fails (bar −0.05%, CI below 0); instant guard holds; **does not pass**.
- AT: curve fails; instant guard holds; **does not pass**.
- Intermediate access: **not supported**. AT does not pass, and AT vs AF is −0.0024% [−0.0102, +0.0026].
- **Arm to pursue: none.**

**Report only:**
- **App format (A2, `fp32+lr2.16.4q6x8`):**
  - AF vs C1: curve +0.0060% [−0.0014, +0.0185].
  - AT vs C1: curve +0.0048% [−0.0003, +0.0132].
  - AT vs AF: curve −0.0011% [−0.0060, +0.0028].
  - Instant: within ±0.0014% everywhere.
  - Same direction as the registered formats.
- **Against the base** (SM195's committed rows; the A1 platform offset applies):
  - C1: curve +0.009% [−0.009, +0.036], instant −0.018% [−0.024, −0.012] at REF.
  - AF and AT are similar. A second pass of the recipe moves instant slightly, which is below the 0.05% bar, and does not move the curve.
- **Slices (REF dumps):**
  - Every AF and AT slice against C1 is within ±0.04%, except cards with 128+ answers (+0.11% to +0.17%, CIs spanning 0).
  - Rows under 1 hour and post-lapse rows are slightly worse for both adapters: +0.006% to +0.009%, CIs above 0.
  - AT vs AF: no slice shows AT better with its CI below 0.
- **The adapters learned but stayed small:** median ‖δ‖/‖h‖ on curve rows is 0.96% (AF) and 1.01% (AT), with a 90th percentile of 1.5% and 1.3%.
  - Training loss over the last 10% of phase B is identical across arms to the fifth decimal (curve 0.29570 / 0.29570 / 0.29570; instant 0.54756 in all three).

## 3. Cost (fork, test-only; from `fork/NOTES.md`)

- **Parity:** step zero is bitwise equal to unmodified `next-family`, and every trained arm matches within 1.7e-6 on `p_curve`.
- **Show-time query** (four answer buttons, user 9394 / 8820): AF +1.4% / +1.3%; AT +2.9% / +4.4%.
- **Answer:** AF +1.5% / +1.1%; AT +2.3% / +3.8%. Medians on a shared CPU with GPU trainings running, so small differences are noisy.
- **Bytes per card:** unchanged (61-byte curve), and the runtime cache is unchanged.
- **Weights:** +49.8 KB (AF) / +49.5 KB (AT) at float32, about 3.7%.

## 4. Conclusion

**Under this matched one-pass continuation from SM195 th-ctl, neither curve adapter is worth pursuing.**
- Reading the final representation through extra capacity (AF) or the shared representation after each stream's last layer step (AT) does not lower Small's curve LogLoss. Both point estimates are slightly worse than the ordinary continuation, the instant head is unaffected, and they cost latency.
- **The evidence does not support intermediate access specifically:** AT vs AF is within ±0.003% at every format.

**Limits:**
- One tap set, one injection point, one bottleneck per arm.
- A one-pass continuation with SM195's learning rates (the adapters stayed at about 1% of the head input).
- One training seed.
- The 732 set has been examined many times before.

A different recipe (longer training, a larger adapter learning rate, or the release cool-down) is not ruled out by this result.
