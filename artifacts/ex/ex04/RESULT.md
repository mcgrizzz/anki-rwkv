# EX04 result: G1 gates on a frozen release Small, dropout off, binary instant LogLoss

**Status: closed (2026-12-02) with the registered no-go and no integration. Confirmation was not run (pre-registered rule).**

**Scope of the conclusion.** The four tested configurations produced gains below the adoption threshold: one recipe, one seed and order, two learning rates, two L2 strengths, one pass. That does not establish a universal limit for five constant gates: other schedules, objectives, backbones or training populations were not tested.

## In one paragraph

- **The recipe did improve its own training target, and the gain transferred.** That gain is about 10-15× too small to be useful.
- **Training target.** All four configurations lowered the hard-label binary instant training loss against the matched zero-gate control Z. The paired run − Z change was −0.0032% to −0.0050% of Z's loss, with every CI below 0.
- **Transfer.** On the 732 screen, the selected configuration's instant LogLoss changed by −0.0038% [−0.0048, −0.0028]. That is about the same size as its in-sample training gain (−0.0032%).
- **Go rule.** The screen needed instant ≤ −0.05%; the measured change is about 13× short of that. The curve head did not regress (−0.0012% [−0.0040, +0.0015]).
- **Diagnosis.** The failure is the size of the gain the tested configurations found, not its transfer. A 10× larger learning rate made the gates 2-3× larger, and its training gain was only about 1.5× larger.
- **Comparison with EX03.** EX03's G1 screen was +0.0017%; EX04's is −0.0038%. The sign changed, but EX04 changes two things at once (dropout off and a metric-aligned objective), so the change cannot be attributed to either one. Both effects are negligible.

Design: [design.md](design.md) (pre-registered, 4a368e45). Implementation c7fe34a9; proofs 498b6a9c; restart note e6f6c359 ([checks/restart-1.md](checks/restart-1.md)); training report 8f23d991; frozen selection 71e023e6 (committed before any 732 scoring); screen d7ae731a. Run tree `local-ex04-run` f346341b.

## 1. Integrity

| Check | Result |
|---|---|
| P1 flag off = stock (trainer bitwise; scorer rows on 8 users) | pass |
| P2 objective = independent binary LogLoss recomputation | pass (rel 8.7e-8) |
| P3 dropout off: two dropout seeds bitwise equal; equals eval forward; train mode differs | pass |
| P4 non-zero gradient on all 5 streams and all 13 layer steps | pass |
| P5 Z: gates exactly 0 at every update and in the final master; update 1 loss of every run equals Z's bitwise; every final master's non-gate tensors equal the release master bitwise; Z's validation rows equal A0's in every non-metadata field | pass |
| P6 runner smokes (lr > 0 and lr 0) | pass |
| Run/Z alignment: same (user, offset, reviews) at every update, all 4 runs (`checks-pair.json`) | pass |
| Clipping (norm > 0.5) / non-finite losses | 0 / 0 in every run |

**Restart.** The first training attempt stopped at update 1814 because a teacher-free run does not apply EX03's unlabelled-tail trim. EX03's exact trim (user 5599, 14 reviews; 67,310,673 reviews) was applied, and the runs were restarted from scratch with configurations and rules unchanged. No result was read in between. The failed attempt's logs are kept as `failed-attempt-1/` in the two affected run folders.

## 2. Training: paired data loss vs the zero-gate control Z

Binary instant training data loss (the logged loss minus the L2 term), run − Z, as % of Z's loss over all 2,570 updates. The 95% CI is a paired user bootstrap over the 944 training users. The full report is in `training-report.json`.

| Config (peak lr, lam) | run − Z, % [95% CI] | first tenth | last tenth | updates below Z | mean L2 term | final gates c (card, deck, note, preset, user) |
|---|---|---|---|---|---|---|
| 3e-4, 0 | −0.0035 [−0.0044, −0.0026] | −0.0009 | −0.0064 | 62.8% | 0 | 0.0139, 0.0301, 0.0213, 0.0364, 0.0325 |
| **3e-4, 1e-3 (selected)** | **−0.0032 [−0.0040, −0.0025]** | −0.0003 | −0.0053 | 62.9% | 1.0e-6 | **0.0121, 0.0263, 0.0176, 0.0296, 0.0283** |
| 3e-3, 0 | −0.0050 [−0.0068, −0.0032] | −0.0032 | −0.0049 | 58.0% | 0 | 0.0470, 0.0719, 0.0618, 0.0652, 0.0953 |
| 3e-3, 1e-3 | −0.0041 [−0.0056, −0.0029] | −0.0031 | −0.0050 | 59.8% | 4.4e-6 | 0.0297, 0.0466, 0.0279, 0.0281, 0.0613 |

- **Every gate grew positive in every configuration.** Each layer step's update (y − x) is amplified by 1-3% for the selected configuration and by up to 10% (user, lr 3e-3). The lr 3e-3 gates wander (for example preset 0.07 → 0.11 → 0.065 across tenths), which is consistent with a flat, noisy optimum.
- **The gradients are small.** The median gradient norm is 1.2e-3 and the maximum 0.031. No update was clipped.
- **The L2 term is negligible next to the data loss.** lam = 1e-3 shrank the gates by 13-40% and cost little training gain.
- **Interpretation (qualified).** The paired comparison isolates the gates' effect on the training target: Z uses the same batches, the same order and its own carried state, and dropout is off. It does not separate the two recipe changes from each other.

## 3. Internal validation and frozen selection (100 users, 7.06M reviews)

Review-weighted benchmark LogLoss, relative change vs A0 (curve 0.275446, instant 0.244758). Feasibility requires curve ≤ A0 × (1 + 5e-4).

| Config | curve Δ | instant Δ | feasible |
|---|---|---|---|
| 3e-4, 0 | −0.0088% | −0.0072% | yes |
| **3e-4, 1e-3** | −0.0067% | −0.0061% | yes |
| 3e-3, 0 | −0.0133% | −0.0095% | yes |
| 3e-3, 1e-3 | −0.0024% | −0.0058% | yes |

- **Selection.** All four configurations are within 1e-4 relative of the best, so the tie set is all four. The registered tie-break (smaller peak lr, then larger lam) selects **lr 3e-4, lam 1e-3**.
- **The tie-break did not decide the outcome.** The best validation configuration (lr 3e-3, lam 0) is only −0.0095%, about 5× short of the bar.

## 4. Screen (732 set; 723 users, 30.48M benchmark reviews; A0 vs selected)

| Head | Δ% [95% CI] | user-avg Δ% | users improved | within-user AUC Δ |
|---|---|---|---|---|
| instant | **−0.0038 [−0.0048, −0.0028]** | −0.0028 [−0.0037, −0.0019] | 60.0% | −2.1e-5 [−6.5e-5, +6e-6] |
| curve | −0.0012 [−0.0040, +0.0015] | −0.0001 | 49.2% | −1.3e-5 [−3.0e-5, +6e-6] |

- **Go rule:** instant CI upper < 0 (met) **and** instant Δ ≤ −0.05% (**not met**), curve point ≤ +0.05% (met). **Screen go: no.**
- **Slices.** Instant Δ is −0.0017% to −0.0042% in every slice: same-day, post-lapse, first 3 reviews, and light, mid and heavy users. The curve slice for cards that accumulate 128+ answers is −0.036% [−0.051, −0.029] on 0.24M reviews. Slices are descriptive only.
- **Effective multipliers 1 + c:** card 1.0121, deck 1.0263, note 1.0176, preset 1.0296, user 1.0283 (from the gate dump; constant per stream, as expected for G1).
- **Confirmation (held-out 765): not run**, per the design. The held-out set remains unused by any gate experiment.
- **Sealed:** the 500 final-test users were not touched.

## 5. Training-target failure vs transfer failure

- **Not a target failure in direction.** The gates reduced the training target in every configuration, with every CI below 0.
- **Not a transfer failure.** The screen gain (−0.0038%) matches the in-sample gain (−0.0032% averaged over the trajectory; −0.0053% in the last tenth). Validation (−0.0061%) agrees as well.
- **What limited the outcome is the size of the improvement the tested configurations found.** They lowered binary instant LogLoss by only about 0.005%. The more aggressive configuration (10× lr, no L2) moved the gates further and gained little. This bounds the tested configurations, not every way of training five constant gates.
- **Caveats** (the design's limitations; none changes the conclusion at this magnitude):
  - it is a combined recipe;
  - the training and validation users are release-training users;
  - the screen cohort was examined before;
  - there is one seed and one order;
  - training and scoring use different random id/day code draws.

## 6. Cost

- **Inference and storage cost:** 5 float32 parameters, no state, one multiply-add per layer step. It is irrelevant at this effect size.
- **Compute:** 5.39 GPU-hours on GPUs 0 and 1, from the queue history, against an estimate of 5.2 (revised 6.2).

| Step | GPU-h |
|---|---|
| Proofs and smokes | 0.07 |
| Failed training attempt 1 (2 lanes to update 1814) | 1.03 |
| 5 training runs | 3.65 |
| Validation (A0 + 4 + Z) | 0.22 |
| Screen | 0.43 |

## 7. Conclusion

- **Registered no-go; no integration.**
  - In the tested configurations, G1 output gates on the frozen release Small gave at most about 0.005-0.01% (in-sample, validation and screen). That is 5-15× below the adoption minimum.
  - Under EX03's recipe they gave none.
- **This is not a universal limit for five constant gates.** It is the result of these configurations: the recipe in design.md, two learning rates × two L2 strengths, one seed and one user order, one pass, on this backbone.
- **No further gate sweep is planned** (G2 variants, larger learning rates, longer schedules) without a specific hypothesis about where a larger gain would come from.
