# Prompt 2 design: Rao-Blackwellized curve distillation on Big (SM187). Written before any training

The brief is `../RESEARCH-QUEUE.md`, Prompt 2 (revised). Step 1 passed: RAW, T = 1, λ0 = 0.5 (`STEP1-RESULT.md`). This file pins the implementation, the checks and the read-out.

## Base and arms
All three arms re-run SM187's epoch from SM72 in one run tree (`wt/p2-run`, branch `local-p2-run`):
- **Tree:** SM187's training commit cd220759, plus the Linux host-tuning skip (c6f2c460), plus Prompt 2's opt-in code (94d6759a).
- **Start:** SM72 (sha256 ac7f0d8a…, from fork commit 338ab1c1f, equal to SM91s2's recorded `source_sha256`), widened with 6 zero session columns at index 24 as in `sm187_prepare.py`.
- **Recipe:** SM91s2's `decay.json` and its protocol (`protocol.untrimmed.json` plus the 27 recorded trims, which gives 370,292,439 reviews; label-window check passes with 0 unlabelled tails). That means 5,001 users, shuffle seed 1, fresh AdamW, warmup 200, 3.5e-4 → 0 `one_minus_sin`, 2 lanes × 8,192 windows with carried state, show-time intervals, deleted cards neighbour, `SM179_INPUTS=session`.
- **Loss weights:** SM187's (0.5 / 0.5 / 1.0 / 1e-5 / 1e-4 / 1e-3).

| Arm | Folder | What changes |
|---|---|---|
| Control | `p2-big-ctl` | nothing (hard labels) |
| 2A (primary) | `p2-big-rb` | both curve terms use y_rb = (1 − λ_t)·y_(k+1) + λ_t·p_imm_SM188(k+1); instant stays on hard labels (`P2_KD_RATING=0`) |
| 2B (secondary) | `p2-big-rbi` | as 2A, plus the instant 4-way target (1 − λ_t)·onehot + λ_t·p4_SM188 (the existing soft cross-entropy path) |

**λ_t** = 0.5 × (1 − reviews done / 370,292,439): linear to 0 over the epoch (`anneal_reviews`).

**Targets.**
- SM188 float32 via `p2_teacher.py`, identity-checked against the scorer, precomputed over the 4,799 epoch users that are not final-test users.
- Exported in the SM11 replay layout. Column 0 is logit(p_imm_SM188) of that review; columns 1–4 are the 4-way probabilities.
- The trainer looks targets up by `label_review_th`:
  - for update (curve) rows that is the card's next review (`groupby(card).shift(-1)`, `rwkv/data_processing.py`), which is the brief's k+1 alignment;
  - query rows use their own review.
- A labelled row without a target is a hard error.
- **The 202 final-test users inside the epoch** have no targets. They train exactly as in the control (`missing_users_hard`).

**Opt-in code (defaults unchanged).**
- `P2_KD_RATING`: a model bool. Unset means today's soft instant cross-entropy whenever distillation is on.
- `anneal_reviews` and `missing_users_hard` are distillation-spec keys, read only when present.
- The control has no distillation, so its loss call is upstream's line unchanged.

## Checks before the long runs
- **Smokes** (2 users × 512 reviews each, `sm72_big_epoch.py smoke`): finite, and replay targets found for every labelled row.
- **G0 (the brief's step-0 identity):** all arms start from the same widened SM72 file, take the same batches, and run the same forward pass. Only the loss targets differ, so the step-0 forward is identical by construction. The smokes confirm it numerically: 2A's first-update instant loss equals the control's, and its curve loss differs.

## Read-out (after training; scoring only, then the gates)
- **Scoring:** each arm plus SM187 and SM188 on the 732 set, REF `w8+s8hx8`, show-time inputs, deleted cards neighbour, EX01 curve dump.
- **Metrics, vs the control** (Δ%, paired user bootstrap 2,000 draws `default_rng(0)`):
  - deployed monotone curve (mixture only, from the curve dump; `curve_raw` on benchmark rows): **primary**;
  - benchmark curve (with residual);
  - instant, vs the control and vs SM188;
  - curve calibration: mean signed bias, the 70-cell max |bias| (Prompt 0 D grid), ECE.
- **Gates (the brief's):**
  - **732 screen:** deployed curve ≤ −0.02% with CI upper < 0, no calibration drift, no instant regression vs the control. 2B additionally needs a clear net gain on both the deployed curve and instant.
  - **S (500):** once, with the pre-registered tie-break.
  - **C (765):** once, for the selected arm.
  - The final test stays sealed.
- **"No calibration drift," fixed now:** the arm's 70-cell max |bias| no more than 0.002 above the control's, and |mean bias| ≤ 0.002.
- **"No instant regression":** instant CI lower bound ≤ 0 vs the control. 2A's instant is expected to move only through the shared trunk.
