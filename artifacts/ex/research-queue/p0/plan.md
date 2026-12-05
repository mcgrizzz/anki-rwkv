# Prompt 0 plan: diagnostics A–D on the 732 set (written before any 732 dump is read)

**Data.**
- SM187 and SM188 rebuilt masters (EX10 stage 0b), scored on the 732 set by `p0-score.sh`: 723 fit users, REF `w8+s8hx8`, show-time and session inputs, deleted cards neighbour, all-scope plus benchmark curve dumps.
- **Reproduction check:** against SM187's / SM188's committed 732 rows (`g0-732.json`), with EX10 A2's reading. Instant per-user max ≤ 5e-5 and mean ≤ 5e-6; curve offsets are judged by the aggregate.
- **Rows:** the instant benchmark reviews; curve values come from the same reviews.
- **Features:** causal (show time of k, reviews j < k), from revlogs, cards and the show-time export.
- No training. The decisive 765, S/C and the final test are not touched.

**Corrections to the brief (repo facts):**
1. `users-decisive-big.json` is EX01's Big held-out set and has been examined many times (SM187/SM188/EX01/EX06/EX07/EX10). The fresh Big cohorts are EX05's S (500) and C (765). Promotion and confirmation belong there; the main session decides at registration.
2. Diagnostic D's duration probe is already answered upstream.
   - SM200 trained answer-time heads on the frozen SM187 trunk: time LogLoss 1.8837, −21.5% vs the user-median baseline, 710 users of this set, GO (`upstream/sm200:artifacts/small-model/sm200/RESULT.md`).
   - So it is cited, not re-extracted.
3. Corrections in C are global, cross-fitted by user (2-fold, `default_rng(12)`). A per-user fit would need its own causal protocol. The modal study hour uses the user's whole history, as the brief specifies; this is a mild, flagged leak.
4. The deck bins add the brief's missing 6h–7d bin. The 732 set is scored on 723 users, not 716, because our GPU fits the long users.
5. Instant gates use **SM188** (the strongest Big instant, per the main session's rule); SM187 is reported. Curve gates use SM187's full research curve (benchmark p_ahead).

**Diagnostics and GO/HOLD rules (fixed now):**
- **A (gates Prompt 1).**
  - Residual tables: own delay × dt_note; dt_deck within session (position > 5); gap > 90 d.
  - OOF piecewise-linear spline correction on log1p(dt_note), log1p(dt_deck), their product and their interactions with logit p.
  - **GO** if the SM188 instant gain is ≤ −0.03% with CI upper < 0; otherwise HOLD.
- **B (gates Prompt 4).**
  - Reviews with delay ≥ 7 d after an Again: expected (prev SM187 instant p < 0.55) vs surprising (> 0.85).
  - Matched on lapse count (0, 1, 2, 3+) × delay bin (7–14 d, 14–30 d, 30–90 d, > 90 d).
  - Matched difference of mean residuals for SM187 curve, SM187 instant and SM188 instant, with a user bootstrap.
  - **GO** if the curve or SM188-instant difference has |d| ≥ 0.01 with CI excluding 0; otherwise HOLD.
- **C (gates Prompt 3).**
  - The seven features (circadian 24 h/12 h, time since rest, crossed rest, session duration z).
  - OOF additive correction on logit p, reported overall, on 6–36 h delays, and on 6–36 h with crossed rest.
  - **GO** (the brief's thresholds plus CI upper < 0) if any one holds:
    - SM188 instant overall ≤ −0.03%;
    - SM188 instant on 6–36 h ≤ −0.05%;
    - SM187 curve on 6–36 h ≤ −0.05%.
- **D (gates Prompt 2).**
  - SM188 instant bias vs real y over SM187 curve deciles × delay bins (cells ≥ 1,000 reviews).
  - Variance-reduction ratio 1 − Var(p_imm − p_curve) / Var(y − p_curve).
  - **GO** (Rao-Blackwell premise holds) if the max |bin bias| ≤ 0.01 and the ratio ≥ 0.5.

Post-hoc correction screens can miss signals that help once the inputs are trained in (upstream SM28/SM70 vs session inputs). A HOLD therefore means "no post-hoc evidence", not "refuted".
