# Prompt 2 Step 1 result: SM188 is not overconfident on its own training users. Call RAW (T = 1, λ0 = 0.5)

**Provenance.**
- Plan `step1-plan.md` and script `p2_step1.py` (c94cfc16) were committed before the outputs were read.
- Teacher outputs: `p2_teacher.py`, float32, scorer-identical.
- Result: `step1-result.json`.

**Rows.** Every labelled instant query row that has an SM187 curve prediction (benchmark and non-benchmark).

| | 200 training users (12.28M rows) | 732 set (723 users, 36.68M rows) |
|---|---|---|
| 4-way NLL | 0.477527 | 0.530566 |
| Binary LogLoss | 0.264384 | 0.276105 |
| Calibration slope a [95% user CI] | **0.9937** [0.9903, 0.9972] | **0.9937** [0.9918, 0.9959] |
| Intercept / mean bias (y − p) | 0.0128 / +0.00041 | 0.0143 / +0.00058 |
| 4-way classwise ECE | 0.00056 | 0.00067 |
| 70-cell grid: cells with ≥ 1,000 rows, max \|bias\| | 70, **0.0052** (decile 0, 30–90 d) | 70, 0.0036 (decile 1, 10–60 min) |

**Reading.**
- The training users have lower loss than the 732 set. That is a different user population, so it is not comparable.
- Calibration is the same on both. The slope is identical (0.9937, slightly overconfident by 0.6% on both sets), so there is no in-sample memorization signature.
- The temperature minimising 4-way NLL is T = 1.005 (a → 0.9987). This is negligible, and it raises the max cell bias slightly (0.0057).

**Decision (the brief's rule).** a = 0.9937 lies in [0.97, 1.03] and max |bias| 0.0052 ≤ 0.008, so: **RAW, T = 1, λ0 = 0.5.**

**Facts found on the way (pre-existing upstream state, not changed here).**
- Big's epoch users (SM91s2/SM187/SM188: dataset users 5000–10000) include **202 sealed final-test users** and all **765 Small/Tiny decisive users**.
- The teacher never produces outputs for the 202 final-test users: they were excluded from Step 1, and get no Step 2 targets. They train as in SM187, with hard labels.
