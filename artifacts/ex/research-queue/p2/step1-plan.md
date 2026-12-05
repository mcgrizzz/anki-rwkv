# Prompt 2 Step 1 plan: SM188 in-sample teacher calibration (written before the teacher outputs are read)

## Teacher and data
- **Teacher outputs:** float32 SM188 (and SM187, for the curve-decile grid) through `p2_teacher.py`, the scorer's own batch builder, loader and forward.
  - Identity with the scorer's float32 path on 3 users of the 732 set: instant within 8.2e-6, curve 0.
- **Sets:**
  - 200 Big training users: `users-step1-train200.json`, `random.Random(20261205)`, from the 5,001 epoch users minus 202 final-test users and 765 Small/Tiny decisive users.
  - The 732 set (723 users).
- **Rows:** labelled instant query rows whose review also has an SM187 curve prediction. That is every review of a card after its first answer, not only benchmark rows, so both sets use one definition.

## Metrics (`p2_step1.py`)
- 4-way NLL and binary LogLoss.
- Slope a, with a 95% user-bootstrap CI on the training users.
- Intercept, mean bias, classwise 4-way ECE.
- The 70-cell grid: SM187 curve deciles with edges from the 732 set × 7 show-time delay bins, cells with at least 1,000 rows, and the max |bias|.
- **Temperature:** T = argmin 4-way NLL on the 200 users over 0.80–1.50 (step 0.005). The T that gives a = 1 is reported too.

## Decision (the brief's, made explicit)
- **RAW, λ0 = 0.5:** a in [0.97, 1.03] and max |bias| ≤ 0.008 on the 200 training users.
- **If a < 0.97:**
  - **SOFTENED:** with T_nll, a lands in [0.97, 1.03] and max |bias| ≤ 0.008. λ0 = 0.35 if T > 1.08, else 0.5.
  - **STOP:** max |bias| > 0.015, or a outside [0.90, 1.10] after softening.
  - Otherwise ASK.
- **ASK the main session:** a > 1.03 (underconfident) is not covered by the brief, and neither is a in band with max |bias| > 0.008.

## Scope
Scoring only. The 202 final-test users that are in Big's training set never get teacher outputs: no Step 1 sample, and no Step 2 targets (they would keep hard labels, as in SM187).
