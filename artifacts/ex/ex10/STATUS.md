# EX10 / EX11 status (2026-12-05): unregistered proposals, held for comparison

The main session is comparing further research ideas before choosing the next Big experiment. Nothing is registered, launched or consumed.
- The unused training-user pool, the reserved S/C cohorts and the sealed final test stay untouched.

## A: learned total-constrained monotone curve head (EX10)
- **Status:** the leading option for improving the **monotone curve the fork can schedule with**. Unregistered.
- **Developmental evidence** (EX01 Big held-out 765 users; examined before; projections, not a trained head):
  - SM187 (`stage0-sm187/stage0.json`), vs the app curve (B-app):
    - B-ref −0.162% [−0.225, −0.104];
    - WPs −0.083% [−0.131, −0.031] (51% of B-ref's gain);
    - WPx −0.103% [−0.146, −0.062] (64%; post-hoc amendment, report only);
    - WPx vs B-ref +0.059% [+0.018, +0.110].
  - SM91s2 (`stage0/stage0.json`): WPs −0.075%, WPx −0.097%.
  - These are proxies for what a head trained under the constraint could reach. They are not results of such a head.
- **Expected positioning:** a gain in a deployable (monotone) curve. It is not expected to beat SM187's full research curve.

## B: new users for Big (EX11), a data-diversity candidate
- **Status:** unregistered. If run, it would consume the unused pool.
- **Prior evidence:** SM65. An older Big trained one extra epoch on 3,969 new users gave instant −0.03% [−0.04, −0.03] and curve −0.17% [−0.29, −0.05].
  - **SM65's control was the model without that epoch (unmatched).** The gain mixes new users with an extra epoch.
  - SM198 later found an extra pass on Big's own users gives instant 0.000% and curve +0.07%.
- **Pool count reconciliation:**
  - 1,886 = the EX05 eligibility rule **without** its review cap (3,151 eligible − 1,265 S/C).
  - 1,863 = **with** the cap of at most 650,000 reviews (3,128 − 1,265).
  - The difference is the 23 users above the cap. The training list would be fixed at registration, cap rule stated.

## Comparison frame for the next choice (from the main session)
- **Primary question:** can Big predict, **before the learner answers**, which memories are at risk, and how that risk changes if we wait?
- **For each serious candidate, state:**
  - the strongest baseline it could beat;
  - when the forecast is issued;
  - what observation demonstrates a gain.
- **Baselines:**
  - instant claims: vs SM188;
  - future-recall claims: vs SM187's full research curve, with the app curve reported separately.
- **Separate** real-answer prediction gains from deployability gains.
- **Scarce resources:** fresh users and trustworthy confirmation. GPU time is available for a substantive hypothesis.
