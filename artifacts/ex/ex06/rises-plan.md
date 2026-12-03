# EX06 follow-up (descriptive): where the residual-inclusive Big curves rise, and where the projection changes predictions

Committed before the analysis runs.
- **Post-hoc and descriptive.** Nothing here is a go rule, and nothing reopens EX06's registered stop.
- **Data:** EX01's Big held-out benchmark dump (765 users, 31.37M curves), previously examined.

## Questions

1. **Where in time do REF curves rise** (p_full(t) increasing), how large are the rises, and how long do they last? Split by whether the review follows a lapse (previous answer Again) and by card answer number.
2. **Where at the actual benchmark delays does EX06's projection P change predictions,** and how do those changes account for the loss difference between P and REF?

## Definitions

**Curve resolution.** Each curve is evaluated on G257: EX06's 129-point grid plus the ln-midpoint of every adjacent pair, from 1 s to 36,500 days.

**Rise.** A maximal run of consecutive grid steps with p increasing by more than 1e-9, from t_a to t_b. For each rise:
- start time t_a;
- duration ratio t_b / t_a;
- magnitude p(t_b) − p(t_a).

**Per-curve summaries:**
- the number of rises;
- the largest rise: its magnitude, start-time bin and duration;
- the total rise magnitude.

**Start-time bins:** < 1 min, 1-10 min, 10-60 min, 1-6 h, 6-24 h, 1-7 d, 7-30 d, 30-365 d, ≥ 1 y.

**Aggregates.** Rise counts and summed magnitude by start-time bin:
- overall;
- for curves preceding a post-lapse review vs other reviews;
- by card answer number (≤ 3, 4-16, 17+).

**Projection at benchmark delays.** For each benchmark review:
- Δp = P(t) − p_full(t) at its real delay t;
- the loss differences L(P) − L(REF) and L(P) − L(C0).

These are summed by delay bin (same bins as the start-time bins) × post-lapse status. The report gives:
- the share of the total L(P) − L(REF) difference in each cell;
- the distribution of |Δp| per cell.

## Reading

- **What it is.** Descriptive only. It reports where rises and projection changes occur, and how the loss difference is distributed.
- **What it does not establish.** It does not show that monotonicity necessarily prevents retaining the residual's benefit. EX06 tested one equal-weight projection; another construction, such as weighted projection or a trained monotone head, could behave differently. No such construction is designed or run here.
