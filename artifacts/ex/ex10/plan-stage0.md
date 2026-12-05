# EX10 stage 0: can a monotone Big curve keep the residual's gain where reviews actually happen? (written before it runs)

**Question (main session, 2026-12-05).** Can a learned monotone curve head keep the residual's short-delay, post-lapse benefit while keeping accurate day-scale predictions?
- EX06 projected the curve with **unit weights** on a log grid. It kept about a third of REF's gain (−0.057% of −0.156%) and lost it in post-lapse first-hour reviews.
- A head trained under the constraint would instead fit monotone curves where reviews actually happen.

**Proxy.** Weighted isotonic regression minimises every Bregman divergence, Bernoulli log loss included. So the projection of REF weighted by the delay density of the curve's stratum (WPs) is the best monotone curve for those delays, if REF were the true conditional recall.
- That approximates what training under the constraint could reach.
- It is not a bound: training also moves the representation, and REF is not the truth.
- **Strata, known when the curve is issued:** the issuing answer was Again (after-lapse) × the predicted answer number (1–3, 4–16, 17+) × the issuing answer was a same-day or first step.
- **Densities:** pooled over the other half of the users (2-fold, `default_rng(10)`).
- **Report only:** WPu, the same with the user's own stratum density. It includes the review itself (at least 200 reviews per stratum), so it is mildly optimistic.

**Data.** EX01's Big held-out benchmark dump (SM91s2, w8+s8, show-time inputs; 765 users, 31.37M reviews).
- This set is developmental and examined before (EX01, EX06, EX07, SM187).
- SM91s2, not SM187. The residual cost is the same for both: +0.15% decisive, +0.235% at 732 F6.
- The reserved Big S/C cohorts and the final test are not touched. CPU only.

**Checks.**
- C0, REF and P reproduce EX06's phase D rows.
- The weighted solver with unit weights equals EX06's PAVA.
- WPs is non-increasing on the grid.

**Reading, fixed now.** Δ% vs C0 and the share of REF's gain kept, overall and by after-lapse × delay cell, with the EX06 statistic.
- **Monotone path plausible:** WPs ≤ −0.10% vs C0 with CI upper < −0.05%. A trained monotone head then has room to clear the 0.05% bar against the shipped curve.
- **Monotone constraint binding:** WPs > −0.05% or its CI crosses −0.05%. Then no monotone curve, trained or projected, is likely to get a meaningful gain on this target, and the recommendation turns to the alternative.
- **In between:** weak, reported as such.
- The post-lapse first-hour cells answer the "short-delay benefit" part directly.

## Amendment A1 (after reading run 1, report only)

Run 1 (`stage0/stage0-run1.json`) gave the following, with all checks passing:
- WPs −0.075% [−0.122, −0.025], keeping 48% of REF's gain. That is the "in between" reading.
- WPs keeps most of the post-lapse first-hour benefit.
- WPs loses on post-lapse reviews at ≥ 1 day, where the pooled post-lapse density puts almost no weight.

WPu does better there, but it includes the review's own weight. **WPx** therefore uses the user's stratum density from the other card half (card_id parity), so a review never weights its own projection.

WPx is post-hoc and report only. The registered reading stays on WPs. Run 2 recomputes every variant (deterministic) and adds WPx.
