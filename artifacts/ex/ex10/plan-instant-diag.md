# Big instant diagnostic (written before any SM187/SM188 dump is read)

**Purpose.** Find where SM188 loses instant LogLoss on real outcomes (SM188 is Big Instant-Only with session inputs, the app's Big instant model), and SM187 (Big two-head) alongside it. Also find which show-time information both leave unexploited. The result informs one instant proposal. Nothing is selected here.

**Data.**
- Stage 0b's dumps (765 developmental Big users, REF, show-time inputs).
- Rows: the instant benchmark reviews, from SM187's benchmark dump.
- Features: computed from each user's whole revlog, causally (known when the card is shown).

**Checks.**
- The benchmark dump's p_instant equals the all-scope dump's instant_p.
- The dump's y equals the revlog.

**Slices** (report). For each slice: share of reviews and of SM188's loss, mean LogLoss for SM188 and SM187, SM188 vs SM187 Δ%, and SM188's calibration-in-the-large with a user bootstrap.
- Show-time delay bins.
- Answer number.
- Post-lapse.
- Same day.
- Session position.

**Readout.** Logistic stacking on the model's logit, 2-fold user cross-fitting (`default_rng(11)`), Δ% of summed benchmark instant LogLoss vs Platt (S1), paired user bootstrap, run for SM188 and SM187. Feature blocks:
- **B1:** the card's previous surprise (y − p of its previous review) and previous grade.
- **B2:** curve-head disagreement (SM187's curve at this delay vs the instant logit).
- **B3:** the user's recent Again share (20 and 200 reviews) and SM188's residual over the last 50.
- **B4:** same-note reviews earlier today and their Again share; the deck's recent Again share.
- **B5:** session values (already inputs; a sanity block, expected about 0).
- **B6:** delay × review-kind cells.
- **All** blocks together.

**Reading.**
- A block whose held-out gain is ≤ −0.05% with CI upper < 0 is information the model leaves unexploited at show time.
- Upstream found post-hoc screens can miss information that helps once trained in (SM28/SM70 vs session inputs), so a null here does not rule an input out. A positive does point at it.
