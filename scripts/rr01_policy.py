"""RR01 E2 policy: the reference implementation of randomized next-interval assignment.

The client (Rust/Python) must reproduce `assign()` exactly; `python scripts/rr01_policy.py --vectors OUT.json` writes
test vectors for that, and the converter uses the same functions to verify logged assignments and rebuild shadow
controls. Model-independent: the draw depends only on (salt, card id, previous answer id) and the base interval the
scheduler produced, never on a memory model's prediction.

Definitions
- Opportunity: the answer states of a card in the Review state are displayed on an enrolled desktop device, in an
  enrolled preset, the card has no open assignment, and the chosen-grade base interval allows a range (below).
  Every opportunity is logged (arm 1 treated, arm 0 control) when its card is answered or abandoned.
- Draws: u_k = SHA-256("rr01|<salt>|<card id>|<prev_rid>|<k>") read as a big-endian 64-bit integer / 2^64, for
  k in {"select", "m", "round"}. prev_rid = id of the card's most recent revlog row with ease 1..4 (0 if none).
  The salt is a random 32-hex-digit string per research device (client store, not synced; exported in rr01_meta
  and rr01_devices).
- Selection: arm = 1 if u_select < q.
- Range: a_eff = min(a(base), 1 + E / base, max_ivl / base, base / min_ivl), where a(base) is the band's half-width
  factor, E the absolute extension cap (days), max_ivl the preset's maximum interval and [min_ivl, max_ivl] also any
  interval bounds a scheduling add-on sets for the card (Dynamic Desired Retention field rules). The range shrinks
  symmetrically, so the multiplier stays log-symmetric: P(m) = P(1/m). Not an opportunity if base < min_base,
  base is outside the bounds, or a_eff < A_MIN. E2T also shrinks it to keep the target inside its bounds
  (`assign_target`).
- Multiplier: m = exp((2 u_m - 1) ln a_eff), log-uniform on [1/a_eff, a_eff].
- Interval: x = m * base; t = floor(x) or floor(x) + 1, upper with probability ln(x / floor x) / ln((floor x + 1) /
  floor x) decided by u_round (log-stochastic rounding: E[ln t] = ln x, so E[ln(t / base)] = E[ln m] = 0). Requires
  base >= a_eff so that floor(x) >= 1. Integer intervals cannot make P(t) = P(base^2 / t) exact; the realized
  distribution of t given base is known exactly (`interval_distribution`), so propensities stay exact.
- Answer time (client implementation, `assign_answer`): the draw is applied after the user grades, to the interval
  the scheduler produced for the chosen passing grade. Answer buttons always show the scheduler's own intervals, so
  the preview never depends on the arm and the grade is a pre-treatment variable. Again is never modified.
  t = min(log_round(m * base, u_round), max_ivl); there is no cross-grade ordering step.
- Populations (each its own opt-in and rate q; disjoint by the card's state before the answer, so a graduation is
  never E2 whatever its interval): E2/E2T review passes with base >= 4 days; E2S/E2ST review passes with base 1-3
  days; E2L/E2LT graduation of a new or learning card (any base); E2R/E2RT graduation from relearning (any base;
  min_ivl includes the deck's minimum lapse interval, logged as payload min_ivl). These "floor_cut" policies do not
  shrink the range symmetrically (it would vanish at base 1): hi = min(a(base), 1 + E / base, max_ivl / base),
  lo = max(1 / hi, min_ivl / base), m = exp(ln lo + u_m (ln hi - ln lo)), log-uniform on [lo, hi]; an opportunity
  needs hi >= A_MIN and hi / lo >= A_MIN. At base 1: t is 1 or 2 days, half each. Rounding as above (E[ln t] =
  E[ln m] + ln base); at base 3 it reaches 1 day with probability 0.043 (outside [lo, hi] * base, as E2 at base 5).
  a_eff is logged as hi; lo is recomputable from the policy and the logged base, max_ivl and payload min_ivl.
- `assign` (all grades, labels showing assigned intervals) is the earlier display-time variant, kept for the
  analyses that used it. It is not what the client implements.
"""
import hashlib
import json
import math
import sys

A_MIN = 1.1

POLICIES = {
    # Phase 1: symmetric [0.5, 2], absolute extension cap +180 days (binds only for base > 180 d)
    ("E2", 1): {"q": 0.02, "bands": [[None, 2.0]], "extension_cap_days": 180, "min_base_days": 4},
    # Candidate expansion (not active): [0.25, 4] up to base 90 d, [0.5, 2] above; cap +180 d
    ("E2", 2): {"q": 0.02, "bands": [[90, 4.0], [None, 2.0]], "extension_cap_days": 180, "min_base_days": 4},
}
# E2T (RWKV-Instant): the same range on the companion interval, mapped to a target (`assign_target`)
TARGET_POLICIES = {("E2T", 1): {"q": 0.02, "bands": [[None, 2.0]], "extension_cap_days": 180, "min_base_days": 4}}
# Short reviews and graduations (each population with its own opt-in and rate; see the docstring)
_SHORT = {"q": 0.02, "bands": [[None, 2.0]], "extension_cap_days": 180, "min_base_days": 1, "floor_cut": True}
SHORT_POLICIES = {("E2S", 1): dict(_SHORT, max_base_days=3), ("E2L", 1): dict(_SHORT), ("E2R", 1): dict(_SHORT)}
SHORT_TARGET_POLICIES = {("E2ST", 1): dict(_SHORT, max_base_days=3), ("E2LT", 1): dict(_SHORT),
                         ("E2RT", 1): dict(_SHORT)}
# Unified assignments (current clients): the same draws and ranges as E2 v1 / E2S / E2L / E2R v1, for the card's next
# review under any scheduler. The multiplier sets the stored (fallback) interval; on RWKV-Instant it also moves the
# target the card is scored with, in memory, to `unified_target` until the next answer on any device (mech 2 records
# with base_target / assigned_target filled in when the device ran Instant).
UNIFIED_POLICIES = {("E2", 3): dict(POLICIES[("E2", 1)]), ("E2S", 2): dict(_SHORT, max_base_days=3),
                    ("E2L", 2): dict(_SHORT), ("E2R", 2): dict(_SHORT)}


def policy_params(name, version):
    key = (name, version)
    return (POLICIES.get(key) or TARGET_POLICIES.get(key) or SHORT_POLICIES.get(key)
            or SHORT_TARGET_POLICIES.get(key) or UNIFIED_POLICIES.get(key))


def is_unified(name, version):
    return (name, int(version or 0)) in UNIFIED_POLICIES


def draw(salt, cid, prev_rid, stream):
    h = hashlib.sha256(f"rr01|{salt}|{int(cid)}|{int(prev_rid)}|{stream}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def band_factor(params, base):
    for max_base, a in params["bands"]:
        if max_base is None or base <= max_base:
            return float(a)
    return 1.0


def a_effective(params, base, max_ivl=36500, min_ivl=1):
    """Half-width factor: the band's, shrunk symmetrically to the absolute cap and to the interval bounds
    [min_ivl, max_ivl] (the preset's maximum interval, and bounds a scheduling add-on sets for the card)."""
    a = band_factor(params, base)
    return min(a, 1 + params["extension_cap_days"] / base, max_ivl / base, base / max(1, min_ivl))


def m_range(params, base, max_ivl=36500, min_ivl=1):
    """Support [lo, hi] of the multiplier: symmetric [1/a_eff, a_eff], or for floor_cut policies cut only at the
    minimum interval."""
    if not params.get("floor_cut"):
        a = a_effective(params, base, max_ivl, min_ivl)
        return 1 / a, a
    hi = min(band_factor(params, base), 1 + params["extension_cap_days"] / base, max_ivl / base)
    return max(1 / hi, max(1, min_ivl) / base), hi


def is_opportunity(params, base, max_ivl=36500, min_ivl=1):
    if base < max(params["min_base_days"], min_ivl) or base > max_ivl:
        return False
    if params.get("max_base_days") is not None and base > params["max_base_days"]:
        return False
    if params.get("floor_cut"):
        lo, hi = m_range(params, base, max_ivl, min_ivl)
        return hi >= A_MIN and hi / lo >= A_MIN
    a = a_effective(params, base, max_ivl, min_ivl)
    return a >= A_MIN and base >= a


def multiplier(params, u_m, lo, hi):
    if not params.get("floor_cut"):
        return math.exp((2 * u_m - 1) * math.log(hi))
    return math.exp(math.log(lo) + u_m * (math.log(hi) - math.log(lo)))


def log_round(x, u):
    lo = math.floor(x)
    if x <= lo or lo < 1:
        return max(1, lo)
    p_hi = math.log(x / lo) / math.log((lo + 1) / lo)
    return lo + 1 if u < p_hi else lo


def assign(salt, cid, prev_rid, bases, params, max_ivl=36500, chosen=3):
    """bases: {grade: base interval (days)} for the passing grades the scheduler produced (2 Hard, 3 Good, 4 Easy).
    Returns the full assignment record for the chosen grade (also the assigned intervals for all grades)."""
    base = int(bases[chosen])
    u_sel, u_m, u_r = (draw(salt, cid, prev_rid, k) for k in ("select", "m", "round"))
    rec = {"u_select": u_sel, "u_m": u_m, "u_round": u_r, "p_select": params["q"], "base_ivl": base,
           "opportunity": is_opportunity(params, base, max_ivl)}
    if not rec["opportunity"]:
        return rec
    a = a_effective(params, base, max_ivl)
    m = math.exp((2 * u_m - 1) * math.log(a))
    rec.update(arm=int(u_sel < params["q"]), a_eff=a, m=m)
    assigned = {}
    prev = 0
    for g in sorted(bases):
        b = int(bases[g])
        if not is_opportunity(params, b, max_ivl):
            t = b  # grade without a valid range keeps its interval
        else:
            ag = a_effective(params, b, max_ivl)
            mg = math.exp((2 * u_m - 1) * math.log(ag))  # same quantile of the grade's own range
            t = min(log_round(mg * b, u_r), max_ivl)
        t = max(t, prev + 1) if prev else t
        assigned[g] = t
        prev = t
    rec["assigned_by_grade"] = assigned
    rec["assigned_ivl"] = assigned[chosen] if rec["arm"] == 1 else base
    rec["counterfactual_ivl"] = assigned[chosen]  # what a treated draw would have given (shadow control)
    return rec


def draw_bits(salt, cid, prev_rid, stream):
    h = hashlib.sha256(f"rr01|{salt}|{int(cid)}|{int(prev_rid)}|{stream}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def assign_answer(salt, cid, prev_rid, base, params, q=None, max_ivl=36500, min_ivl=1):
    """Answer-time assignment for the chosen grade's base interval (what the client implements). min_ivl and
    max_ivl bound the assigned interval; the range shrinks symmetrically to stay inside them."""
    q = params["q"] if q is None else q
    base = int(base)
    u_sel, u_m, u_r = (draw(salt, cid, prev_rid, k) for k in ("select", "m", "round"))
    rec = {"u_select": u_sel, "u_m": u_m, "u_round": u_r, "p_select": q, "base_ivl": base,
           "bits": {k: str(draw_bits(salt, cid, prev_rid, k)) for k in ("select", "m", "round")},
           "opportunity": is_opportunity(params, base, max_ivl, min_ivl)}
    if not rec["opportunity"]:
        return rec
    lo, a = m_range(params, base, max_ivl, min_ivl)
    m = multiplier(params, u_m, lo, a)
    t = max(1, min_ivl, min(log_round(m * base, u_r), max_ivl))
    rec.update(arm=int(u_sel < q), a_eff=a, m=m, counterfactual_ivl=t)
    if params.get("floor_cut"):
        rec["m_lo"] = lo
    rec["assigned_ivl"] = t if rec["arm"] == 1 else base
    return rec


# Reference curve shape for E2T: the steepest FSRS-6 decay (lower bound of w20). Fixed, so the mapping is
# model-independent; and on any power curve with decay >= 0.1 the realized time ratio stays within [1/m, m], so E2T
# never extends a review beyond what E2's range and +180-day cap allow (flatter curves see a compressed range).
REFERENCE_DECAY = 0.1
TARGET_BOUNDS = (0.5, 0.99)


def threshold(r0, m, decay=REFERENCE_DECAY):
    """E2T (RWKV-Instant): target retention reached at m times the time to reach r0 on the reference power curve
    R(t) = (1 + f t / S) ** -decay. Independent of S, so of the card's memory state."""
    r0 = min(max(r0, 0.01), 0.999)
    x = r0 ** (-1.0 / decay) - 1.0
    return min(max((1.0 + m * x) ** (-decay), TARGET_BOUNDS[0]), TARGET_BOUNDS[1])


def round_target(r, u, lo=TARGET_BOUNDS[0], hi=TARGET_BOUNDS[1]):
    """Stochastic rounding to the 0.01 grid Anki saves a card's own target on (E[result] = r), with u = u_round,
    kept inside [lo, hi] (grid values)."""
    cents = r * 100.0
    floor = math.floor(cents + 1e-9)
    out = (floor + (1 if u < cents - floor - 1e-12 else 0)) / 100.0
    return min(max(out, lo), hi)


def target_bounds(lo=None, hi=None):
    """Allowed targets: TARGET_BOUNDS intersected with user-configured bounds (e.g. a preset's Dynamic DR range),
    on the 0.01 grid."""
    lo = TARGET_BOUNDS[0] if lo is None else max(TARGET_BOUNDS[0], lo)
    hi = TARGET_BOUNDS[1] if hi is None else min(TARGET_BOUNDS[1], hi)
    return math.ceil(lo * 100 - 1e-9) / 100, math.floor(hi * 100 + 1e-9) / 100


def unified_target(target, m, u_round, lo=TARGET_BOUNDS[0], hi=TARGET_BOUNDS[1]):
    """Unified assignment on RWKV-Instant: the target the card is scored with, given the target it would otherwise
    have (the card's, or a Dynamic Desired Retention rule's, as resolved at scoring time). threshold(target, m), rounded
    with the assignment's rounding draw and kept in [lo, hi]; a target already outside (lo, hi) is left as it is.
    Unlike E2T, m is not narrowed to keep the target inside the bounds: the realized target is recorded."""
    if not lo < target < hi:
        return target
    return round_target(threshold(target, m), u_round, lo, hi)


def _x(r, decay=REFERENCE_DECAY):
    return r ** (-1.0 / decay) - 1.0


def assign_target(salt, cid, prev_rid, base, r0, params, q=None, max_ivl=36500, min_ivl=1, lo=None, hi=None):
    """E2T (RWKV-Instant): the target r0 the scheduler resolved for the chosen grade becomes
    threshold(r0, m), rounded to the saved grid. The range of m shrinks symmetrically so the target stays inside
    [lo, hi]; the interval caps of E2 apply to the companion interval `base`."""
    q = params["q"] if q is None else q
    base = int(base)
    lo, hi = target_bounds(lo, hi)
    u_sel, u_m, u_r = (draw(salt, cid, prev_rid, k) for k in ("select", "m", "round"))
    rec = {"u_select": u_sel, "u_m": u_m, "u_round": u_r, "p_select": q, "base_ivl": base, "base_target": r0,
           "target_lo": lo, "target_hi": hi,
           "bits": {k: str(draw_bits(salt, cid, prev_rid, k)) for k in ("select", "m", "round")}}
    ok = is_opportunity(params, base, max_ivl, min_ivl) and lo < r0 < hi
    m_lo, a = target_m_range(params, base, r0, lo, hi, max_ivl, min_ivl) if ok else (1.0, 0.0)
    rec["opportunity"] = ok and a >= A_MIN and a / m_lo >= A_MIN
    if not rec["opportunity"]:
        return rec
    m = multiplier(params, u_m, m_lo, a)
    r = round_target(threshold(r0, m), u_r, lo, hi)
    rec.update(arm=int(u_sel < q), a_eff=a, m=m, counterfactual_target=r)
    if params.get("floor_cut"):
        rec["m_lo"] = m_lo
    rec["assigned_target"] = r if rec["arm"] == 1 else r0
    return rec


def target_m_range(params, base, r0, lo, hi, max_ivl=36500, min_ivl=1):
    """Multiplier support of a target assignment: the interval range, cut so the target stays in [lo, hi] (m > 1
    lowers the target). Symmetric policies shrink both sides together, as before."""
    if not params.get("floor_cut"):
        a = min(a_effective(params, base, max_ivl, min_ivl), _x(lo) / _x(r0), _x(r0) / _x(hi))
        return 1 / a, a
    m_lo, a = m_range(params, base, max_ivl, min_ivl)
    return max(m_lo, _x(hi) / _x(r0)), min(a, _x(lo) / _x(r0))


def logged_a_eff(rec):
    """Half-width factor of a logged opportunity, recomputed from its policy and logged context (base interval,
    max_ivl, payload min_ivl / target_bounds, base_target): defined identically for both arms, so follow-up criteria
    built on it are fixed at assignment. None if it cannot be recomputed."""
    params = policy_params(rec.get("policy"), int(rec.get("version") or 0))
    base = int(rec.get("base_ivl") or 0)
    if params is None or base <= 0:
        return None
    try:
        payload = json.loads(rec.get("payload") or "{}")
    except ValueError:
        payload = {}
    max_ivl = int(rec.get("max_ivl") or 36500)
    min_ivl = int(payload.get("min_ivl") or 1)
    a = m_range(params, base, max_ivl, min_ivl)[1]
    if int(rec.get("mech") or 0) == 3:
        r0 = rec.get("base_target")
        if r0 is None:
            return None
        lo, hi = target_bounds(*(payload.get("target_bounds") or (None, None)))
        if not lo < r0 < hi:
            return None
        a = target_m_range(params, base, r0, lo, hi, max_ivl, min_ivl)[1]
    return a


def target_vectors():
    """Test vectors for `assign_target` (client: qt/aqt/research/e2t-policy-vectors.json)."""
    salt = "fedcba9876543210fedcba9876543210"
    params = {"q": 0.02, "bands": [[None, 2.0]], "extension_cap_days": 180, "min_base_days": 4}
    cases = []
    grid = [(0.9, None, None, 20, 36500, 1), (0.8, None, None, 7, 36500, 1), (0.95, None, None, 60, 36500, 1),
            (0.985, None, None, 30, 36500, 1), (0.9, 0.85, 0.93, 30, 36500, 1), (0.859, 0.3, 0.995, 15, 36500, 1),
            (0.7, 0.65, None, 400, 365, 1), (0.9, None, None, 3, 36500, 1), (0.9, None, None, 30, 36500, 20),
            (0.5, None, None, 30, 36500, 1), (0.99, None, None, 30, 36500, 1), (0.9, 0.89, 0.91, 30, 36500, 1)]
    for i, (r0, lo, hi, base, max_ivl, min_ivl) in enumerate(grid):
        for q in (0.02, 0.5):
            cid, prev = 1700000000100 + i, 1712000000000 + 7919 * i
            cases.append({"q": q, "salt": salt, "cid": cid, "prev_rid": prev, "base": base, "r0": r0, "lo": lo,
                          "hi": hi, "max_ivl": max_ivl, "min_ivl": min_ivl,
                          "expected": assign_target(salt, cid, prev, base, r0, params, q, max_ivl, min_ivl, lo, hi)})
    return cases


def answer_vectors():
    """Test vectors for `assign_answer` (client: qt/aqt/research/e2-policy-vectors.json)."""
    salt = "0123456789abcdef0123456789abcdef"
    cases = []
    grid = [(1700000000001, 1712000000000, 5, 36500), (1700000000002, 1712000000123, 31, 36500),
            (1700000000003, 0, 400, 36500), (1700000000004, 1712000009999, 3, 36500),
            (1700000000005, 1712000005555, 200, 365), (1700000000006, 1712000000777, 365, 365),
            (1700000000007, 1712000004444, 4, 36500), (1700000000008, 1712000008888, 90, 36500),
            (1700000000010, 1712000001234, 91, 36500), (1700000000011, 1712000002345, 1200, 36500)]
    for cid, prev, base, maxivl in grid:
        for pol, params in POLICIES.items():
            for q in (params["q"], 0.5):
                cases.append({"policy": pol[0], "version": pol[1], "q": q, "salt": salt, "cid": cid,
                              "prev_rid": prev, "base": base, "max_ivl": maxivl,
                              "expected": assign_answer(salt, cid, prev, base, params, q, maxivl)})
    for pol, params in POLICIES.items():  # forced treated draws at the default rate
        p = 1712000000000
        while draw(salt, 1700000000009, p, "select") >= params["q"]:
            p += 1
        for base in (15, 150):
            cases.append({"policy": pol[0], "version": pol[1], "q": params["q"], "salt": salt,
                          "cid": 1700000000009, "prev_rid": p, "base": base, "max_ivl": 36500,
                          "expected": assign_answer(salt, 1700000000009, p, base, params, None, 36500)})
    return cases


def interval_distribution(params, base, max_ivl=36500, min_ivl=1):
    """Exact P(t | base) under the policy (treated arm), for propensities and symmetry checks."""
    m_lo, a = m_range(params, base, max_ivl, min_ivl)
    L = math.log(a) - math.log(m_lo)
    out = {}
    lo_t, hi_t = math.floor(base * m_lo), math.floor(base * a) + 1
    for t0 in range(max(1, lo_t), hi_t + 1):
        # x in [t0, t0 + 1): m = x / base, density of ln m uniform on [ln m_lo, ln a]
        x0, x1 = max(t0, base * m_lo), min(t0 + 1, base * a)
        if x1 <= x0:
            continue
        # P(lo = t0 and x in [x0, x1)) split into t0 and t0 + 1 by the log-stochastic rule, integrated in ln x
        n = 64
        for k in range(n):
            xa = math.exp(math.log(x0) + (k + 0.5) / n * (math.log(x1) - math.log(x0)))
            w = (math.log(x1) - math.log(x0)) / n / L
            p_hi = math.log(xa / t0) / math.log((t0 + 1) / t0)
            out[t0] = out.get(t0, 0) + w * (1 - p_hi)
            out[t0 + 1] = out.get(t0 + 1, 0) + w * p_hi
    return {t: p for t, p in sorted(out.items()) if p > 1e-12}


def short_vectors():
    """Test vectors for the short-interval and graduation policies (client: e2s-policy-vectors.json): interval
    policies through `assign_answer`, target policies through `assign_target`."""
    salt = "00112233445566778899aabbccddeeff"
    cases = []
    grid = [(1, 36500, 1), (2, 36500, 1), (3, 36500, 1), (2, 36500, 2), (3, 36500, 3), (1, 1, 1), (3, 3, 1),
            (4, 36500, 1), (10, 36500, 1), (25, 30, 1), (400, 36500, 1), (1, 36500, 2)]
    for i, (base, max_ivl, min_ivl) in enumerate(grid):
        for pol, params in SHORT_POLICIES.items():
            for q in (0.02, 0.5):
                cid, prev = 1700000000200 + i, 1713000000000 + 104729 * i
                cases.append({"policy": pol[0], "version": pol[1], "q": q, "salt": salt, "cid": cid,
                              "prev_rid": prev, "base": base, "max_ivl": max_ivl, "min_ivl": min_ivl,
                              "expected": assign_answer(salt, cid, prev, base, params, q, max_ivl, min_ivl)})
    tgrid = [(0.9, None, None, 1), (0.9, None, None, 2), (0.85, None, None, 3), (0.9, None, None, 12),
             (0.95, 0.9, 0.96, 1), (0.6, 0.55, None, 2), (0.98, None, None, 1)]
    for i, (r0, lo, hi, base) in enumerate(tgrid):
        for pol, params in SHORT_TARGET_POLICIES.items():
            for q in (0.02, 0.5):
                cid, prev = 1700000000300 + i, 1714000000000 + 7907 * i
                cases.append({"policy": pol[0], "version": pol[1], "q": q, "salt": salt, "cid": cid,
                              "prev_rid": prev, "base": base, "r0": r0, "lo": lo, "hi": hi, "max_ivl": 36500,
                              "min_ivl": 1,
                              "expected": assign_target(salt, cid, prev, base, r0, params, q, 36500, 1, lo, hi)})
    return cases


def vectors():
    salt = "0123456789abcdef0123456789abcdef"
    cases = []
    for k, (cid, prev, bases, maxivl, chosen) in enumerate([
            (1700000000001, 1712000000000, {2: 3, 3: 5, 4: 9}, 36500, 3),
            (1700000000002, 1712000000123, {2: 20, 3: 31, 4: 45}, 36500, 2),
            (1700000000003, 0, {2: 250, 3: 400, 4: 600}, 36500, 3),
            (1700000000004, 1712000009999, {2: 1, 3: 2, 4: 4}, 36500, 4),
            (1700000000005, 1712000005555, {2: 120, 3: 200, 4: 300}, 365, 3)]):
        for pol in POLICIES:
            r = assign(salt, cid, prev, bases, POLICIES[pol], maxivl, chosen)
            cases.append({"policy": pol[0], "version": pol[1], "salt": salt, "cid": cid, "prev_rid": prev,
                          "bases": bases, "max_ivl": maxivl, "chosen": chosen, "expected": r})
    # force a treated draw: scan prev_rid until u_select < q for one case per policy
    for pol in POLICIES:
        p = 1712000000000
        while draw(salt, 1700000000009, p, "select") >= POLICIES[pol]["q"]:
            p += 1
        r = assign(salt, 1700000000009, p, {2: 10, 3: 15, 4: 25}, POLICIES[pol], 36500, 3)
        cases.append({"policy": pol[0], "version": pol[1], "salt": salt, "cid": 1700000000009, "prev_rid": p,
                      "bases": {2: 10, 3: 15, 4: 25}, "max_ivl": 36500, "chosen": 3, "expected": r})
    return cases


if __name__ == "__main__":
    if "--target-vectors" in sys.argv:
        with open(sys.argv[sys.argv.index("--target-vectors") + 1], "w") as f:
            json.dump(target_vectors(), f, indent=1)
    elif "--answer-vectors" in sys.argv:
        with open(sys.argv[sys.argv.index("--answer-vectors") + 1], "w") as f:
            json.dump(answer_vectors(), f, indent=1)
    elif "--short-vectors" in sys.argv:
        with open(sys.argv[sys.argv.index("--short-vectors") + 1], "w") as f:
            json.dump(short_vectors(), f, indent=1)
    elif "--vectors" in sys.argv:
        json.dump(vectors(), open(sys.argv[sys.argv.index("--vectors") + 1], "w"), indent=1)
    elif "--check" in sys.argv:
        for pol, params in list(POLICIES.items()) + list(SHORT_POLICIES.items()):
            for base in (1, 2, 3, 4, 7, 30, 100, 200, 400):
                if not is_opportunity(params, base):
                    print(pol, base, "not an opportunity"); continue
                d = interval_distribution(params, base)
                mean_log = sum(p * math.log2(t / base) for t, p in d.items())
                print(pol, base, f"range_m={m_range(params, base)[0]:.3f}..{m_range(params, base)[1]:.3f} sum={sum(d.values()):.4f} "
                      f"E[log2 t/base]={mean_log:+.4f} P(shorter)={sum(p for t, p in d.items() if t < base):.3f} "
                      f"P(longer)={sum(p for t, p in d.items() if t > base):.3f} range={min(d)}..{max(d)}")
