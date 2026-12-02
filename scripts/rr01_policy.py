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
  The salt is a per-collection random 32-hex-digit string (synced config, exported in rr01_meta).
- Selection: arm = 1 if u_select < q.
- Range: a_eff = min(a(base), 1 + E / base, max_ivl / base), where a(base) is the band's half-width factor, E the
  absolute extension cap (days) and max_ivl the preset's maximum interval. The range shrinks symmetrically, so the
  multiplier stays log-symmetric: P(m) = P(1/m). Not an opportunity if base < min_base or a_eff < A_MIN.
- Multiplier: m = exp((2 u_m - 1) ln a_eff), log-uniform on [1/a_eff, a_eff].
- Interval: x = m * base; t = floor(x) or floor(x) + 1, upper with probability ln(x / floor x) / ln((floor x + 1) /
  floor x) decided by u_round (log-stochastic rounding: E[ln t] = ln x, so E[ln(t / base)] = E[ln m] = 0). Requires
  base >= a_eff so that floor(x) >= 1. Integer intervals cannot make P(t) = P(base^2 / t) exact; the realized
  distribution of t given base is known exactly (`interval_distribution`), so propensities stay exact.
- Grades: the same m and u_round apply to Hard, Good and Easy (labels show the assigned intervals); strict order
  Hard < Good < Easy is restored by +1 day where rounding collides, as the client does for its own intervals.
  Again is never modified.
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


def draw(salt, cid, prev_rid, stream):
    h = hashlib.sha256(f"rr01|{salt}|{int(cid)}|{int(prev_rid)}|{stream}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def band_factor(params, base):
    for max_base, a in params["bands"]:
        if max_base is None or base <= max_base:
            return float(a)
    return 1.0


def a_effective(params, base, max_ivl=36500):
    a = band_factor(params, base)
    a = min(a, 1 + params["extension_cap_days"] / base, max_ivl / base)
    return a


def is_opportunity(params, base, max_ivl=36500):
    if base < params["min_base_days"]:
        return False
    a = a_effective(params, base, max_ivl)
    return a >= A_MIN and base >= a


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


def interval_distribution(params, base, max_ivl=36500):
    """Exact P(t | base) under the policy (treated arm), for propensities and symmetry checks."""
    a = a_effective(params, base, max_ivl)
    L = math.log(a)
    out = {}
    lo_t, hi_t = math.floor(base / a), math.floor(base * a) + 1
    for t0 in range(max(1, lo_t), hi_t + 1):
        # x in [t0, t0 + 1): m = x / base, density of ln m uniform on [-L, L]
        x0, x1 = max(t0, base / a), min(t0 + 1, base * a)
        if x1 <= x0:
            continue
        # P(lo = t0 and x in [x0, x1)) split into t0 and t0 + 1 by the log-stochastic rule, integrated in ln x
        n = 64
        for k in range(n):
            xa = math.exp(math.log(x0) + (k + 0.5) / n * (math.log(x1) - math.log(x0)))
            w = (math.log(x1) - math.log(x0)) / n / (2 * L)
            p_hi = math.log(xa / t0) / math.log((t0 + 1) / t0)
            out[t0] = out.get(t0, 0) + w * (1 - p_hi)
            out[t0 + 1] = out.get(t0 + 1, 0) + w * p_hi
    return {t: p for t, p in sorted(out.items()) if p > 1e-12}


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
    if "--vectors" in sys.argv:
        json.dump(vectors(), open(sys.argv[sys.argv.index("--vectors") + 1], "w"), indent=1)
    elif "--check" in sys.argv:
        for pol, params in POLICIES.items():
            for base in (2, 3, 4, 7, 30, 100, 200, 400):
                if not is_opportunity(params, base):
                    print(pol, base, "not an opportunity"); continue
                d = interval_distribution(params, base)
                mean_log = sum(p * math.log2(t / base) for t, p in d.items())
                print(pol, base, f"a_eff={a_effective(params, base):.3f} sum={sum(d.values()):.4f} "
                      f"E[log2 t/base]={mean_log:+.4f} P(shorter)={sum(p for t, p in d.items() if t < base):.3f} "
                      f"P(longer)={sum(p for t, p in d.items() if t > base):.3f} range={min(d)}..{max(d)}")
