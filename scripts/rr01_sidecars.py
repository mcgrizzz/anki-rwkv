"""RR01 additive dataset sidecars for scripts/donations_to_dataset.py (opt-in: --sidecars). Research schema v2.

Three sidecar tables per user, next to revlogs/cards/decks. None is read by the training loader, so the existing
dataset and every consumer stay unchanged.

schedule/user_id=N/data.parquet   one row per revlogs row, joined on review_th (1-based row position, as
                                  rwkv/data_processing.get_rwkv_data numbers rows)
    review_th, ivl (revlog.ivl: interval assigned by this answer, days if > 0, -seconds for learning steps),
    last_ivl (revlog.lastIvl: the card's interval before this answer), rtype (revlog.type 0..5)

research/user_id=N/data.parquet   one row per revlogs row
    review_th
    rr_status   0 unknown, 1 confirmed not randomized, 2 timing randomized (E1 answer, or E2/E2T observation after an
                applied treated assignment). Missing metadata is never read as 1.
    rr_role     0 none, 1 E1 inserted answer, 2 E2/E2T treated opportunity answered, 3 E2/E2T observation of an
                applied treated assignment, 4 E2/E2T control opportunity answered, 5 E2/E2T observation of a control,
                6 excluded opportunity answered (eligible, matched the user's exclusions; no draw). A row that is both
                an observation and the next opportunity carries the opportunity's role; rr_class keeps the former
    rr_class    the condition this row's timing came from (the previous answer's opportunity), for analyses that
                need one label per review: 0 unknown (rr_status 0), 1 ordinary (no eligible opportunity before it;
                both this answer and the card's previous one fall outside every window or on days the enrolled
                devices covered),
                2 comparison (observation of a control), 3 randomized (observation of a treated assignment),
                4 interrupted (observation of a treated assignment the client recorded as interrupted: rr_flags
                bit 4, including a manual cancellation), 5 excluded (the previous answer was eligible but matched the
                user's exclusions, so it was never drawn), 6 not applied (observation of a treated interval
                assignment that was recorded under RWKV-Instant before unified assignments: rr_flags bit 9). Unlike
                rr_role, it is not overwritten when the same row is
                also the next opportunity. Training data is unchanged: every row is an ordinary review.
    rr_assign   row index into research_assignments (-1 none); for roles 3/5 the assignment observed
    rr_flags    on roles 3/5: bit 0 manual row (reschedule/forget) in between, bit 1 observed earlier than assigned,
                bit 2 later than assigned (study days; bits 1-2 only for interval assignments, mech 2), bit 3 override
                detected (mech 2: lastIvl of the observation differs from the assigned interval: FSRS or RWKV
                reschedule, Set Due Date, a sync conflict that dropped the assignment; mech 3: the target in force at
                the observation was not the assigned one: memory-state recompute, reschedule, a provider rule such as
                Dynamic Desired Retention owning the card's target; for an assignment applied as a transformation of
                a rule's target (client obs_flags 8), only when the transformation was never used, since following a
                rule change is intended: obs_target is then the realized target), bit 4 the client recorded an interruption
                (end_reason 2-5, 6 on a target assignment, or a manual cancellation: cancel_ms), bit 5 observation answered in a filtered deck,
                bit 6 (mech 3) target in force unknown: observed on another device or a client without research
                support (those do not show cards by target retention, so the timing is the base schedule's),
                bit 7 the deck's scheduler changed between assignment and observation,
                bit 8 (unified assignment) the observation was presented by RWKV-Instant, so its timing came from the
                randomized target, not the stored interval (bits 1-2 are then not set),
                bit 9 (earlier interval assignment, mech 2, not unified, recorded under RWKV-Instant): the Instant
                intervention was not applied: the target retention Instant presents cards by was never changed
                (rr_class 6; the observation's rr_status is 0, unknown). Whether the stored interval itself was
                changed is bit 10, a separate fact,
                bit 10 (with bit 9, treated): the stored (fallback) interval was actually changed (assigned_ivl differs
                from base_ivl) and still held at the observation (lastIvl equals assigned_ivl: no bit 3), so a
                scheduler reading the stored interval would have used the changed one,
                bit 11 the assignment's scheduler label was inferred afterwards from the card's preset at the time of
                the repair (early test builds that misread nested RWKV presets; payload "scheduler_source":
                "current_preset", original label in "recorded_scheduler", "preset_changed_since" true when the
                preset was saved after the record), not recorded at the answer: bits 8-9 and rr_class 6 then rest on
                that inference.
                Unified assignments (E2 v3, E2S/E2L/E2R v2: one draw for the card's next review under any scheduler)
                take the interval flags when presented by an interval scheduler, the target flags (bits 3, 6) and bit
                8 when presented by RWKV-Instant; bit 6 also marks a unified observation whose presenting scheduler
                is unknown (observed on a device without research support).
                (Grade Now answers are visible as duration 0 in revlogs.) Manual rows = every ease-0 revlog row:
                Manual (type 4: Set Due Date, Forget) and Rescheduled (type 5: FSRS reschedule on change).

research_assignments/user_id=N/data.parquet   one row per logged assignment or opportunity (treated AND control,
                completed or not), so analyses can be intention-to-treat
    device, seq, mech (1 E1, 2 E2 interval, 3 E2T target retention: RWKV-Instant), policy, version, arm (1 treated, 0 control), card_id, prev_rid, opp_ms,
    u_select, u_m, u_round, p_select, a_eff, m, base_ivl, assigned_ivl (treated: applied interval; control: base),
    counterfactual_ivl (interval a treated draw gives), max_ivl, grade, scheduler (1 FSRS, 2 RWKV-Curve, 3 Instant),
    hold_until_ms, pool_size (E1), outcome (1 applied, 2 Again chosen, 4 displayed not answered, 5 answered on a
    path that bypassed the hook, 6 not eligible at answer), end_reason (0 open, 1 observed, 2 manual action,
    3 automatic reschedule detected by the client, 4 Instant R-floor escape, 5 card left the enrolled scope,
    6 the user left the study: a randomized due date stays, a randomized target is reset),
    status (0 active, 1 retracted; the client's 2 unconfirmed never reaches the sidecar: see below), updated_ms,
    payload, base_target (the target the scheduler resolved for the chosen grade: E2T, both arms),
    cancel_ms / cancel_reason (the user cancelled the active assignment at cancel_ms: 1 the card was returned to its
    usual schedule or target, 2 it had changed since and was left as it was; the arm, draw and p_select are kept and
    the next review is still the outcome: intention-to-treat keeps these, per-protocol analyses treat them as
    noncompliance, and cancellation may be informative, so it is reported by arm and modelled, never dropped),
    arm -1: excluded opportunity (eligible by card state, grade and base interval; matched the exclusions before any
    draw, identically for both arms; u_select -1, p_select 0; payload {"excluded": "tag"|"search"|"invalid"}),
    assigned_target (E2T treated: the randomized target), saved_target (the target the core saved with the answer),
    obs_target / obs_flags (E2T: the card's target when the observation was answered, and client flags, above),
    derived by the converter: confirm (1 confirmed by the client, 2 joined here), assign_th, observe_th (0 if not observed yet), elapsed_days (study days between the
    two answers), elapsed_secs, last_ivl_at_obs, override (assigned interval != lastIvl at the observation),
    manual_between, u_check (1 if u_select recomputed from the exported salt matches, 0 mismatch, -1 no salt),
    join (1 rid joined to a kept row of the same card, 0 no rid, -1 rid not in rows, -2 card mismatch),
    horizon_days (follow-up window fixed at assignment and identical for both arms: ceil(a_eff * base_ivl) plus a
    grace of max(7, 25%); a_eff recomputed from the policy for controls), follow_up (1 observed within the horizon,
    2 observed after it, 0 missing: horizon ended before the user's last data without an observation, -1 horizon
    not reached by the end of the data: administratively censored; NaN if the horizon cannot be computed).
    Outcome analyses should condition on follow_up (or model it), never on observe_th > 0 alone.

Package tables read from each donated collection, or from the package member rr01-research.sqlite that the client
adds to a campaign package (all optional; scoped to the exported cards):
    rr01_meta(key TEXT PRIMARY KEY, value TEXT)           schema_version (2), consent_text, client, salt
    rr01_devices(device TEXT PRIMARY KEY, windows TEXT[, salt TEXT][, log INTEGER])   JSON list of {"from_ms",
                                                          "to_ms"|null,"policy","version","params"} enrollment windows
                                                          of the device; its salt (else rr01_meta's); log 0: listed
                                                          from the collection's synced registry without a log (another
                                                          device, or the log withheld), so its windows have no
                                                          coverage and their rows stay unknown
    rr01_coverage(device TEXT, day_ms INTEGER, PRIMARY KEY(device, day_ms))
    rr01_assignments(device TEXT, seq INTEGER, <columns listed in ASSIGN_COLS>, PRIMARY KEY(device, seq))
Unconfirmed records (client status 2: written before the answer was saved, never confirmed, e.g. a crash) are joined
here: the card's next answered row after prev_rid, answered within CONFIRM_WINDOW_MS of opp_ms, whose interval is the
one the arm gives (mech 2: assigned_ivl for treated, base_ivl for controls; mech 3: base_ivl). A match is kept with
confirm = 2; otherwise the record is dropped and a row it may describe becomes unknown (rr_status 0).
A device writes only its own rows (single writer). The natural key (device, mech, card, prev_rid) makes a redisplay
after undo reuse the same record. Records are merged across a donor's files by (device, seq), highest updated_ms
wins (a later retraction or closure wins over a stale snapshot).

Confirmed not randomized (rr_status 1) for a row answered at time T requires research metadata, every device whose
enrollment window contains T reporting coverage of T's study day, and no retracted assignment pointing at the row.
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

try:  # the policy's hash, to verify logged draws
    import rr01_policy as policy
except ImportError:  # pragma: no cover
    policy = None

SCHEMA_VERSION = 2
ASSIGN_COLS = ["device", "seq", "mech", "policy", "version", "arm", "cid", "prev_rid", "opp_ms", "u_select", "u_m",
               "u_round", "p_select", "a_eff", "m", "base_ivl", "assigned_ivl", "counterfactual_ivl", "max_ivl",
               "grade", "scheduler", "hold_until_ms", "pool_size", "rid", "outcome", "end_reason", "observed_rid",
               "status", "updated_ms", "payload", "base_target", "assigned_target", "saved_target", "obs_target",
               "obs_flags", "cancel_ms", "cancel_reason"]
OUTCOME_APPLIED = 1
STATUS_RETRACTED, STATUS_UNCONFIRMED = 1, 2
MECH_E1, MECH_INTERVAL, MECH_THRESHOLD = 1, 2, 3
ARM_EXCLUDED = -1
CLASS_UNKNOWN, CLASS_ORDINARY, CLASS_COMPARISON, CLASS_RANDOMIZED, CLASS_INTERRUPTED, CLASS_EXCLUDED = range(6)
CLASS_NOT_APPLIED = 6
SCHED_INSTANT = 3
# Unified assignments (mirrors rr01_policy.UNIFIED_POLICIES)
UNIFIED = {("E2", 3), ("E2S", 2), ("E2L", 2), ("E2R", 2)}
CONFIRM_WINDOW_MS = 120_000
DAY_MS = 86_400_000
# client obs_flags (closure): the target in force was owned by a provider rule; the deck's scheduler changed;
# closed from the synced revlog (observed on another device or a client without research support)
OBS_PROVIDER_TARGET, OBS_SCHEDULER_CHANGED, OBS_RECONCILED = 1, 2, 4
# the assignment was applied by transforming the target RWKV-Instant resolved (a provider rule owned it): obs_target
# is the transformed target last used on the device, and may differ from assigned_target when the rule changed
OBS_FILTER = 8
# which scheduler presented the observing answer (unified assignments): RWKV-Instant (target), or an interval
# scheduler (FSRS, RWKV-Curve: the stored due date); neither when not known
OBS_NEXT_INSTANT, OBS_NEXT_INTERVAL = 16, 32
HORIZON_GRACE_MIN_DAYS, HORIZON_GRACE_FRACTION = 7, 0.25


def _table_exists(cur, name):
    return cur.execute("select 1 from sqlite_master where type='table' and name=?", (name,)).fetchone() is not None


def extract_research(path):
    """Research tables and manual (ease 0) rows of one collection file. Empty structures when absent."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    cur = con.cursor()
    out = {"meta": {}, "devices": {}, "salts": {}, "coverage": [], "assignments": [],
           "manual": np.zeros((0, 2), np.int64)}
    if _table_exists(cur, "rr01_meta"):
        out["meta"] = {k: v for k, v in cur.execute("select key, value from rr01_meta")}
    if _table_exists(cur, "rr01_devices"):
        for dev, windows in cur.execute("select device, windows from rr01_devices"):
            out["devices"][dev] = parse_windows(windows)
    if _table_exists(cur, "rr01_devices") and "salt" in {r[1] for r in cur.execute("pragma table_info(rr01_devices)")}:
        out["salts"] = {dev: s for dev, s in cur.execute("select device, salt from rr01_devices") if s}
    if _table_exists(cur, "rr01_coverage"):
        out["coverage"] = [(d, int(ms)) for d, ms in cur.execute("select device, day_ms from rr01_coverage")]
    if _table_exists(cur, "rr01_assignments"):
        have = {r[1] for r in cur.execute("pragma table_info(rr01_assignments)")}
        cols = [c for c in ASSIGN_COLS if c in have]
        for r in cur.execute(f"select {', '.join(cols)} from rr01_assignments"):
            rec = dict.fromkeys(ASSIGN_COLS)
            rec.update(zip(cols, r))
            out["assignments"].append(rec)
    man = cur.execute("select id, cid from revlog where ease = 0").fetchall() if _table_exists(cur, "revlog") else []
    if man:
        out["manual"] = np.array(man, dtype=np.int64)
    con.close()
    return out


def merge_research(parts):
    """Union of one donor's files: assignments by (device, seq) with the highest updated_ms; windows, coverage and
    manual rows unioned; meta from the first file that has each key."""
    rec, devices, coverage, meta, manual, salts = {}, {}, set(), {}, [], {}
    for p in parts:
        for dev, s in p.get("salts", {}).items():
            salts.setdefault(dev, s)
        for k, v in p["meta"].items():
            meta.setdefault(k, v)
        for dev, wins in p["devices"].items():
            known = devices.setdefault(dev, [])
            for w in wins:
                same = [k for k in known if _window_key(k) == _window_key(w)]
                if not same:
                    known.append(dict(w))
                elif w.get("to_ms") is not None and same[0].get("to_ms") is None:
                    same[0]["to_ms"] = w["to_ms"]  # a window closes once: a closed copy is the later state
        coverage.update(p["coverage"])
        for s in p["assignments"]:
            key = (s["device"], int(s["seq"]))
            if key not in rec or int(s["updated_ms"] or 0) > int(rec[key]["updated_ms"] or 0):
                rec[key] = s
        if len(p["manual"]):
            manual.append(np.asarray(p["manual"]).reshape(-1, 2))
    man = np.unique(np.concatenate(manual), axis=0) if manual else np.zeros((0, 2), np.int64)
    return {"meta": meta, "devices": devices, "salts": salts, "coverage": coverage,
            "assignments": sorted(rec.values(), key=lambda s: (str(s["device"]), int(s["seq"]))), "manual": man}


ALWAYS = {"from_ms": 0, "to_ms": None, "policy": None, "version": None, "unknown": True}


def parse_windows(text):
    """Enrollment windows of one device. Anything unreadable fails safe: the device counts as enrolled at all
    times (ALWAYS), so its rows can never be confirmed ordinary."""
    try:
        wins = json.loads(text or "[]")
    except (TypeError, ValueError):
        return [dict(ALWAYS)]
    if not isinstance(wins, list) or not wins:
        return [dict(ALWAYS)]
    out = []
    for w in wins:
        if not isinstance(w, dict):
            return [dict(ALWAYS)]
        lo, hi = w.get("from_ms"), w.get("to_ms")
        w = dict(w)
        w["from_ms"] = int(lo) if isinstance(lo, (int, float)) and not isinstance(lo, bool) else 0
        w["to_ms"] = int(hi) if isinstance(hi, (int, float)) and not isinstance(hi, bool) else None
        out.append(w)
    return out


def _enrollment(research):
    """Windows per device, plus fail-safe windows for devices known only from their records or coverage: a
    device with a log was enrolled, so missing windows mean unknown, never ordinary."""
    devices = {dev: (wins or [dict(ALWAYS)]) for dev, wins in research["devices"].items()}
    seen = {s["device"] for s in research["assignments"]} | {d for d, _ in research["coverage"]}
    for dev in seen:
        devices.setdefault(dev, [dict(ALWAYS)])
    return devices


def _window_key(w):
    return (w.get("from_ms"), w.get("policy"), w.get("version"))


def has_research(r):
    return bool(r["devices"]) or bool(r["assignments"])


def _day_start_ms(t_ms, nda_s):
    """Start (ms) of the study day containing t_ms, for a day boundary with next_day_at nda_s (any day)."""
    phase = (nda_s % 86400) * 1000
    return t_ms - ((t_ms - phase) % DAY_MS)


def _empty_assignments():
    cols = ASSIGN_COLS[:6] + ["card_id"] + ASSIGN_COLS[7:] + ["confirm", "assign_th", "observe_th", "elapsed_days",
                                                              "elapsed_secs", "last_ivl_at_obs", "override",
                                                              "manual_between", "u_check", "join", "horizon_days",
                                                              "follow_up"]
    return pd.DataFrame({c: pd.Series(dtype="object" if c in ("device", "policy", "payload") else "float64")
                         for c in cols})


def build_sidecars(rid, cid, ivl, last_ivl, rtype, review_time, research, nda_s):
    """Sidecar frames for one user, rows aligned with the written revlogs frame (same order).
    rid/cid/...: arrays aligned with the frame rows; review_time: answer time (ms) used for day bounds.
    Returns (schedule_df, research_df, assignments_df, stats)."""
    n = len(rid)
    th = np.arange(1, n + 1, dtype=np.int64)
    schedule = pd.DataFrame({"review_th": th, "ivl": ivl.astype(np.int64), "last_ivl": last_ivl.astype(np.int64),
                             "rtype": rtype.astype(np.int64)})
    status = np.zeros(n, np.int64)
    role = np.zeros(n, np.int64)
    assign = np.full(n, -1, np.int64)
    flags = np.zeros(n, np.int64)
    klass = np.zeros(n, np.int64)
    randomized_timing = np.zeros(n, bool)
    not_applied = np.zeros(n, bool)
    stats = {k: 0 for k in ("assignments", "treated", "controls", "excluded", "cancelled", "retracted", "no_rid",
                            "not_in_rows",
                            "cid_mismatch", "applied", "observed", "pending", "overrides", "manual_between",
                            "u_mismatch", "arm_mismatch", "e1", "threshold", "unconfirmed_joined",
                            "unconfirmed_dropped", "target_overrides", "target_unknown", "missing_outcomes",
                            "censored", "unified", "next_instant", "not_applied", "interval_changed",
                            "scheduler_inferred")}

    def research_frame():
        return pd.DataFrame({"review_th": th, "rr_status": status, "rr_role": role, "rr_assign": assign,
                             "rr_flags": flags, "rr_class": klass})

    if research is None or not has_research(research):
        stats["status_counts"] = {"0": int(n)}
        return schedule, research_frame(), _empty_assignments(), stats
    pos = {int(r): i for i, r in enumerate(rid)}
    nxt = pd.Series(np.arange(n)).groupby(cid).shift(-1).fillna(-1).to_numpy().astype(np.int64)
    first = {}
    for i in range(n):
        first.setdefault(int(cid[i]), i)
    man_by_card = {}
    for mid, mcid in research["manual"]:
        man_by_card.setdefault(int(mcid), []).append(int(mid))
    salt = research["meta"].get("salt")
    day = _day_start_ms(review_time.astype(np.int64), nda_s) // DAY_MS
    data_end_day = int(day.max()) if n else 0
    rows, retracted_rows = [], []
    for s in research["assignments"]:
        stats["assignments"] += 1
        a = dict(s)
        a["card_id"] = a.pop("cid")
        a.update(confirm=1, assign_th=0, observe_th=0, elapsed_days=np.nan, elapsed_secs=np.nan,
                 last_ivl_at_obs=np.nan, override=0, manual_between=0, u_check=-1, join=0, horizon_days=np.nan,
                 follow_up=np.nan)
        arm, mech = int(a["arm"] or 0), int(a["mech"] or 0)
        stats["treated" if arm == 1 else "excluded" if arm == ARM_EXCLUDED else "controls"] += 1
        stats["cancelled"] += a.get("cancel_ms") is not None
        stats["e1"] += mech == MECH_E1
        stats["threshold"] += mech == MECH_THRESHOLD
        unified = mech == MECH_INTERVAL and (a.get("policy"), int(a.get("version") or 0)) in UNIFIED
        stats["unified"] += unified
        # an interval assignment recorded under RWKV-Instant before unified assignments: did not reach the timing
        interval_under_instant = (mech == MECH_INTERVAL and not unified and arm != ARM_EXCLUDED
                                  and int(a.get("scheduler") or 0) == SCHED_INSTANT)
        try:
            scheduler_inferred = "recorded_scheduler" in json.loads(a.get("payload") or "{}")
        except (TypeError, ValueError):
            scheduler_inferred = False
        if int(a["status"] or 0) == STATUS_UNCONFIRMED:
            j = _answer_after(a, pos, nxt, first, cid)
            want = (int(a["assigned_ivl"] or 0) if arm == 1 and mech == MECH_INTERVAL else int(a["base_ivl"] or 0))
            near = j is not None and abs(int(rid[j]) - int(a["opp_ms"] or 0)) <= CONFIRM_WINDOW_MS
            if near and int(ivl[j]) == want:
                a.update(rid=int(rid[j]), status=0, confirm=2)
                stats["unconfirmed_joined"] += 1
            else:
                if near:
                    retracted_rows.append(j)  # an answer from that state whose arm cannot be told: unknown
                stats["unconfirmed_dropped"] += 1
                continue
        dev_salt = research.get("salts", {}).get(a["device"], salt)  # per-device salt (client store), else meta
        if (dev_salt and policy is not None and a["prev_rid"] is not None and a["u_select"] is not None
                and arm != ARM_EXCLUDED):
            u = policy.draw(dev_salt, a["card_id"], a["prev_rid"], "select")
            a["u_check"] = int(abs(u - float(a["u_select"])) < 1e-12)
            stats["u_mismatch"] += a["u_check"] == 0
        if (a["u_select"] is not None and a["p_select"] is not None and mech in (MECH_INTERVAL, MECH_THRESHOLD)
                and arm != ARM_EXCLUDED):
            stats["arm_mismatch"] += int(arm != int(float(a["u_select"]) < float(a["p_select"])))
        r = int(a["rid"] or 0)
        i = pos.get(r) if r else None
        if int(a["status"] or 0) == STATUS_RETRACTED:
            stats["retracted"] += 1
            if i is not None and int(cid[i]) == int(a["card_id"]):
                retracted_rows.append(i)  # the review happened but its label was withdrawn: unknown, never 1
            continue  # retracted assignments are not exported to the sidecar
        if not r:
            stats["no_rid"] += 1
        elif i is None:
            stats["not_in_rows"] += 1
            a["join"] = -1
        elif int(cid[i]) != int(a["card_id"]):
            stats["cid_mismatch"] += 1
            a["join"] = -2
        else:
            a["join"] = 1
        k = len(rows)
        if a["join"] == 1:
            a["assign_th"] = int(th[i])
            if mech == 1:
                role[i], assign[i] = (1, k) if arm == 1 else (role[i], assign[i])
            elif arm == ARM_EXCLUDED:
                role[i], assign[i] = 6, k
                if nxt[i] >= 0:
                    klass[nxt[i]] = CLASS_EXCLUDED
            else:
                role[i], assign[i] = (2 if arm == 1 else 4), k
                applied = int(a["outcome"] or 0) == OUTCOME_APPLIED
                stats["applied"] += applied and arm == 1
                j = nxt[i]
                if j < 0:
                    stats["pending"] += 1
                elif applied or arm == 0:
                    stats["observed"] += 1
                    a["observe_th"] = int(th[j])
                    a["elapsed_days"] = int(day[j] - day[i])
                    a["elapsed_secs"] = int((review_time[j] - review_time[i]) // 1000)
                    a["last_ivl_at_obs"] = int(last_ivl[j])
                    role[j], assign[j] = (3 if arm == 1 else 5), k
                    f = 0
                    if any(rid[i] < m_ < rid[j] for m_ in man_by_card.get(int(cid[i]), [])):
                        f |= 1
                        a["manual_between"] = 1
                        stats["manual_between"] += 1
                    obs = int(a.get("obs_flags") or 0)
                    closure = a.get("obs_flags") is not None  # absent: no observation data recorded
                    by_target = unified and bool(obs & OBS_NEXT_INSTANT)
                    if by_target:
                        f |= 256
                        stats["next_instant"] += 1
                    target = int(a["assigned_ivl"] or 0)
                    if target > 0:
                        if not by_target:  # under Instant the timing comes from the target
                            if a["elapsed_days"] < target:
                                f |= 2
                            elif a["elapsed_days"] > target:
                                f |= 4
                        if int(last_ivl[j]) != target:
                            f |= 8
                            a["override"] = 1
                            stats["overrides"] += 1
                    if unified and arm == 1 and closure and int(a["end_reason"] or 0) == 1:
                        if not obs & (OBS_NEXT_INSTANT | OBS_NEXT_INTERVAL):
                            f |= 64  # presenting scheduler (and target in force) unknown
                            stats["target_unknown"] += 1
                        elif by_target and a.get("obs_target") is None:  # never scored with the change
                            f |= 8
                            a["override"] = 1
                            stats["target_overrides"] += 1
                    if interval_under_instant:
                        f |= 512
                        if (arm == 1 and not f & 8 and a.get("assigned_ivl") is not None
                                and int(a["assigned_ivl"]) != int(a["base_ivl"] or 0)):
                            f |= 1024  # the stored interval was changed, and held
                            stats["interval_changed"] += 1
                    if scheduler_inferred:
                        f |= 2048
                        stats["scheduler_inferred"] += 1
                    if mech == MECH_THRESHOLD and arm == 1 and closure and int(a["end_reason"] or 0) == 1:
                        if obs & OBS_RECONCILED:
                            f |= 64
                            stats["target_unknown"] += 1
                        elif obs & OBS_FILTER:
                            if a.get("obs_target") is None:  # never scored with the transformation
                                f |= 8
                                a["override"] = 1
                                stats["target_overrides"] += 1
                        elif (obs & OBS_PROVIDER_TARGET or a.get("obs_target") is None
                              or a.get("assigned_target") is None
                              or abs(float(a["obs_target"]) - float(a["assigned_target"])) > 5e-4):
                            f |= 8
                            a["override"] = 1
                            stats["target_overrides"] += 1
                    if obs & OBS_SCHEDULER_CHANGED:
                        f |= 128
                    end = int(a["end_reason"] or 0)
                    if (end in (2, 3, 4, 5) or (end == 6 and mech == MECH_THRESHOLD)
                            or a.get("cancel_ms") is not None):
                        f |= 16  # leaving keeps a randomized due date (6 is no interruption for mech 2)
                    if int(rtype[j]) == 3:
                        f |= 32  # observation answered in a filtered deck (review ahead / custom study)
                    flags[j] = f
                    if arm == 1 and interval_under_instant:
                        not_applied[j] = True
                        stats["not_applied"] += 1
                        klass[j] = CLASS_NOT_APPLIED
                    elif arm == 1:
                        randomized_timing[j] = True
                        klass[j] = CLASS_INTERRUPTED if f & 16 else CLASS_RANDOMIZED
                    else:
                        klass[j] = CLASS_COMPARISON
        if mech in (MECH_INTERVAL, MECH_THRESHOLD) and a["join"] == 1 and arm != ARM_EXCLUDED:
            _follow_up(a, i, day, data_end_day, stats)
        rows.append(a)
    # timing randomized: E1 answers and observations of treated assignments, also when the observation row is
    # itself the next opportunity (its rr_role is then the opportunity's)
    status[(role == 1) | (role == 3) | randomized_timing] = 2
    status[not_applied & ~randomized_timing] = 0  # the stored interval moved; what Instant did is unknown
    rest = status == 0
    rest[not_applied] = False
    rest[retracted_rows] = False
    enrollment = _enrollment(research)
    if enrollment:
        cov = research["coverage"]

        def accounted(times):
            """Answers at these times that no enrolled device could have randomized without a record: outside
            every window, or on a day each enrolled device covered."""
            days_ms = _day_start_ms(times, nda_s)
            ok = np.ones(len(times), bool)
            for dev, wins in enrollment.items():
                enrolled = np.zeros(len(times), bool)
                for w in wins:
                    lo = int(w.get("from_ms", 0) or 0)
                    hi = w.get("to_ms")
                    hi = int(hi) if hi is not None else np.iinfo(np.int64).max
                    enrolled |= (times >= lo) & (times < hi)
                if enrolled.any():
                    dev_days = np.array(sorted(d for v, d in cov if v == dev), dtype=np.int64)
                    ok[np.flatnonzero(enrolled)[~np.isin(days_ms[enrolled], dev_days)]] = False
            return ok

        # A row's timing comes from the card's previous answer: it is confirmed ordinary only if that answer is
        # accounted for too (it may lie in a window on an uncovered day while this row is outside every window:
        # a record deleted or lost, a window closed by leaving or by a device timing out).
        times = review_time.astype(np.int64)
        prv = pd.Series(np.arange(n)).groupby(cid).shift(1).fillna(-1).to_numpy().astype(np.int64)
        ok = accounted(times)
        has_prev = prv >= 0
        ok[has_prev] &= accounted(times[prv[has_prev]])
        status[rest & ok] = 1
    klass[(status == 2) & (klass == CLASS_UNKNOWN)] = CLASS_RANDOMIZED  # E1 answers
    klass[(status == 1) & (klass == CLASS_UNKNOWN)] = CLASS_ORDINARY
    klass[(status == 0) & ~not_applied] = CLASS_UNKNOWN
    assignments = pd.DataFrame(rows) if rows else _empty_assignments()
    if rows:
        assignments = assignments[_empty_assignments().columns]
    stats["status_counts"] = {str(k): int(v) for k, v in zip(*np.unique(status, return_counts=True))}
    stats["class_counts"] = {str(k): int(v) for k, v in zip(*np.unique(klass, return_counts=True))}
    return schedule, research_frame(), assignments, stats


def _follow_up(a, i, day, data_end_day, stats):
    """Assignment-time follow-up horizon (same for both arms) and the follow-up status against the user's data."""
    a_eff = a.get("a_eff")
    if a_eff is None or (isinstance(a_eff, float) and np.isnan(a_eff)):
        a_eff = policy.logged_a_eff(a) if policy is not None else None
    base = int(a.get("base_ivl") or 0)
    if a_eff is None or base <= 0:
        return
    reach = int(np.ceil(float(a_eff) * base))
    horizon = reach + max(HORIZON_GRACE_MIN_DAYS, int(np.ceil(HORIZON_GRACE_FRACTION * reach)))
    a["horizon_days"] = horizon
    if a["observe_th"]:
        a["follow_up"] = 1 if a["elapsed_days"] <= horizon else 2
    elif int(day[i]) + horizon <= data_end_day:
        a["follow_up"] = 0
        stats["missing_outcomes"] += 1
    else:
        a["follow_up"] = -1
        stats["censored"] += 1


def _answer_after(a, pos, nxt, first, cid):
    """Row of the card's next answer after prev_rid (its first kept row when prev_rid is 0), or None."""
    card, prev = int(a["cid"] if "cid" in a else a["card_id"]), int(a["prev_rid"] or 0)
    if prev == 0:
        return first.get(card)
    i = pos.get(prev)
    if i is None or int(cid[i]) != card or nxt[i] < 0:
        return None
    return int(nxt[i])


def write_sidecars(root, user, schedule, research_df, assignments):
    for table, frame in (("schedule", schedule), ("research", research_df), ("research_assignments", assignments)):
        folder = Path(root) / table / f"user_id={user}"
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(folder / "data.parquet", index=False)


def read_sidecar(root, user, table):
    """Sidecar of one user; row-aligned tables are checked against the revlogs row count (join on review_th)."""
    side = pd.read_parquet(Path(root) / table / f"user_id={user}" / "data.parquet")
    if table == "research_assignments":
        return side
    n = len(pd.read_parquet(Path(root) / "revlogs" / f"user_id={user}", columns=["card_id"]))
    if len(side) != n or not np.array_equal(side["review_th"].to_numpy(), np.arange(1, n + 1)):
        raise ValueError(f"user {user}: {table} sidecar does not align with revlogs ({len(side)} vs {n} rows)")
    return side


# ---------------------------------------------------------------------------------------------------------------
# converter hooks (scripts/donations_to_dataset.py --sidecars)
SCHED_DT = np.dtype([("id", np.int64), ("ivl", np.int64), ("last_ivl", np.int64), ("type", np.int8)])


def extract_schedule(path):
    """ivl, lastIvl and type of the answered rows (ease 1..4, the converter's rows) of one collection file."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    rows = con.execute(
        "select id, cast(coalesce(ivl, 0) as integer), cast(coalesce(lastIvl, 0) as integer), "
        "case when typeof(type) = 'integer' and type between 0 and 5 then type else 0 end "
        "from revlog where ease between 1 and 4")
    out = np.fromiter(rows, dtype=SCHED_DT)
    con.close()
    return out


def save_source(arrays_dir, i, path):
    """Pass 1: schedule columns and research tables of source file i (empty for an unreadable file)."""
    if path is None:
        sched, research = np.zeros(0, SCHED_DT), None
    else:
        member = Path(path).with_name(Path(path).stem + ".rr01.sqlite")
        try:
            sched, research = extract_schedule(path), extract_research(path)
            if member.exists():
                research = merge_research([research, extract_research(member)])
        except sqlite3.Error:
            sched, research = np.zeros(0, SCHED_DT), None
        finally:
            member.unlink(missing_ok=True)
    np.save(Path(arrays_dir) / f"{i}-sched.npy", sched)
    if research is not None:
        research = dict(research, coverage=sorted(research["coverage"]), manual=research["manual"].tolist())
    (Path(arrays_dir) / f"{i}-rr.json").write_text(json.dumps(research), encoding="utf-8")


def load_donor(arrays_dir, prio):
    """Union of a donor's schedule rows (first file in priority order wins, as merge_donor) and research tables."""
    scheds = [np.load(Path(arrays_dir) / f"{i}-sched.npy") for i in prio]
    allrows = np.concatenate(scheds) if scheds else np.zeros(0, SCHED_DT)
    rank = np.concatenate([np.full(a.size, r, np.int32) for r, a in enumerate(scheds)]) if scheds else np.zeros(0)
    order = np.lexsort((rank, allrows["id"]))
    sid = allrows["id"][order]
    first = np.r_[True, sid[1:] != sid[:-1]] if sid.size else np.zeros(0, bool)
    sched = allrows[order[first]]
    parts = []
    for i in prio:
        r = json.loads((Path(arrays_dir) / f"{i}-rr.json").read_text(encoding="utf-8"))
        if r is not None:
            r["coverage"] = [tuple(c) for c in r["coverage"]]
            r["manual"] = np.array(r["manual"], dtype=np.int64).reshape(-1, 2)
            parts.append(r)
    return sched, (merge_research(parts) if parts else None)


def write_user_sidecars(root, user, cid, ids, sched, research, nda_s):
    """Sidecars of one user and layout. ids: revlog ids of the written frame rows, in frame order."""
    k = np.searchsorted(sched["id"], ids)
    k = np.minimum(k, max(sched.size - 1, 0))
    if not sched.size or not np.array_equal(sched["id"][k], ids):
        raise ValueError(f"user {user}: schedule rows missing for some kept reviews")
    row = sched[k]
    schedule, research_df, assignments, stats = build_sidecars(ids, cid, row["ivl"], row["last_ivl"], row["type"],
                                                               ids, research, nda_s)
    write_sidecars(root, user, schedule, research_df, assignments)
    return stats


STAT_KEYS = ("assignments", "treated", "controls", "excluded", "cancelled", "retracted", "no_rid", "not_in_rows", "cid_mismatch", "applied",
             "observed", "pending", "overrides", "manual_between", "u_mismatch", "arm_mismatch", "e1", "threshold",
             "unconfirmed_joined", "unconfirmed_dropped", "target_overrides", "target_unknown", "missing_outcomes",
             "censored", "unified", "next_instant", "not_applied", "interval_changed",
                            "scheduler_inferred")


def meta_columns(stats):
    """Per-user sources.parquet columns (only with --sidecars): research record accounting."""
    stats = stats or {}
    cols = {f"rr_{k}": int(stats.get(k, 0)) for k in STAT_KEYS}
    sc = stats.get("status_counts", {})
    cols.update({f"rr_status_{s}": int(sc.get(str(s), 0)) for s in (0, 1, 2)})
    cc = stats.get("class_counts", {})
    cols.update({f"rr_class_{c}": int(cc.get(str(c), 0)) for c in range(6)})
    return cols
