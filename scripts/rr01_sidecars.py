"""RR01 additive dataset sidecars for scripts/donations_to_dataset.py (opt-in: --sidecars).

Two sidecar tables per user, next to revlogs/cards/decks, joined on `review_th` (1-based row position in the
user's revlogs parquet, exactly as rwkv/data_processing.get_rwkv_data numbers rows). They are never read by the
training loader, so the existing dataset and every consumer stay unchanged.

schedule/user_id=N/data.parquet   (every revlog row)
    review_th  int64   row position
    ivl        int64   revlog.ivl of the row: the interval the scheduler assigned after this answer
                       (days if > 0, -seconds for learning steps), as recorded by the client
    last_ivl   int64   revlog.lastIvl: the interval the card had before this answer (its scheduled interval)
    rtype      int64   revlog.type as stored (0..5), before the dataset builder's state mapping

research/user_id=N/data.parquet   (every revlog row)
    review_th      int64
    rr_status      int64  0 unknown, 1 confirmed not randomized, 2 randomized observation
                          (role 1 or 3; see below). Missing metadata is never read as 1.
    rr_role        int64  0 none, 1 E1 inserted answer (observation at a randomized time),
                          2 E2 assignment answer (an ordinary answer whose NEXT interval was randomized),
                          3 E2 observation (the card's next answer after a role-2 row)
    rr_policy      int64  policy code (docs/RESEARCH_POLICIES.md), 0 when none
    rr_version     int64  policy version, 0 when none
    rr_p_select    float64 design probability of the selection (E1: P(insert at the opportunity) / pool size;
                          E2: P(randomize this answer)); NaN when none
    rr_flags       int64  bit 0 interrupted (manual reschedule/forget between assignment and observation),
                          bit 1 observation earlier than assigned, bit 2 later than assigned by >= 1 day
    rr_payload     string raw selection record (JSON) for role 1/2 rows, '' otherwise: preserved verbatim
                          so future analyses need no re-collection

Package format read from each donated collection (research schema v1; all tables optional; written by a
research-capable client's campaign export, scoped to the exported cards):
    rr01_meta(key TEXT PRIMARY KEY, value TEXT)            schema_version, consent_text, client
    rr01_devices(device TEXT PRIMARY KEY, windows TEXT)    enrollment windows per device, JSON list of
                                                           {"from_ms","to_ms"|null,"policy","version","params"}
    rr01_coverage(device TEXT, day_ms INTEGER, PRIMARY KEY(device, day_ms))
                                                           study days (start of day, ms) whose events this
                                                           device's store holds completely
    rr01_selections(device TEXT, sel_id INTEGER, cid INTEGER, mech INTEGER, policy INTEGER, version INTEGER,
                    p_select REAL, presented_ms INTEGER, rid INTEGER, status INTEGER, updated_ms INTEGER,
                    payload TEXT, PRIMARY KEY(device, sel_id))
        mech 1 = E1 insertion (rid = the inserted answer), 2 = E2 assignment (rid = the answer whose next interval
        was randomized). status 0 active, 1 retracted (tombstone). rid 0 = selected but never answered.
Records are merged across a donor's files by (device, sel_id), keeping the highest updated_ms (a retraction
written later wins). A selection is attached only when its rid is a kept row of the same card.

Confirmed not randomized (rr_status 1) for a row answered at time T (ms) requires: the donor has research
metadata (rr01_devices present), every device whose enrollment window contains T reported coverage of the day
containing T, and no retracted selection points at the row. Otherwise 0 (unknown). Rows outside every enrollment
window are 1 when rr01_devices exists. Coverage is reported only by a client whose store is complete for that day
(it wrote the day's events itself and has merged every other device's records it knows of).
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA_VERSION = 1
SEL_COLS = ["device", "sel_id", "cid", "mech", "policy", "version", "p_select", "presented_ms", "rid", "status",
            "updated_ms", "payload"]


def _table_exists(cur, name):
    return cur.execute("select 1 from sqlite_master where type='table' and name=?", (name,)).fetchone() is not None


def extract_research(path):
    """Research tables and manual (ease 0) rows of one collection file. Empty structures when absent."""
    con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro&immutable=1", uri=True)
    cur = con.cursor()
    out = {"meta": {}, "devices": {}, "coverage": [], "selections": [], "manual": np.zeros((0, 2), np.int64)}
    if _table_exists(cur, "rr01_meta"):
        out["meta"] = {k: v for k, v in cur.execute("select key, value from rr01_meta")}
    if _table_exists(cur, "rr01_devices"):
        for dev, windows in cur.execute("select device, windows from rr01_devices"):
            try:
                out["devices"][dev] = json.loads(windows or "[]")
            except ValueError:
                out["devices"][dev] = []
    if _table_exists(cur, "rr01_coverage"):
        out["coverage"] = [(d, int(ms)) for d, ms in cur.execute("select device, day_ms from rr01_coverage")]
    if _table_exists(cur, "rr01_selections"):
        out["selections"] = [dict(zip(SEL_COLS, r)) for r in
                             cur.execute(f"select {', '.join(SEL_COLS)} from rr01_selections")]
    man = cur.execute("select id, cid from revlog where ease = 0").fetchall()
    if man:
        out["manual"] = np.array(man, dtype=np.int64)
    con.close()
    return out


def merge_research(parts):
    """Union of one donor's files: selections by (device, sel_id) with the highest updated_ms; device windows and
    coverage unioned; manual rows unioned by id."""
    sel, devices, coverage, meta, manual = {}, {}, set(), {}, []
    for p in parts:
        meta.update({k: v for k, v in p["meta"].items() if k not in meta})
        for dev, wins in p["devices"].items():
            known = devices.setdefault(dev, [])
            for w in wins:
                if w not in known:
                    known.append(w)
        coverage.update(p["coverage"])
        for s in p["selections"]:
            key = (s["device"], int(s["sel_id"]))
            if key not in sel or int(s["updated_ms"] or 0) > int(sel[key]["updated_ms"] or 0):
                sel[key] = s
        if len(p["manual"]):
            manual.append(p["manual"])
    man = np.unique(np.concatenate(manual), axis=0) if manual else np.zeros((0, 2), np.int64)
    return {"meta": meta, "devices": devices, "coverage": coverage, "selections": list(sel.values()), "manual": man}


def has_research(r):
    return bool(r["devices"]) or bool(r["selections"])


def _day_start_ms(t_ms, nda_s):
    """Start (ms) of the study day containing t_ms, for a day boundary with next_day_at nda_s (any day)."""
    phase = (nda_s % 86400) * 1000
    return t_ms - ((t_ms - phase) % 86_400_000)


def build_sidecars(rid, cid, ivl, last_ivl, rtype, review_time, research, nda_s):
    """Sidecar frames for one user, rows aligned with the written revlogs frame (same order).
    rid/cid/...: arrays aligned with the frame rows; review_time: the frame's time column used for day bounds
    (answer time = rid works too). Returns (schedule_df, research_df, stats)."""
    n = len(rid)
    th = np.arange(1, n + 1, dtype=np.int64)
    schedule = pd.DataFrame({"review_th": th, "ivl": ivl.astype(np.int64), "last_ivl": last_ivl.astype(np.int64),
                             "rtype": rtype.astype(np.int64)})
    status = np.zeros(n, np.int64)
    role = np.zeros(n, np.int64)
    policy = np.zeros(n, np.int64)
    version = np.zeros(n, np.int64)
    p_sel = np.full(n, np.nan)
    flags = np.zeros(n, np.int64)
    payload = np.full(n, "", dtype=object)
    stats = {"selections": 0, "retracted": 0, "unanswered": 0, "attached": 0, "not_in_rows": 0, "cid_mismatch": 0,
             "e2_observed": 0, "e2_pending": 0, "e2_interrupted": 0}
    if research is None or not has_research(research):
        stats["status_counts"] = {"0": int(n)}
        return schedule, pd.DataFrame({"review_th": th, "rr_status": status, "rr_role": role, "rr_policy": policy,
                                       "rr_version": version, "rr_p_select": p_sel, "rr_flags": flags,
                                       "rr_payload": payload}), stats
    pos = {int(r): i for i, r in enumerate(rid)}
    # next row of the same card in frame order (frames are time-sorted)
    nxt = pd.Series(np.arange(n)).groupby(cid).shift(-1).fillna(-1).to_numpy().astype(np.int64)
    man = research["manual"]
    man_by_card = {}
    for mid, mcid in man:
        man_by_card.setdefault(int(mcid), []).append(int(mid))
    retracted_rows = []
    for s in research["selections"]:
        stats["selections"] += 1
        if int(s["status"] or 0) == 1:
            stats["retracted"] += 1
            i = pos.get(int(s["rid"] or 0))
            if i is not None and int(cid[i]) == int(s["cid"]):
                retracted_rows.append(i)  # the review happened but its label was withdrawn: unknown, never 1
            continue
        r = int(s["rid"] or 0)
        if r == 0:
            stats["unanswered"] += 1
            continue
        i = pos.get(r)
        if i is None:
            stats["not_in_rows"] += 1
            continue
        if int(cid[i]) != int(s["cid"]):
            stats["cid_mismatch"] += 1
            continue
        stats["attached"] += 1
        mech = int(s["mech"])
        policy[i], version[i] = int(s["policy"] or 0), int(s["version"] or 0)
        p_sel[i] = float(s["p_select"]) if s["p_select"] is not None else np.nan
        payload[i] = s["payload"] or ""
        if mech == 1:
            role[i] = 1
        elif mech == 2:
            role[i] = 2
            j = nxt[i]
            if j < 0:
                stats["e2_pending"] += 1
                continue
            role[j], policy[j], version[j], p_sel[j] = 3, policy[i], version[i], p_sel[i]
            stats["e2_observed"] += 1
            if any(rid[i] < m < rid[j] for m in man_by_card.get(int(cid[i]), [])):
                flags[j] |= 1
                stats["e2_interrupted"] += 1
            try:
                applied = int(json.loads(payload[i] or "{}").get("applied_ivl", 0))
            except ValueError:
                applied = 0
            if applied > 0:
                day = 86_400_000
                elapsed_days = (_day_start_ms(int(review_time[j]), nda_s) - _day_start_ms(int(review_time[i]), nda_s)) // day
                if elapsed_days < applied:
                    flags[j] |= 2
                elif elapsed_days > applied:
                    flags[j] |= 4
    status[(role == 1) | (role == 3)] = 2
    # confirmed not randomized: every device enrolled at T reported coverage of T's day
    rest = status == 0
    rest[retracted_rows] = False
    if research["devices"]:
        days = _day_start_ms(review_time.astype(np.int64), nda_s)
        cov = research["coverage"]
        ok = np.ones(n, bool)
        for dev, wins in research["devices"].items():
            enrolled = np.zeros(n, bool)
            for w in wins:
                lo = int(w.get("from_ms", 0) or 0)
                hi = w.get("to_ms")
                hi = int(hi) if hi is not None else np.iinfo(np.int64).max
                enrolled |= (review_time >= lo) & (review_time < hi)
            if enrolled.any():
                dev_days = np.array(sorted(d for v, d in cov if v == dev), dtype=np.int64)
                covered = np.isin(days[enrolled], dev_days)
                sub = np.flatnonzero(enrolled)
                ok[sub[~covered]] = False
        status[rest & ok] = 1
    research_df = pd.DataFrame({"review_th": th, "rr_status": status, "rr_role": role, "rr_policy": policy,
                                "rr_version": version, "rr_p_select": p_sel, "rr_flags": flags,
                                "rr_payload": payload})
    stats["status_counts"] = {str(k): int(v) for k, v in zip(*np.unique(status, return_counts=True))}
    return schedule, research_df, stats


def write_sidecars(root, user, schedule, research_df):
    for table, frame in (("schedule", schedule), ("research", research_df)):
        folder = Path(root) / table / f"user_id={user}"
        folder.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(folder / "data.parquet", index=False)


def read_sidecar(root, user, table):
    """Sidecar of one user, checked against the revlogs row count (join on review_th)."""
    side = pd.read_parquet(Path(root) / table / f"user_id={user}" / "data.parquet")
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
        try:
            sched, research = extract_schedule(path), extract_research(path)
        except sqlite3.Error:
            sched, research = np.zeros(0, SCHED_DT), None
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
    schedule, research_df, stats = build_sidecars(ids, cid, row["ivl"], row["last_ivl"], row["type"], ids, research,
                                                  nda_s)
    write_sidecars(root, user, schedule, research_df)
    return stats


def meta_columns(stats):
    """Per-user sources.parquet columns (only with --sidecars): counts of dropped / attached research records."""
    stats = stats or {}
    cols = {f"rr_{k}": int(stats.get(k, 0)) for k in ("selections", "retracted", "unanswered", "attached",
                                                       "not_in_rows", "cid_mismatch", "e2_observed", "e2_pending",
                                                       "e2_interrupted")}
    sc = stats.get("status_counts", {})
    cols.update({f"rr_status_{s}": int(sc.get(str(s), 0)) for s in (0, 1, 2)})
    return cols
