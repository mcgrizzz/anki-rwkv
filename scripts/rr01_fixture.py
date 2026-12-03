"""RR01 end-to-end fixture for the opt-in dataset sidecars (scripts/donations_to_dataset.py --sidecars), schema v2.

Builds synthetic donations (no real data) and checks:
  1. bit-identity: revlogs/cards/decks parquet, sources.parquet and summary.json (minus timing) of the converter at
     --base-rev (default HEAD) == this converter without --sidecars == with --sidecars (which only adds schedule/,
     research/, research_assignments/ and rr_* columns in sources.parquet);
  2. sidecar contents against expected values: per-row status/role/flags, per-assignment derived fields, record
     accounting, logged draws recomputed from the exported salt (rr01_policy.draw);
  3. training features: rwkv.data_processing.get_rwkv_data identical with and without --sidecars;
  4. policy test vectors (rr01_policy.assign) are stable.
Donor A: two overlapping snapshots, two research devices. Assignments: an E1 insertion; an E2 shortened assignment
observed late after a manual reschedule; an E2 lengthened assignment whose interval was overridden before the
observation (lastIvl differs) and observed early; an E2 Again answer (not applied); an applied control observed on
time; a displayed-not-answered assignment; an undone answer; a retraction that the stale snapshot still holds
active; a card mismatch; a control with a corrupted draw; an E2 assignment still pending on the second device; a
study day without coverage. Donor B: no research tables. Donor C: the client's package format (research log as the
package member rr01-research.sqlite, per-device salt): an E2T target-retention assignment (RWKV-Instant) observed;
an unconfirmed control the converter joins to its answer; an unconfirmed treated record whose answer has the
unrandomized interval (dropped, row unknown); an unconfirmed record with no answer (dropped).
usage: python scripts/rr01_fixture.py --work /tmp/rr01-fixture [--base-rev HEAD]
"""
import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import rr01_policy as pol  # noqa: E402

DAY = 86_400_000
BASE = 1_788_264_000_000  # 2026-09-01 12:00 UTC
ROLL_MS = 4 * 3_600_000    # rollover 4, UTC
UUID_A = "11111111-2222-4333-8444-555555555555"
UUID_B = "66666666-7777-4888-9999-aaaaaaaaaaaa"
UUID_C = "bbbbbbbb-cccc-4ddd-8eee-ffffffffffff"
UUID_D = "dddddddd-eeee-4fff-8000-111111111111"
Q_TEST = 0.5               # test policy: arms are matched to the scenario by searching the salt


def rid(day, cid):
    return BASE + day * DAY + (cid - 100) * 60_000


def day_ms(day):
    return BASE + day * DAY - ((BASE + day * DAY - ROLL_MS) % DAY)


# card -> [(day, ease, type, ivl, lastIvl)]; type 0 learn, 1 review, 2 relearn, 4 manual (ease 0)
CARDS_A = {
    101: [(0, 3, 0, 1, -600), (1, 3, 1, 3, 1), (4, 3, 1, 6, 3), (10, 3, 1, 10, 6), (20, 3, 1, 16, 10),
          (30, 3, 1, 15, 16), (45, 3, 1, 13, 15), (58, 1, 1, -600, 13)],
    102: [(0, 3, 0, 2, -600), (2, 3, 1, 5, 2), (7, 3, 1, 8, 5), (15, 3, 1, 10, 8), (25, 3, 1, 6, 10),
          (28, 0, 4, 6, 6), (33, 3, 1, 17, 6), (50, 3, 1, 30, 17)],
    103: [(0, 3, 0, 3, -600), (3, 3, 1, 6, 3), (9, 3, 1, 30, 6), (30, 2, 1, 25, 21), (55, 3, 1, 40, 25)],
    104: [(0, 3, 0, 2, -600), (2, 3, 1, 5, 2), (7, 3, 1, 12, 5), (12, 1, 1, -600, 12), (13, 3, 2, 3, -600),
          (20, 3, 1, 8, 3)],
}
CARDS_B = {201: [(0, 3, 0, 1, -600), (2, 3, 1, 4, 1), (6, 3, 1, 9, 4), (15, 1, 1, -600, 9), (16, 3, 2, 2, -600)],
           202: [(1, 3, 0, 1, -600), (2, 3, 1, 3, 1), (5, 4, 1, 10, 3)]}


CARDS_C = {301: [(0, 3, 0, 1, -600), (2, 3, 1, 4, 1), (10, 3, 1, 10, 4), (20, 3, 1, 20, 10)],
           302: [(0, 3, 0, 1, -600), (3, 3, 1, 5, 1), (8, 3, 1, 9, 5), (17, 3, 1, 20, 9)],
           303: [(0, 3, 0, 1, -600), (3, 3, 1, 5, 1), (8, 3, 1, 9, 5), (18, 3, 1, 20, 9)]}
SALT_C = "c0ffee00c0ffee00c0ffee00c0ffee00"


def card_rows(cards, upto=None):
    rows = []
    for cid, revs in cards.items():
        for d, ease, typ, ivl, last in revs:
            if upto is None or d <= upto:
                rows.append((rid(d, cid), cid, -1, ease, ivl, last, 2500 if typ else 0, 5000 if ease else 0, typ))
    return rows


def prev_rid(cid, day, cards=None):
    """Card's most recent answered row (ease 1..4) strictly before `day`."""
    prev = [rid(d, cid) for d, e, *_ in (cards or CARDS_A)[cid] if e and d < day]
    return max(prev) if prev else 0


# (device, seq, mech, arm, cid, day, base, assigned, outcome, rid_day | None | "undone", end_reason, status, updated)
SCEN = [
    ("devA", 1, 1, 1, 101, 20, 10, 10, 1, 20, 0, 0, 100),          # E1 insertion (pool 500)
    ("devA", 2, 2, 1, 102, 25, 10, 6, 1, 25, 0, 0, 100),           # shortened, manual row d28, observed d33 (late)
    ("devA", 3, 2, 1, 103, 9, 21, 30, 1, 9, 0, 0, 100),            # lengthened, overridden (lastIvl 21 at d30)
    ("devA", 4, 2, 1, 104, 12, 12, 12, 2, 12, 0, 0, 100),          # Again chosen: not applied
    ("devA", 5, 2, 0, 101, 45, 13, 13, 1, 45, 1, 0, 100),          # control, observed on time d58
    ("devA", 6, 2, 1, 102, 50, 30, 45, 4, None, 0, 0, 100),        # displayed, not answered
    ("devA", 7, 2, 1, 103, 31, 25, 40, 1, "undone", 0, 0, 100),    # answer undone (row gone)
    ("devA", 8, 2, 1, 101, 30, 16, 20, 1, 30, 0, 1, 200),          # retracted in snapshot 2 (active in 1)
    ("devA", 9, 2, 1, 999, 45, 13, 13, 1, 45, 0, 0, 100),          # wrong card for rid
    ("devA", 10, 2, 0, 104, 20, 8, 8, 4, None, 0, 0, 100),         # control, corrupted u_select
    ("devB", 1, 2, 1, 103, 55, 25, 40, 1, 55, 0, 0, 300),          # pending (card's last row)
]


def find_salt():
    for k in range(200000):
        salt = hashlib.sha256(f"fixture{k}".encode()).hexdigest()[:32]
        ok = all((pol.draw(salt, c, prev_rid(c if c != 999 else 101, d), "select") < Q_TEST) == bool(arm)
                 for dev, seq, mech, arm, c, d, *_ in SCEN if mech == 2 and seq != 10)
        if ok:
            return salt
    raise RuntimeError("no salt")


def assignment_rows(salt, snapshot):
    out = []
    for dev, seq, mech, arm, c, d, base, assigned, outcome, rday, end, status, upd in SCEN:
        if dev == "devB" and snapshot == 1:
            continue
        if seq == 8 and dev == "devA" and snapshot == 1:
            status, upd = 0, 100  # stale snapshot: still active
        card = c if c != 999 else 101
        pr = prev_rid(card, d)
        u = pol.draw(salt, c, pr, "select")
        if seq == 10:
            u = 0.987654321  # corrupted log
        r = 0 if rday is None else (rid(31, 103) if rday == "undone" else rid(rday, card))
        m = assigned / base
        out.append((dev, seq, mech, "E1" if mech == 1 else "E2", 99, arm, c, pr, rid(d, card) - 3000, u,
                    pol.draw(salt, c, pr, "m"), pol.draw(salt, c, pr, "round"),
                    (0.02 / 500) if mech == 1 else Q_TEST, 2.0, m, base, assigned, assigned, 36500, 3, 1, 0,
                    500 if mech == 1 else 0, r, outcome, end, 0, status, upd,
                    json.dumps({"note": f"seq{seq}"})))
    return out


def write_collection(path, cards, rows, research=None):
    con = sqlite3.connect(path)
    c = con.cursor()
    c.executescript("""
        create table col (id integer primary key, crt integer, mod integer, scm integer, ver integer, dty integer,
                          usn integer, ls integer, conf text, models text, decks text, dconf text, tags text);
        create table cards (id integer primary key, nid integer, did integer, ord integer, mod integer, usn integer,
                            type integer, queue integer, due integer, ivl integer, factor integer, reps integer,
                            lapses integer, left integer, odue integer, odid integer, flags integer, data text);
        create table notes (id integer primary key, guid text, mid integer, mod integer, usn integer, tags text,
                            flds text, sfld text, csum integer, flags integer, data text);
        create table revlog (id integer primary key, cid integer, usn integer, ease integer, ivl integer,
                             lastIvl integer, factor integer, time integer, type integer);""")
    decks = {"1": {"name": "Default", "conf": 1, "dyn": 0}, "1700000000001": {"name": "Fixture", "conf": 1, "dyn": 0}}
    models = {"1700000000100": {"name": "Basic"}}
    c.execute("insert into col values (1, ?, 0, 0, 11, 0, 0, 0, ?, ?, ?, '{}', '{}')",
              (BASE // 1000 - 30 * 86400, json.dumps({"rollover": 4, "localOffset": 0, "schedVer": 2}),
               json.dumps(models), json.dumps(decks)))
    for cid in cards:
        c.execute("insert into notes values (?, 'g', 1700000000100, 0, 0, '', 'front\x1fback', 'front', 0, 0, '')",
                  (cid * 10,))
        c.execute("insert into cards values (?, ?, 1700000000001, 0, 0, 0, 2, 2, 0, 1, 2500, 1, 0, 0, 0, 0, 0, '')",
                  (cid, cid * 10))
    c.executemany("insert into revlog values (?,?,?,?,?,?,?,?,?)", rows)
    if research:
        cols = ", ".join(f"{k} {'text' if k in ('device', 'policy', 'payload') else 'real' if k.startswith('u_') or k in ('p_select', 'a_eff', 'm') else 'integer'}"
                         for k in __import__("rr01_sidecars").ASSIGN_COLS)
        c.executescript(f"""
            create table rr01_meta (key text primary key, value text);
            create table rr01_devices (device text primary key, windows text);
            create table rr01_coverage (device text, day_ms integer, primary key (device, day_ms));
            create table rr01_assignments ({cols}, primary key (device, seq));""")
        c.executemany("insert into rr01_meta values (?, ?)", research["meta"].items())
        c.executemany("insert into rr01_devices values (?, ?)",
                      [(d, json.dumps(w)) for d, w in research["devices"].items()])
        c.executemany("insert into rr01_coverage values (?, ?)", research["coverage"])
        names = ", ".join(__import__("rr01_sidecars").ASSIGN_COLS[:30])  # schema 2 as first written (no targets)
        c.executemany(f"insert into rr01_assignments ({names}) values ({', '.join('?' * 30)})",
                      research["assignments"])
    con.commit()
    con.close()


def package(folder, name, builder, member=None):
    tmp = folder / (name + ".anki21")
    builder(tmp)
    with zipfile.ZipFile(folder / name, "w") as zf:
        zf.write(tmp, "collection.anki21")
        if member is not None:
            extra = folder / (name + ".rr01")
            member(extra)
            zf.write(extra, "rr01-research.sqlite")
            extra.unlink()
    tmp.unlink()


# donor C (device, seq, mech, arm, cid, day, base, assigned ivl, status, rid day | None, base/assigned target)
SCEN_C = [
    ("devC", 1, 3, 1, 301, 10, 10, None, 0, 10, (0.9, 0.86)),   # E2T treated, observed d20
    ("devC", 2, 2, 0, 302, 8, 9, 9, 2, None, None),             # unconfirmed control: joined (ivl 9 == base)
    ("devC", 3, 2, 1, 303, 8, 9, 12, 2, None, None),            # unconfirmed treated, answer has ivl 9: dropped
    ("devC", 4, 2, 1, 301, 30, 20, 25, 2, None, None),          # unconfirmed, never answered: dropped
]


def client_member(path):
    """The research member as the client's ResearchStore.export_package_tables writes it."""
    con = sqlite3.connect(path)
    con.executescript("""
        create table rr01_meta (key text primary key, value text);
        create table rr01_devices (device text primary key, windows text, salt text);
        create table rr01_coverage (device text, day_ms integer, primary key (device, day_ms));
        create table rr01_assignments (device text, seq integer, mech integer, policy text, version integer,
          arm integer, cid integer, prev_rid integer, opp_ms integer, u_select real, u_m real, u_round real,
          p_select real, a_eff real, m real, base_ivl integer, assigned_ivl integer, counterfactual_ivl integer,
          max_ivl integer, grade integer, scheduler integer, hold_until_ms integer, pool_size integer, rid integer,
          outcome integer, end_reason integer, observed_rid integer, status integer, updated_ms integer,
          payload text, base_target real, assigned_target real, primary key (device, seq));""")
    for k, v in (("schema_version", "2"), ("consent_text", "rr-consent-v1"), ("client", "fixture-client"),
                 ("salt", SALT_C), ("store_schema", "1")):
        con.execute("insert into rr01_meta values (?, ?)", (k, v))
    params = {"q": 0.02, "bands": [[None, 2.0]], "extension_cap_days": 180, "min_base_days": 4}
    wins = [{"from_ms": day_ms(5), "to_ms": None, "policy": p, "version": 1, "params": params} for p in ("E2", "E2T")]
    con.execute("insert into rr01_devices values ('devC', ?, ?)", (json.dumps(wins), SALT_C))
    con.executemany("insert into rr01_coverage values ('devC', ?)", [(day_ms(d),) for d in range(5, 41)])
    for dev, seq, mech, arm, c, d, base, assigned, status, rday, targets in SCEN_C:
        pr = prev_rid(c, d, CARDS_C)
        u = pol.draw(SALT_C, c, pr, "select")
        p = max(0.0, u - 1e-9) if arm == 0 else min(1.0, u + 0.01)  # p_select consistent with arm = u < p
        r = rid(rday, c) if rday is not None else None
        base_t, assigned_t = targets or (None, None)
        con.execute(f"insert into rr01_assignments values ({', '.join('?' * 32)})",
                    (dev, seq, mech, "E2T" if mech == 3 else "E2", 1, arm, c, pr, rid(d, c) - 3000, u,
                     pol.draw(SALT_C, c, pr, "m"), pol.draw(SALT_C, c, pr, "round"), p, 2.0, 1.0, base,
                     assigned if mech == 2 else None, assigned, 36500, 3, 3 if mech == 3 else 1, None, None, r, 1,
                     0, None, status, 100, None, base_t, assigned_t))
    con.commit()
    con.close()


# donor D: research device devD (log donated in the second snapshot) and devM, a second device of the same collection
# known only from the synced registry (no log, no coverage): its window [12, 25) is open in the first snapshot and
# closed in the second.
CARDS_D = {401: [(0, 3, 0, 1, -600), (2, 3, 1, 4, 1), (6, 3, 1, 10, 4), (30, 3, 1, 20, 10)],
           402: [(0, 3, 0, 1, -600), (3, 3, 1, 5, 1), (8, 3, 1, 9, 5), (33, 3, 1, 20, 9)],
           403: [(0, 3, 0, 1, -600), (3, 3, 1, 5, 1), (8, 3, 1, 9, 5), (35, 3, 1, 20, 9)],
           404: [(0, 3, 0, 1, -600), (2, 3, 1, 5, 1), (6, 3, 1, 8, 5)],
           405: [(0, 3, 0, 1, -600), (3, 3, 1, 20, 1), (30, 3, 1, 20, 20)],
           406: [(0, 3, 0, 1, -600), (2, 3, 1, 10, 1), (14, 3, 1, 12, 10), (26, 3, 1, 20, 12)],
           407: [(0, 3, 0, 1, -600), (3, 3, 1, 5, 1), (8, 3, 1, 9, 5), (30, 3, 1, 20, 9)],
           408: [(0, 3, 0, 1, -600), (3, 3, 1, 5, 1), (8, 3, 1, 9, 5), (31, 3, 1, 20, 9)],
           # excluded opportunity at day 6; its next review is ordinary timing (class 5)
           409: [(0, 3, 0, 1, -600), (2, 3, 1, 4, 1), (6, 3, 1, 10, 4), (30, 3, 1, 20, 10)],
           # treated 5 -> 9 at day 6, cancelled and restored (card back to 5), reviewed at day 11
           410: [(0, 3, 0, 1, -600), (2, 3, 1, 4, 1), (6, 3, 1, 9, 4), (11, 3, 1, 12, 5)],
           # treated 5 -> 4 at day 26, observed on time at day 30, which is itself a control opportunity (base 6)
           411: [(0, 3, 0, 1, -600), (2, 3, 1, 4, 1), (26, 3, 1, 4, 4), (30, 3, 1, 6, 4), (38, 3, 1, 15, 6)],
           # unified E2 v3 under RWKV-Instant: 10 -> 14 stored, presented by target at day 18 (earlier than 14 days)
           412: [(0, 3, 0, 1, -600), (2, 3, 1, 4, 1), (6, 3, 1, 14, 4), (18, 3, 1, 20, 14)],
           # unified E2 v3 under FSRS: 10 -> 7, presented by its due date on time
           413: [(0, 3, 0, 1, -600), (2, 3, 1, 4, 1), (6, 3, 1, 7, 4), (13, 3, 1, 15, 7)],
           # earlier E2 v1 interval assignment recorded under RWKV-Instant: 10 -> 8 stored, presented at day 16
           414: [(0, 3, 0, 1, -600), (2, 3, 1, 4, 1), (6, 3, 1, 8, 4), (16, 3, 1, 20, 8)],
           # unified E2 v3 observed on a device without research support: presenting scheduler unknown
           415: [(0, 3, 0, 1, -600), (2, 3, 1, 4, 1), (6, 3, 1, 12, 4), (18, 3, 1, 20, 12)]}
SALT_D = "d00dd00dd00dd00dd00dd00dd00dd00d"
# (seq, mech, arm, cid, day, base, assigned ivl, end_reason, base/assigned target, obs_target, obs_flags[,
#  (cancel_ms, cancel_reason)])
SCEN_D = [
    (1, 3, 1, 401, 6, 10, None, 1, (0.9, 0.86), 0.86, 0),    # E2T honoured: no flag; follow-up 24 <= 27: 1
    (2, 3, 1, 402, 8, 9, None, 1, (0.9, 0.85), 0.9, 0),      # target reset before the observation: flag 8
    (3, 3, 1, 403, 8, 9, None, 1, (0.9, 0.85), None, 4),     # observed on another device: flag 64; late (2)
    (4, 2, 1, 404, 6, 5, 8, 0, None, None, None),            # never observed, horizon passed: missing (0)
    (5, 2, 0, 405, 30, 20, 20, 0, None, None, None),         # control, horizon beyond the data: censored (-1)
    (6, 3, 1, 407, 8, 9, None, 1, (0.9, 0.85), 0.83, 8),     # rule target transformed; rule changed since: no flag
    (7, 3, 1, 408, 8, 9, None, 1, (0.9, 0.85), None, 8),     # transformation never used on this device: flag 8
    (8, 2, -1, 409, 6, 10, None, 0, None, None, None),       # excluded: no draw, role 6, next review class 5
    (9, 2, 1, 410, 6, 5, 9, 1, None, None, 0, (BASE + 7 * DAY, 1)),  # cancelled + restored: flags 2|8|16, class 4
    (10, 2, 1, 411, 26, 5, 4, 1, None, None, 0),             # observed on time: status 2 although row 30 is role 4
    (11, 2, 0, 411, 30, 6, 6, 1, None, None, None),          # control opportunity at the observation row
    (12, 2, 1, 412, 6, 10, 14, 1, (0.9, 0.87), 0.87, 16 | 8),  # unified, Instant: flag 256 only, class 3
    (13, 2, 1, 413, 6, 10, 7, 1, None, None, 32),             # unified, FSRS, on time: no flag, class 3
    (14, 2, 1, 414, 6, 10, 8, 1, None, None, 0),              # E2 v1 under Instant (label inferred): 4|512|1024|2048
    (15, 2, 1, 415, 6, 10, 12, 1, None, None, 4),             # unified, reconciled, unknown scheduler: 64
]
# (policy, version, scheduler) of rows that differ from the default (E2/E2T v1; scheduler 3 for E2T, else 1)
POLICY_D = {12: ("E2", 3, 3), 13: ("E2", 3, 1), 14: ("E2", 1, 3), 15: ("E2", 3, 1)}
CLIENT_SCHEMA = """
    create table rr01_meta (key text primary key, value text);
    create table rr01_devices (device text primary key, windows text, salt text, log integer);
    create table rr01_coverage (device text, day_ms integer, primary key (device, day_ms));
    create table rr01_assignments (device text, seq integer, mech integer, policy text, version integer,
      arm integer, cid integer, prev_rid integer, opp_ms integer, u_select real, u_m real, u_round real,
      p_select real, a_eff real, m real, base_ivl integer, assigned_ivl integer, counterfactual_ivl integer,
      max_ivl integer, grade integer, scheduler integer, hold_until_ms integer, pool_size integer, rid integer,
      outcome integer, end_reason integer, observed_rid integer, status integer, updated_ms integer,
      payload text, base_target real, assigned_target real, saved_target real, obs_target real, obs_flags integer,
      cancel_ms integer, cancel_reason integer, primary key (device, seq));"""


def windows_d(closed):
    params = {"q": 0.02, "bands": [[None, 2.0]], "extension_cap_days": 180, "min_base_days": 4}
    own = [{"from_ms": day_ms(5), "to_ms": None, "policy": p, "version": 1, "params": params} for p in ("E2", "E2T")]
    other = [{"from_ms": day_ms(12), "to_ms": day_ms(25) if closed else None, "policy": p, "version": 1,
              "params": params} for p in ("E2", "E2T")]
    return own, other


def member_d(snapshot):
    """Snapshot 1: devD's log withheld, so the client writes the windows-only member (both devices, log 0).
    Snapshot 2: devD's log, devM listed from the registry."""
    def build(path):
        con = sqlite3.connect(path)
        con.executescript(CLIENT_SCHEMA)
        own, other = windows_d(closed=snapshot == 2)
        meta = [("schema_version", "2"), ("client", "fixture-client"), ("store_schema", "2")]
        if snapshot == 2:
            meta += [("consent_text", "rr-consent-v1"), ("salt", SALT_D)]
        con.executemany("insert into rr01_meta values (?, ?)", meta)
        con.execute("insert into rr01_devices values ('devM', ?, null, 0)", (json.dumps(other),))
        if snapshot == 1:
            con.execute("insert into rr01_devices values ('devD', ?, null, 0)", (json.dumps(own),))
        else:
            con.execute("insert into rr01_devices values ('devD', ?, ?, 1)", (json.dumps(own), SALT_D))
            con.executemany("insert into rr01_coverage values ('devD', ?)", [(day_ms(d),) for d in range(5, 41)])
            for seq, mech, arm, c, d, base, assigned, end, targets, obs_t, obs_f, *cancel in SCEN_D:
                cancel_ms, cancel_reason = cancel[0] if cancel else (None, None)
                pr = prev_rid(c, d, CARDS_D)
                u = pol.draw(SALT_D, c, pr, "select")
                p = max(0.0, u - 1e-9) if arm == 0 else min(1.0, u + 0.01)
                if arm == -1:
                    u, p = -1.0, 0.0  # excluded: no draw
                base_t, assigned_t = targets or (None, None)
                nxt = [dd for dd, e, *_ in CARDS_D[c] if e and dd > d]
                obs_rid = rid(nxt[0], c) if end == 1 else None
                treated = arm == 1
                name, version, sched = POLICY_D.get(seq, ("E2T" if mech == 3 else "E2", 1, 3 if mech == 3 else 1))
                con.execute(f"insert into rr01_assignments values ({', '.join('?' * 37)})",
                            ("devD", seq, mech, name, version, arm, c, pr, rid(d, c) - 3000, u,
                             pol.draw(SALT_D, c, pr, "m") if treated else None,
                             pol.draw(SALT_D, c, pr, "round") if treated else None, p, 2.0 if treated else None,
                             1.0 if treated else None, base, assigned if (mech == 2 and treated) else None,
                             assigned if treated else None, 36500, 3, sched, None, None, rid(d, c), 1,
                             end, obs_rid, 0, 200, (json.dumps({"base_source": "provider", "apply": "filter"}) if obs_f == 8 else json.dumps({"base_source": "core"})) if mech == 3 else (json.dumps({"base_source": "core", "apply": "filter"}) if targets else json.dumps({"recorded_scheduler": 1, "scheduler_source": "current_preset", "preset_changed_since": False}) if seq == 14 else None),
                             base_t, assigned_t if treated else None, assigned_t, obs_t, obs_f, cancel_ms,
                             cancel_reason))
        con.commit()
        con.close()
    return build


def expected_rows_d():
    exp = {(c, d): (1, 0, 0) for c, revs in CARDS_D.items() for d, e, *_ in revs if e}
    exp.update({(401, 6): (1, 2, 0), (401, 30): (2, 3, 0),
                (402, 8): (1, 2, 0), (402, 33): (2, 3, 8),
                (403, 8): (1, 2, 0), (403, 35): (2, 3, 64),
                (404, 6): (1, 2, 0),
                (405, 30): (1, 4, 0),
                (406, 14): (0, 0, 0),    # inside devM's window: devM has no log, so unknown
                (406, 26): (0, 0, 0),    # timed by the day-14 answer, which devM could have randomized
                (407, 8): (1, 2, 0), (407, 30): (2, 3, 0),
                (408, 8): (1, 2, 0), (408, 31): (2, 3, 8),
                (409, 6): (1, 6, 0),
                (410, 6): (1, 2, 0), (410, 11): (2, 3, 2 | 8 | 16),
                (411, 26): (1, 2, 0), (411, 30): (2, 4, 0), (411, 38): (1, 5, 0),
                (412, 6): (1, 2, 0), (412, 18): (2, 3, 256),
                (413, 6): (1, 2, 0), (413, 13): (2, 3, 0),
                (414, 6): (1, 2, 0), (414, 16): (0, 3, 4 | 512 | 1024 | 2048),
                (415, 6): (1, 2, 0), (415, 18): (2, 3, 64)})
    return exp


def expected_rows_c():
    # Outside every enrollment window (days < 5) and on covered days: confirmed not randomized (as donor A).
    exp = {(c, d): (1, 0, 0) for c, revs in CARDS_C.items() for d, e, *_ in revs if e}
    exp.update({(301, 10): (1, 2, 0),   # E2T treated answer
                (301, 20): (2, 3, 0),   # its observation: timing randomized (no interval flags for targets)
                (302, 8): (1, 4, 0),    # joined unconfirmed control
                (302, 17): (1, 5, 0),   # its observation
                (303, 8): (0, 0, 0)})   # dropped unconfirmed record: unknown
    return exp


def check_metadata(check, rs):
    import numpy as np

    days = [10, 20, 30, 40]
    rids = np.array([rid(d, 500) for d in days], np.int64)
    n = len(rids)
    arrays = (rids, np.full(n, 500), np.full(n, 10), np.full(n, 10), np.ones(n, np.int64), rids)

    def status(devices, coverage=None, assignments=()):
        research = {"meta": {}, "devices": devices, "salts": {}, "assignments": list(assignments),
                    "coverage": set(coverage if coverage is not None else
                                    {("A", day_ms(d)) for d in range(0, 50)}),
                    "manual": np.zeros((0, 2), np.int64)}
        _, rr, _, _ = rs.build_sidecars(*arrays, research, ROLL_MS // 1000)
        return rr["rr_status"].tolist()

    win = lambda a, b=None, p="E2": {"from_ms": day_ms(a), "to_ms": day_ms(b) if b else None, "policy": p,  # noqa
                                     "version": 1}
    check("metadata: one enrolled, covered device -> confirmed ordinary", status({"A": [win(0)]}) == [1, 1, 1, 1])
    check("metadata: registry-only device makes its window unknown",
          status({"A": [win(0)], "B": [win(15, 35)]}) == [1, 0, 0, 0])  # day 40: its timing comes from day 30
    check("metadata: a day the device did not cover is unknown",
          status({"A": [win(0)]}, {("A", day_ms(d)) for d in range(0, 50) if d != 30}) == [1, 1, 0, 0])
    check("metadata: a review after a window closed, timed by an answer on an uncovered day in it, is unknown "
          "(record deleted or lost; window closed by leaving or a device timing out)",
          status({"A": [win(0, 25)]}, {("A", day_ms(d)) for d in range(0, 50) if d != 20}) == [1, 0, 0, 1])
    check("metadata: the same with the day covered -> confirmed ordinary",
          status({"A": [win(0, 25)]}) == [1, 1, 1, 1])
    for bad in ("not json", "{}", "[]", "[1, 2]", None):
        check(f"metadata: unreadable windows {bad!r} -> all unknown",
              status({"A": [win(0)], "B": rs.parse_windows(bad)}) == [0, 0, 0, 0])
    check("metadata: window with bad bounds fails open-ended, not closed",
          rs.parse_windows(json.dumps([{"from_ms": "x", "to_ms": "y"}]))[0] | {} == {"from_ms": 0, "to_ms": None})
    rec = {"device": "C", "seq": 1, "mech": 2, "arm": 0, "cid": 999, "prev_rid": 0, "rid": 0, "status": 0,
           "updated_ms": 1, "u_select": None, "p_select": None, "outcome": 1, "end_reason": 0}
    rec = dict.fromkeys(rs.ASSIGN_COLS) | rec
    check("metadata: device known only from its records -> all unknown",
          status({"A": [win(0)]}, assignments=[rec]) == [0, 0, 0, 0])
    check("metadata: device known only from its coverage -> all unknown",
          status({"A": [win(0)]}, {("A", day_ms(d)) for d in range(50)} | {("D", day_ms(5))}) == [0, 0, 0, 0])
    check("metadata: no enrolled device listed -> nothing confirmed ordinary", status({}) == [0, 0, 0, 0])

    def part(devices):
        return {"meta": {}, "devices": devices, "salts": {}, "coverage": [], "assignments": [],
                "manual": np.zeros((0, 2), np.int64)}
    open_b, closed_b = {"B": [win(15)]}, {"B": [win(15, 25)]}
    for order in ((open_b, closed_b), (closed_b, open_b)):
        m = rs.merge_research([part(o) for o in order])
        check("metadata: merge keeps the closed copy of a window (either order)",
              m["devices"]["B"] == [win(15, 25)], str(m["devices"]))
    m = rs.merge_research([part({"B": [win(15, 25)]}), part({"B": [win(15, 25), win(33)]}), part({"A": [win(0)]})])
    check("metadata: merge unions windows and devices across files",
          m["devices"] == {"B": [win(15, 25), win(33)], "A": [win(0)]})
    m["coverage"] = {("A", day_ms(d)) for d in range(50)}
    check("metadata: merged registry -> windows of B unknown, rest confirmed",
          status(m["devices"]) == [1, 0, 0, 0])


def research_a(snapshot, salt):
    params = {"q": Q_TEST, "bands": [[None, 2.0]], "extension_cap_days": 180, "min_base_days": 4}
    devices = {"devA": [{"from_ms": day_ms(5), "to_ms": None, "policy": "E2", "version": 99, "params": params}]}
    last = 35 if snapshot == 1 else 59
    cov = [("devA", day_ms(d)) for d in range(5, last + 1) if d != 30]
    if snapshot == 2:
        devices["devB"] = [{"from_ms": day_ms(40), "to_ms": None, "policy": "E2", "version": 99, "params": params}]
        cov += [("devB", day_ms(d)) for d in range(40, 60)]
    return {"meta": {"schema_version": "2", "consent_text": "rr-consent-v1", "client": "fixture", "salt": salt},
            "devices": devices, "coverage": cov, "assignments": assignment_rows(salt, snapshot)}


def expected_rows():
    """Expected (rr_status, rr_role, rr_flags) per (cid, day) for donor A's answered rows."""
    exp = {}
    for cid, revs in CARDS_A.items():
        for d, ease, *_ in revs:
            if ease:
                exp[(cid, d)] = (0 if d == 30 else 1, 0, 0)  # day 30: devA has no coverage; days < 5: outside window
    exp.update({(101, 20): (2, 1, 0),        # E1 answer
                (102, 25): (1, 2, 0),        # treated assignment answer (ordinary observation itself)
                (102, 33): (2, 3, 1 | 4),    # manual row between, observed after 8 > 6 days
                (103, 9): (1, 2, 0),
                (103, 30): (2, 3, 2 | 8),    # observed after 21 < 30 days; lastIvl 21 != 30: override
                (104, 12): (1, 2, 0),        # Again: not applied, next row not an observation
                (101, 45): (0, 4, 0),        # control opportunity; timed by day 30 (uncovered): unknown
                (101, 58): (1, 5, 0),        # control observation on time
                (101, 30): (0, 0, 0),        # retracted -> unknown
                (103, 55): (0, 2, 0)})       # devB treated, pending; timed by day 30 (uncovered): unknown
    return exp


def file_digests(root, tables=("revlogs", "cards", "decks")):
    out = {}
    for t in tables:
        for f in sorted((root / t).rglob("*.parquet")):
            out[str(f.relative_to(root))] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def run(converter, folders, out, extra=()):
    cmd = [sys.executable, str(converter), "--out", str(out), "--scratch", str(out) + "-scratch", "--validate", "2",
           "--source-labels", "campaign,other", *extra]
    for f in folders:
        cmd += ["--folder", str(f)]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    if res.returncode:
        sys.exit(f"converter failed: {' '.join(cmd)}\n{res.stderr[-3000:]}")
    return json.loads((out / "summary.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--base-rev", default="HEAD")
    args = ap.parse_args()
    work = Path(args.work).resolve()
    if REPO in work.parents:
        sys.exit("--work must be outside the repository")
    shutil.rmtree(work, ignore_errors=True)
    fa, fb = work / "donations-a", work / "donations-b"
    fa.mkdir(parents=True)
    fb.mkdir()
    salt = find_salt()
    rows_a = [r for r in card_rows(CARDS_A) if r[0] != rid(31, 103)]
    package(fa, f"anki-{UUID_A}-20261006T120000Z.colpkg",
            lambda p: write_collection(p, CARDS_A, card_rows(CARDS_A, upto=35), research_a(1, salt)))
    package(fa, f"anki-{UUID_A}-20261031T120000Z.colpkg",
            lambda p: write_collection(p, CARDS_A, rows_a, research_a(2, salt)))
    package(fb, f"anki-{UUID_B}-20261031T120000Z.colpkg", lambda p: write_collection(p, CARDS_B, card_rows(CARDS_B)))
    package(fb, f"anki-{UUID_C}-20261031T120000Z.colpkg", lambda p: write_collection(p, CARDS_C, card_rows(CARDS_C)),
            client_member)
    package(fb, f"anki-{UUID_D}-20261001T120000Z.colpkg",
            lambda p: write_collection(p, CARDS_D, card_rows(CARDS_D, upto=20)), member_d(1))
    package(fb, f"anki-{UUID_D}-20261106T120000Z.colpkg", lambda p: write_collection(p, CARDS_D, card_rows(CARDS_D)),
            member_d(2))

    base_script = REPO / "scripts" / f"_rr01_base_{args.base_rev.replace('/', '_')}_donations_to_dataset.py"
    blob = subprocess.run(["git", "show", f"{args.base_rev}:scripts/donations_to_dataset.py"], capture_output=True,
                          cwd=REPO, check=True)
    base_script.write_bytes(blob.stdout)
    try:
        s_base = run(base_script, [fa, fb], work / "out-base")
    finally:
        base_script.unlink()
    s_off = run(REPO / "scripts" / "donations_to_dataset.py", [fa, fb], work / "out-off")
    s_on = run(REPO / "scripts" / "donations_to_dataset.py", [fa, fb], work / "out-on", ["--sidecars"])

    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name}{(': ' + detail) if detail else ''}")

    # 1. bit identity
    d_base, d_off, d_on = (file_digests(work / o) for o in ("out-base", "out-off", "out-on"))
    check("revlogs/cards/decks parquet: base == flag off (sha256)", d_base == d_off and len(d_base) > 0,
          f"{len(d_base)} files")
    check("revlogs/cards/decks parquet: flag off == flag on (sha256)", d_off == d_on)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    check("sources.parquet: base == flag off (sha256)",
          sha(work / "out-base/sources.parquet") == sha(work / "out-off/sources.parquet"))
    src_off = pd.read_parquet(work / "out-off/sources.parquet")
    src_on = pd.read_parquet(work / "out-on/sources.parquet")
    check("sources.parquet: flag on = flag off + rr_* columns",
          src_on[src_off.columns].equals(src_off) and all(c.startswith("rr_") for c in set(src_on) - set(src_off)))
    strip = lambda s: {k: v for k, v in s.items() if k not in ("generated", "seconds", "peak_memory_gb",  # noqa
                                                               "loader_check")}
    check("summary.json (minus timing): base == off == on", strip(s_base) == strip(s_off) == strip(s_on))
    check("loader check ok (flag on)", all(v.get("ok") for v in s_on.get("loader_check", {}).values()))
    check("no sidecars without the flag", not any((work / "out-off" / t).exists()
                                                  for t in ("schedule", "research", "research_assignments")))

    # 2. sidecar contents
    import rr01_sidecars as rs
    out = work / "out-on"
    for _, u in src_on.sort_values("user_id").iterrows():
        user = int(u["user_id"])
        rv = pd.read_parquet(out / "revlogs" / f"user_id={user}")
        sc = rs.read_sidecar(out, user, "schedule")
        rr = rs.read_sidecar(out, user, "research")
        allcards = next(c for c in (CARDS_A, CARDS_B, CARDS_C, CARDS_D) if set(rv["card_id"]) <= set(c))
        start = rid(0, 100) - ((rid(0, 100) - ROLL_MS) % DAY)
        day_of = ((rv["review_time"].to_numpy() + 5000 - start) // DAY).astype(int)
        want = {(c, d): (ivl, last) for c, revs in allcards.items() for d, e, _, ivl, last in revs if e}
        got = {(int(c), int(d)): (int(a), int(b)) for c, d, a, b in zip(rv["card_id"], day_of, sc["ivl"], sc["last_ivl"])}
        check(f"user {user}: schedule ivl/last_ivl match the source rows", got == want)
        if allcards is CARDS_A:
            exp = expected_rows()
            gotr = {(int(c), int(d)): (int(s), int(r), int(f)) for c, d, s, r, f in
                    zip(rv["card_id"], day_of, rr["rr_status"], rr["rr_role"], rr["rr_flags"])}
            bad = {k: (gotr.get(k), v) for k, v in exp.items() if gotr.get(k) != v}
            check(f"user {user}: per-row status/role/flags as expected ({len(exp)} rows)", not bad, str(bad)[:600])
            m = {k: int(v) for k, v in u.to_dict().items() if k.startswith("rr_")}
            want_acc = dict(rr_assignments=11, rr_treated=9, rr_controls=2, rr_retracted=1, rr_no_rid=2,
                            rr_not_in_rows=1, rr_cid_mismatch=1, rr_applied=3, rr_observed=3, rr_pending=1,
                            rr_overrides=1, rr_manual_between=1, rr_u_mismatch=1, rr_arm_mismatch=0, rr_e1=1)
            check(f"user {user}: record accounting", all(m[k] == v for k, v in want_acc.items()),
                  json.dumps({k: (m[k], v) for k, v in want_acc.items() if m[k] != v}))
            A = rs.read_sidecar(out, user, "research_assignments").set_index(["device", "seq"])
            check(f"user {user}: assignments table keeps incomplete assignments (ITT) and drops retracted",
                  len(A) == 10 and ("devA", 8) not in A.index and int(A.loc[("devA", 6), "outcome"]) == 4
                  and int(A.loc[("devA", 6), "join"]) == 0 and int(A.loc[("devA", 7), "join"]) == -1)
            a2, a3, a5 = A.loc[("devA", 2)], A.loc[("devA", 3)], A.loc[("devA", 5)]
            check(f"user {user}: derived fields (elapsed, lastIvl at observation, override, manual)",
                  (a2.elapsed_days, a2.last_ivl_at_obs, a2.override, a2.manual_between) == (8, 6, 0, 1)
                  and (a3.elapsed_days, a3.last_ivl_at_obs, a3.override) == (21, 21, 1)
                  and (a5.elapsed_days, a5.override, a5.base_ivl, a5.assigned_ivl) == (13, 0, 13, 13),
                  f"{a2.elapsed_days, a2.last_ivl_at_obs, a3.elapsed_days, a3.last_ivl_at_obs, a5.elapsed_days}")
            check(f"user {user}: original, assigned interval, probability, policy version preserved",
                  (int(a3.base_ivl), int(a3.assigned_ivl), float(a3.p_select), a3.policy, int(a3.version))
                  == (21, 30, Q_TEST, "E2", 99))
            check(f"user {user}: logged draws recomputed from the exported salt",
                  int(A.loc[("devA", 10), "u_check"]) == 0
                  and all(int(A.loc[k, "u_check"]) == 1 for k in A.index if k != ("devA", 10)))
            check(f"user {user}: assignment rows point at the right review_th",
                  all(int(rr.loc[int(A.loc[k, "assign_th"]) - 1, "rr_assign"]) >= 0
                      for k in A.index if int(A.loc[k, "assign_th"]) > 0))
        elif allcards is CARDS_C:
            exp = expected_rows_c()
            gotr = {(int(c), int(d)): (int(s), int(r), int(f)) for c, d, s, r, f in
                    zip(rv["card_id"], day_of, rr["rr_status"], rr["rr_role"], rr["rr_flags"])}
            bad = {k: (gotr.get(k), v) for k, v in exp.items() if gotr.get(k) != v}
            check(f"user {user}: client package member: per-row status/role/flags ({len(exp)} rows)", not bad,
                  str(bad)[:600])
            m = {k: int(v) for k, v in u.to_dict().items() if k.startswith("rr_")}
            want_acc = dict(rr_assignments=4, rr_treated=3, rr_controls=1, rr_threshold=1, rr_unconfirmed_joined=1,
                            rr_unconfirmed_dropped=2, rr_applied=1, rr_observed=2, rr_u_mismatch=0,
                            rr_arm_mismatch=0, rr_retracted=0)
            check(f"user {user}: client package member: record accounting",
                  all(m[k] == v for k, v in want_acc.items()),
                  json.dumps({k: (m[k], v) for k, v in want_acc.items() if m[k] != v}))
            A = rs.read_sidecar(out, user, "research_assignments").set_index(["device", "seq"])
            c1, c2 = A.loc[("devC", 1)], A.loc[("devC", 2)]
            check(f"user {user}: E2T targets kept, unconfirmed control joined (confirm 2), dropped records absent",
                  len(A) == 2 and int(c1.mech) == 3 and (float(c1.base_target), float(c1.assigned_target))
                  == (0.9, 0.86) and int(c1.elapsed_days) == 10 and int(c1.confirm) == 1
                  and int(c2.confirm) == 2 and int(c2.join) == 1 and int(c2.observe_th) > 0
                  and all(int(A.loc[k, "u_check"]) == 1 for k in A.index))
        elif allcards is CARDS_D:
            exp = expected_rows_d()
            gotr = {(int(c), int(d)): (int(s), int(r), int(f)) for c, d, s, r, f in
                    zip(rv["card_id"], day_of, rr["rr_status"], rr["rr_role"], rr["rr_flags"])}
            bad = {k: (gotr.get(k), v) for k, v in exp.items() if gotr.get(k) != v}
            check(f"user {user}: registry-only device unknown, merged windows, E2T observation flags "
                  f"({len(exp)} rows)", not bad, str(bad)[:600])
            m = {k: int(v) for k, v in u.to_dict().items() if k.startswith("rr_")}
            want_acc = dict(rr_assignments=15, rr_treated=12, rr_controls=2, rr_excluded=1, rr_cancelled=1,
                            rr_threshold=5, rr_target_overrides=2, rr_target_unknown=2, rr_missing_outcomes=1,
                            rr_censored=1, rr_u_mismatch=0, rr_arm_mismatch=0, rr_unified=3, rr_next_instant=1,
                            rr_not_applied=1, rr_interval_changed=1, rr_scheduler_inferred=1)
            check(f"user {user}: E2T observation and follow-up accounting",
                  all(m.get(k) == v for k, v in want_acc.items()),
                  json.dumps({k: (m.get(k), v) for k, v in want_acc.items() if m.get(k) != v}))
            A = rs.read_sidecar(out, user, "research_assignments").set_index(["device", "seq"])
            fu = {int(k[1]): (int(A.loc[k, "horizon_days"]), int(A.loc[k, "follow_up"])) for k in A.index
                  if not pd.isna(A.loc[k, "horizon_days"])}
            check(f"user {user}: assignment-time follow-up horizon (both arms) and status; none for exclusions",
                  fu == {1: (27, 1), 2: (25, 1), 3: (25, 2), 4: (17, 0), 5: (50, -1), 6: (25, 1), 7: (25, 1),
                         9: (17, 1), 10: (17, 1), 11: (19, 1), 12: (27, 1), 13: (27, 1), 14: (27, 1),
                         15: (27, 1)} and pd.isna(A.loc[("devD", 8), "follow_up"]),
                  str(fu))
            cls = {(int(c), int(d)): int(k) for c, d, k in zip(rv["card_id"], day_of, rr["rr_class"])}
            want_cls = {(401, 2): 1, (401, 30): 3, (402, 33): 3, (405, 30): 1, (406, 14): 0, (409, 6): 1,
                        (409, 30): 5, (410, 11): 4, (411, 30): 3, (411, 38): 2, (412, 18): 3, (413, 13): 3,
                        (414, 16): 6, (415, 18): 3}
            check(f"user {user}: rr_class: ordinary, randomized, interrupted (cancelled), comparison, excluded, "
                  "unknown; a randomized observation that is also an opportunity stays randomized",
                  all(cls.get(k) == v for k, v in want_cls.items()),
                  str({k: (cls.get(k), v) for k, v in want_cls.items() if cls.get(k) != v}))
            d9, d8 = A.loc[("devD", 9)], A.loc[("devD", 8)]
            check(f"user {user}: cancellation and exclusion kept with their draw (arm, m, p_select)",
                  int(d9.arm) == 1 and int(d9.cancel_reason) == 1 and int(d9.cancel_ms) == BASE + 7 * DAY
                  and float(d9.m) == 1.0 and int(d8.arm) == -1 and float(d8.p_select) == 0.0
                  and pd.isna(d8.cancel_ms))
            d2, d5 = A.loc[("devD", 2)], A.loc[("devD", 5)]
            check(f"user {user}: observation target and control baseline kept",
                  float(d2.obs_target) == 0.9 and int(d2.override) == 1 and int(d5.max_ivl) == 36500
                  and pd.isna(d5.a_eff))
        else:
            check(f"user {user}: no research metadata -> all rows unknown (0), never confirmed ordinary",
                  (rr["rr_status"] == 0).all() and (rr["rr_role"] == 0).all()
                  and len(rs.read_sidecar(out, user, "research_assignments")) == 0)

    # 2b. enrollment metadata: merging, and incomplete metadata never yields "confirmed ordinary" in a window
    check_metadata(check, rs)

    # 3. training features unchanged
    sys.path.insert(0, str(REPO))
    from rwkv.data_processing import get_rwkv_data
    for user in src_on["user_id"]:
        a, b = get_rwkv_data(work / "out-off", int(user)), get_rwkv_data(work / "out-on", int(user))
        check(f"user {user}: get_rwkv_data identical with and without sidecars", a.equals(b), f"{a.shape}")

    # 4. policy vectors
    vec = REPO / "artifacts" / "ex" / "rr01" / "e2-policy-vectors.json"
    if vec.exists():
        cases = json.loads(vec.read_text())
        same = all(json.dumps(pol.assign(c["salt"], c["cid"], c["prev_rid"], {int(k): v for k, v in c["bases"].items()},
                                         pol.POLICIES[(c["policy"], c["version"])], c["max_ivl"], c["chosen"]),
                              sort_keys=True) == json.dumps(c["expected"], sort_keys=True) for c in cases)
        check(f"policy test vectors reproduce ({len(cases)} cases)", same)
    tvec = REPO / "artifacts" / "ex" / "rr01" / "e2t-policy-vectors.json"
    if tvec.exists():
        cases = json.loads(tvec.read_text())
        check(f"E2T policy test vectors reproduce ({len(cases)} cases)", json.dumps(pol.target_vectors()) == json.dumps(cases))
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
