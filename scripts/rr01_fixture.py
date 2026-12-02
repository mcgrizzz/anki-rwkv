"""RR01 end-to-end fixture for the opt-in dataset sidecars (scripts/donations_to_dataset.py --sidecars).

Builds synthetic donations (no real data): donor A = two overlapping snapshots of one collection from two research
devices, with research tables (E1 insertion, E2 assignment with an interrupted early observation, a selection
retracted in the newer snapshot but active in the stale one, an undone answer, a card mismatch, an unanswered
selection, an E2 assignment still pending, a day without complete coverage); donor B = a plain collection.
Then checks:
  1. bit-identity: revlogs/cards/decks parquet files, sources.parquet and summary.json (minus timing) of the
     converter at --base-rev (default HEAD) == this converter without --sidecars == with --sidecars (the latter
     only adds schedule/, research/ and rr_* columns in sources.parquet);
  2. sidecar contents against the expected values row by row;
  3. training features: rwkv.data_processing.get_rwkv_data gives identical frames with and without --sidecars.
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

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
DAY = 86_400_000
BASE = 1_788_264_000_000  # 2026-09-01 12:00 UTC
ROLL_MS = 4 * 3_600_000    # rollover 4, UTC
UUID_A = "11111111-2222-4333-8444-555555555555"
UUID_B = "66666666-7777-4888-9999-aaaaaaaaaaaa"


def rid(day, k=0):
    return BASE + day * DAY + k * 60_000


def day_ms(day):
    return BASE + day * DAY - ((BASE + day * DAY - ROLL_MS) % DAY)


# card -> [(day, ease, type, ivl, lastIvl)]; type 0 learn, 1 review, 4 manual (ease 0)
CARDS_A = {
    101: [(0, 3, 0, 1, -600), (1, 3, 1, 3, 1), (4, 3, 1, 6, 3), (10, 3, 1, 10, 6), (20, 3, 1, 16, 10),
          (30, 3, 1, 15, 16), (45, 3, 1, 13, 15), (58, 1, 1, -600, 13)],
    102: [(0, 3, 0, 2, -600), (2, 3, 1, 5, 2), (7, 3, 1, 8, 5), (15, 3, 1, 10, 8), (25, 3, 1, 10, 10),
          (28, 0, 4, 5, 10), (33, 3, 1, 17, 10), (50, 3, 1, 30, 17)],
    103: [(0, 3, 0, 3, -600), (3, 3, 1, 6, 3), (9, 3, 1, 21, 6), (30, 2, 1, 25, 21), (55, 3, 1, 40, 25)],
}
CARDS_B = {201: [(0, 3, 0, 1, -600), (2, 3, 1, 4, 1), (6, 3, 1, 9, 4), (15, 1, 1, -600, 9), (16, 3, 1, 2, -600)],
           202: [(1, 3, 0, 1, -600), (2, 3, 1, 3, 1), (5, 4, 1, 10, 3)]}


def card_rows(cards, upto=None):
    rows = []
    for cid, revs in cards.items():
        for k, (d, ease, typ, ivl, last) in enumerate(revs):
            if upto is None or d <= upto:
                rows.append((rid(d, cid - 100), cid, -1, ease, ivl, last, 2500 if typ else 0, 5000 if ease else 0, typ))
    return rows


def sel(device, sel_id, cid, mech, rid_, status, updated, payload=None, p=0.0004):
    return (device, sel_id, cid, mech, 1, 1, p, (rid_ or rid(0)) - 1000, rid_, status, updated,
            json.dumps(payload or {}))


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
        c.executescript("""
            create table rr01_meta (key text primary key, value text);
            create table rr01_devices (device text primary key, windows text);
            create table rr01_coverage (device text, day_ms integer, primary key (device, day_ms));
            create table rr01_selections (device text, sel_id integer, cid integer, mech integer, policy integer,
                version integer, p_select real, presented_ms integer, rid integer, status integer,
                updated_ms integer, payload text, primary key (device, sel_id));""")
        c.executemany("insert into rr01_meta values (?, ?)", research["meta"].items())
        c.executemany("insert into rr01_devices values (?, ?)",
                      [(d, json.dumps(w)) for d, w in research["devices"].items()])
        c.executemany("insert into rr01_coverage values (?, ?)", research["coverage"])
        c.executemany("insert into rr01_selections values (?,?,?,?,?,?,?,?,?,?,?,?)", research["selections"])
    con.commit()
    con.close()


def package(folder, name, builder):
    tmp = folder / (name + ".anki21")
    builder(tmp)
    with zipfile.ZipFile(folder / name, "w") as zf:
        zf.write(tmp, "collection.anki21")
    tmp.unlink()


def research_a(snapshot):
    win_a = [{"from_ms": day_ms(10), "to_ms": None, "policy": 1, "version": 1, "params": {"p": 0.02, "cap": 10}}]
    win_b = [{"from_ms": day_ms(40), "to_ms": None, "policy": 1, "version": 1, "params": {"p": 0.02, "cap": 10}}]
    last = 35 if snapshot == 1 else 59
    cov = [("devA", day_ms(d)) for d in range(10, last + 1) if d != 30]
    devices = {"devA": win_a}
    sels = [sel("devA", 1, 101, 1, rid(20, 101 - 100), 0, 100),                                 # E1 insertion
            sel("devA", 2, 102, 2, rid(25, 102 - 100), 0, 100, {"m": 0.5, "base_ivl": 20, "applied_ivl": 10}),
            sel("devA", 4, 103, 1, rid(31, 103 - 100), 0, 100)]                                  # answer undone
    if snapshot == 1:
        sels.append(sel("devA", 3, 101, 1, rid(30, 101 - 100), 0, 100))                          # stale: active
    else:
        devices["devB"] = win_b
        cov += [("devB", day_ms(d)) for d in range(40, 60)]
        sels += [sel("devA", 3, 101, 1, rid(30, 101 - 100), 1, 200),                            # retracted later
                 sel("devA", 5, 999, 1, rid(45, 101 - 100), 0, 100),                             # wrong card
                 sel("devA", 6, 102, 1, 0, 0, 100),                                             # never answered
                 sel("devB", 1, 103, 2, rid(55, 103 - 100), 0, 300, {"m": 2.0, "base_ivl": 20, "applied_ivl": 40})]
    return {"meta": {"schema_version": "1", "consent_text": "rr-consent-v1", "client": "fixture"},
            "devices": devices, "coverage": cov, "selections": sels}


def expected_a():
    """Expected (rr_status, rr_role, rr_flags) per (cid, day) for donor A (answered rows only)."""
    exp = {}
    for cid, revs in CARDS_A.items():
        for d, ease, typ, _, _ in revs:
            if ease == 0:
                continue
            exp[(cid, d)] = (0 if d == 30 else 1, 0, 0)  # day 30: devA has no coverage
    exp[(101, 20)] = (2, 1, 0)
    exp[(102, 25)] = (1, 2, 0)       # assignment answer itself is an ordinary observation
    exp[(102, 33)] = (2, 3, 1 | 2)   # interrupted by the manual row, observed after 8 days < 10 assigned
    exp[(101, 30)] = (0, 0, 0)       # retracted (and day 30 uncovered)
    exp[(103, 55)] = (1, 2, 0)       # E2 assignment still pending (card's last row)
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
    rows_a = card_rows(CARDS_A)
    rows_a = [r for r in rows_a if r[0] != rid(31, 103 - 100)]  # (an undone answer leaves no row)
    package(fa, f"anki-{UUID_A}-20261006T120000Z.colpkg",
            lambda p: write_collection(p, CARDS_A, card_rows(CARDS_A, upto=35), research_a(1)))
    package(fa, f"anki-{UUID_A}-20261031T120000Z.colpkg",
            lambda p: write_collection(p, CARDS_A, rows_a, research_a(2)))
    package(fb, f"anki-{UUID_B}-20261031T120000Z.colpkg", lambda p: write_collection(p, CARDS_B, card_rows(CARDS_B)))

    # converter at the base revision
    base = work / "base_converter"
    base.mkdir()
    for name in ("donations_to_dataset.py", "donor_inventory.py", "review_dedup.py", "anki_dataset_proto.py"):
        blob = subprocess.run(["git", "show", f"{args.base_rev}:scripts/{name}"], capture_output=True, cwd=REPO)
        if blob.returncode == 0:
            (base / name).write_bytes(blob.stdout)
    # the base copy must resolve REPO to this repository (it uses parents[1] / "scripts"): place it under scripts/
    base_script = REPO / "scripts" / f"_rr01_base_{args.base_rev.replace('/', '_')}_donations_to_dataset.py"
    shutil.copy(base / "donations_to_dataset.py", base_script)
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
    check("loader check ok (flag on)", all(v.get("ok") for v in s_on.get("loader_check", {}).values()),
          json.dumps(s_on.get("loader_check")))
    check("no sidecars without the flag", not (work / "out-off/schedule").exists()
          and not (work / "out-off/research").exists())

    # 2. sidecar contents
    sys.path.insert(0, str(REPO / "scripts"))
    import rr01_sidecars as rs
    users = src_on.sort_values("user_id")
    out = work / "out-on"
    for _, u in users.iterrows():
        user = int(u["user_id"])
        rv = pd.read_parquet(out / "revlogs" / f"user_id={user}")
        sc = rs.read_sidecar(out, user, "schedule")
        rr = rs.read_sidecar(out, user, "research")
        cards = set(rv["card_id"])
        allcards = CARDS_A if cards <= set(CARDS_A) else CARDS_B
        # schedule: ivl/lastIvl of the matching row (frame rows are in review_time order; match on card and day)
        start = rid(0) - ((rid(0) - ROLL_MS) % DAY)
        day_of = ((rv["review_time"].to_numpy() + 5000 - start) // DAY).astype(int)
        want = {(c, d): (ivl, last) for c, revs in allcards.items() for d, e, _, ivl, last in revs if e}
        got = {(int(c), int(d)): (int(a), int(b)) for c, d, a, b in
               zip(rv["card_id"], day_of, sc["ivl"], sc["last_ivl"])}
        check(f"user {user}: schedule ivl/last_ivl match the source rows", got == want,
              "" if got == want else f"{sorted(set(got.items()) ^ set(want.items()))[:6]}")
        if allcards is CARDS_A:
            exp = expected_a()
            gotr = {(int(c), int(d)): (int(s), int(r), int(f)) for c, d, s, r, f in
                    zip(rv["card_id"], day_of, rr["rr_status"], rr["rr_role"], rr["rr_flags"])}
            bad = {k: (gotr.get(k), v) for k, v in exp.items() if gotr.get(k) != v}
            check(f"user {user}: research status/role/flags as expected ({len(exp)} rows)", not bad, str(bad)[:500])
            m = u.to_dict()
            check(f"user {user}: record accounting", (m["rr_selections"], m["rr_retracted"], m["rr_unanswered"],
                                                     m["rr_not_in_rows"], m["rr_cid_mismatch"], m["rr_attached"],
                                                     m["rr_e2_observed"], m["rr_e2_pending"], m["rr_e2_interrupted"])
                  == (7, 1, 1, 1, 1, 3, 1, 1, 1), json.dumps({k: m[k] for k in m if k.startswith("rr_")}))
            pay = rr.loc[rr["rr_role"] == 2, "rr_payload"].tolist()
            check(f"user {user}: E2 payload preserved verbatim", any('"applied_ivl": 10' in p for p in pay))
        else:
            check(f"user {user}: no research metadata -> all rows unknown (0), never confirmed ordinary",
                  (rr["rr_status"] == 0).all() and (rr["rr_role"] == 0).all())

    # 3. training features unchanged
    sys.path.insert(0, str(REPO))
    from rwkv.data_processing import get_rwkv_data
    for user in users["user_id"]:
        a, b = get_rwkv_data(work / "out-off", int(user)), get_rwkv_data(work / "out-on", int(user))
        check(f"user {user}: get_rwkv_data identical with and without sidecars", a.equals(b), f"{a.shape}")
    print("ALL PASS" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
