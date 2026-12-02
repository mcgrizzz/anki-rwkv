"""RR01 phase 0b on one real collection: scheduled (lastIvl) vs actual elapsed interval, from the full Anki revlog.
Read-only on a copy. Prints aggregates only.

usage: python3 -I rr01_schedule_local.py <collection.anki2>
"""
import json
import sqlite3
import sys

import numpy as np
import pandas as pd

con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
cfg = {k: v for k, v in con.execute("select key, val from config")}
def cv(k, d=None):
    v = cfg.get(k)
    try:
        return json.loads(v) if v is not None else d
    except Exception:
        return d
rollover = cv("rollover", 4)
local_off = cv("localOffset", None)  # minutes west of UTC
crt = con.execute("select crt from col").fetchone()[0]
print(f"rollover={rollover} localOffset={local_off} creationOffset={cv('creationOffset')} fsrs={cv('fsrs')}")
print("fork keys:", sorted({k.split('_')[0] for k in cfg if 'rwkv' in k.lower() or 'donation' in k.lower() or 'research' in k.lower()})[:20])

rv = pd.read_sql("select id, cid, ease, ivl, lastIvl, factor, time, type from revlog order by cid, id", con)
print(f"revlog rows {len(rv):,}; type counts {rv['type'].value_counts().sort_index().to_dict()}; ease0 {int((rv['ease']==0).sum()):,}")
off = -(local_off or 0) * 60
rv["day"] = np.floor((rv["id"] / 1000 + off - rollover * 3600) / 86400).astype(np.int64)
rv["date"] = pd.to_datetime(rv["id"], unit="ms")

# previous row of the same card (any row, including manual/rescheduled ease-0 rows) and previous answered row
rv["prev_day"] = rv.groupby("cid")["day"].shift(1)
rv["prev_ivl"] = rv.groupby("cid")["ivl"].shift(1)
rv["prev_type"] = rv.groupby("cid")["type"].shift(1)
rv["prev_ease"] = rv.groupby("cid")["ease"].shift(1)
ans = rv[rv["ease"] > 0].copy()
ans["prev_ans_day"] = ans.groupby("cid")["day"].shift(1)

# review answers of graduated cards: type 1 (Review) or 3 with factor != 0 (rescheduling filtered); lastIvl > 0 is days
R = rv[(rv["ease"] > 0) & (rv["type"].isin([1, 3])) & (rv["lastIvl"] > 0) & rv["prev_day"].notna()].copy()
R = R[~((R["type"] == 3) & (R["factor"] == 0))]
R["elapsed"] = (R["day"] - R["prev_day"]).astype(int)          # since the previous revlog row (due anchor)
R["sched"] = R["lastIvl"].astype(int)
# due anchor: the previous row's ivl if it was a positive day interval, else lastIvl
R["due_ivl"] = np.where(R["prev_ivl"] > 0, R["prev_ivl"], R["sched"]).astype(int)
R["delta"] = R["elapsed"] - R["due_ivl"]                       # <0 early, 0 on time, >0 late
R["ratio"] = R["elapsed"] / R["due_ivl"].clip(lower=1)
R["prev_manual"] = R["prev_ease"] == 0
R["grade_now"] = R["time"] == 0
R["y"] = (R["ease"] > 1).astype(int)
print(f"\ngraduated review answers analysed: {len(R):,} (cards {R['cid'].nunique():,}); first {R['date'].min().date()} last {R['date'].max().date()}")


def dist(df, title):
    b = pd.cut(df["delta"], [-1e9, -7, -1, 0, 1, 2, 7, 30, 1e9], right=False,
               labels=["early 8d+", "early 2-7d", "early 1d", "on time", "late 1d", "late 2-6d", "late 7-29d", "late 30d+"])
    t = df.groupby(b, observed=True).agg(n=("y", "size"), recall=("y", "mean"), ratio_med=("ratio", "median"))
    t["share"] = (t["n"] / len(df)).round(4)
    print(f"\n## {title} (n={len(df):,})\n" + t.to_string())


dist(R, "all graduated review answers: elapsed minus scheduled due")
rb = pd.cut(R["ratio"], [0, 0.25, 0.5, 0.8, 0.95, 1.05, 1.25, 2, 4, 1e9], right=False)
print("\nratio elapsed/scheduled:\n", (R.groupby(rb, observed=True)["y"].agg(["size", "mean"])).assign(share=lambda t: (t["size"] / len(R)).round(4)).to_string())
print("\nearly answers by revlog type / grade-now / after a manual row:")
E = R[R["delta"] < 0]
print({"early_total": len(E), "type1": int((E["type"] == 1).sum()), "type3": int((E["type"] == 3).sum()),
       "grade_now(time=0)": int(E["grade_now"].sum()), "prev_row_manual": int(E["prev_manual"].sum())})
R["year_q"] = R["date"].dt.to_period("Q")
q = R.groupby("year_q").agg(n=("y", "size"), early=("delta", lambda d: (d < 0).mean()), on_time=("delta", lambda d: (d == 0).mean()),
                            late7=("delta", lambda d: (d >= 7).mean()), recall=("y", "mean"))
print("\nby quarter:\n", q.tail(12).round(3).to_string())
for since in ["2026-10-01"]:
    dist(R[R["date"] >= since], f"since {since} (fork period)")

# today's E1 eligible pool (home deck, review, not due, queue 2)
today = int(np.floor((pd.Timestamp.now(tz="UTC").timestamp() + off - rollover * 3600) / 86400) - np.floor((crt + off - rollover * 3600) / 86400))
pool = con.execute("select count(*) from cards where queue=2 and type=2 and odid=0 and due>?", (today,)).fetchone()[0]
due = con.execute("select count(*) from cards where queue=2 and type=2 and due<=?", (today,)).fetchone()[0]
susp = con.execute("select count(*) from cards where queue<0").fetchone()[0]
print(f"\ncollection day {today}: E1 pool (review, home deck, due > today) = {pool:,}; due review cards = {due:,}; suspended/buried = {susp:,}")
dcs = con.execute("select id, name, config from deck_config").fetchall() if con.execute("select count(*) from sqlite_master where name='deck_config'").fetchone()[0] else []
print(f"presets: {len(dcs)}")
