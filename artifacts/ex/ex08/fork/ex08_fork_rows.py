#!/usr/bin/env python
"""EX08: one dataset user's revlog as fork replay rows (EX01's ex01_fork_rows.py layout) plus the show time
(review_time of the show-time export anki-revlogs-10k-id, aligned by the parquet row index) as the 13th field.
Review-level data: written to scratch only, never committed.
usage: ex08_fork_rows.py --data DATA --time-data TIME --user U --out rows.json"""
import argparse
import json
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
for k in ("data", "time-data", "out"):
    ap.add_argument(f"--{k}", required=True)
ap.add_argument("--user", type=int, required=True)
a = ap.parse_args()
d = Path(a.data)
r = pd.read_parquet(d / "revlogs" / f"user_id={a.user}")
t = pd.read_parquet(Path(a.time_data) / "revlogs" / f"user_id={a.user}", columns=["rating", "duration", "review_time"])
t = t.reindex(r.index)
assert (t["rating"].to_numpy() == r["rating"].to_numpy()).all() and (t["duration"].to_numpy() == r["duration"].to_numpy()).all()
cards = pd.read_parquet(d / "cards" / f"user_id={a.user}").set_index("card_id")
decks = pd.read_parquet(d / "decks" / f"user_id={a.user}").set_index("deck_id")
note = r["card_id"].map(cards["note_id"]); deck = r["card_id"].map(cards["deck_id"]); preset = deck.map(decks["preset_id"])
opt = lambda v: None if pd.isna(v) else int(v)
rows = [[i, int(c), opt(n), opt(dk), opt(p), int(e), int(du), int(s), int(day), int(ed), int(es), True, int(sm)]
        for i, (c, n, dk, p, e, du, s, day, ed, es, sm) in enumerate(zip(
            r["card_id"], note, deck, preset, r["rating"], r["duration"], r["state"], r["day_offset"],
            r["elapsed_days"], r["elapsed_seconds"], t["review_time"]))]
Path(a.out).write_text(json.dumps({"user": a.user, "rows": rows}))
print(json.dumps({"user": a.user, "rows": len(rows), "out": a.out}))
