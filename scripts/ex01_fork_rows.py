"""EX01 A5 R1/R4: one dataset user's revlog as the fork bench's Row tuples (rslib/src/rwkv/state_scope_bench.rs `Row`):
(row index, card_id, note_id, deck_id, preset_id, ease, duration ms, card_type, day_offset, elapsed_days, elapsed_seconds, true).
card_type is the dataset's state (0 new, 1 learning, 2 review, 3 relearning, as Anki's card type at the answer); cards absent
from the cards table (deleted) get no note/deck/preset. Local only (review-level data, never committed).
usage: ex01_fork_rows.py --data DATA --user U --out rows.json [--limit N]
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--user", type=int, required=True); ap.add_argument("--out", required=True)
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
d = Path(a.data)
r = pd.read_parquet(d / "revlogs" / f"user_id={a.user}")
if a.limit:
    r = r.iloc[:a.limit]
cards = pd.read_parquet(d / "cards" / f"user_id={a.user}").set_index("card_id")
decks = pd.read_parquet(d / "decks" / f"user_id={a.user}").set_index("deck_id")
note = r["card_id"].map(cards["note_id"]); deck = r["card_id"].map(cards["deck_id"]); preset = deck.map(decks["preset_id"])
opt = lambda v: None if pd.isna(v) else int(v)
rows = [[i, int(c), opt(n), opt(dk), opt(p), int(e), int(du), int(s), int(day), int(ed), int(es), True]
        for i, (c, n, dk, p, e, du, s, day, ed, es) in enumerate(zip(r["card_id"], note, deck, preset, r["rating"], r["duration"],
                                                                     r["state"], r["day_offset"], r["elapsed_days"], r["elapsed_seconds"]))]
Path(a.out).write_text(json.dumps({"user": a.user, "rows": rows}))
print(json.dumps({"user": a.user, "rows": len(rows), "out": a.out}))
