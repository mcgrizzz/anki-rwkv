"""RR01: schedule sidecars for anki-revlogs-10k users from anki-revlogs-10k-raw (.revlog exports with interval and
last_interval), aligned row by row with the 10k dataset's revlogs parquet (answer-time layout). Each user is
rebuilt with scripts/donations_to_dataset.build_revlogs and accepted only if every dataset column and the card
grouping match exactly. Also flags rows preceded (since the card's previous answer) by a manual row (ease 0).

Writes OUT/user_id=N.parquet: review_th, rid, ivl, last_ivl, rtype, after_manual; and OUT/alignment.json.
usage: python rr01_raw_schedule.py RAW_REVLOG_DIR DATASET_DIR USERS.json OUT [--workers 8]
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anki_dataset_proto as proto  # noqa: E402
import donations_to_dataset as conv  # noqa: E402

RAW, DATA, USERS, OUT = (Path(x) for x in sys.argv[1:5])
WORKERS = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
COLS = ["day_offset", "rating", "state", "duration", "elapsed_days", "elapsed_seconds"]


def one(user):
    try:
        d = proto.read_dataset(RAW / f"{user}.revlog")
        r = {k: np.frombuffer(v, np.int64) for k, v in d["revlogs"].items()}
        m = r["button_chosen"] >= 1
        rev = np.zeros(int(m.sum()), conv.REV_DT)
        rev["id"], rev["cid"], rev["ease"] = r["id"][m], r["cid"][m], r["button_chosen"][m]
        rev["time"], rev["type"], rev["factor"] = r["taken_millis"][m], np.clip(r["review_kind"][m], 0, 5), r["ease_factor"][m]
        frame, ids = conv.build_revlogs(rev, d["next_day_at"], show_time=False, with_ids=True)
        frame = frame.reset_index(drop=True)
        ten = pd.read_parquet(DATA / "revlogs" / f"user_id={user}").reset_index(drop=True)
        ok = len(frame) == len(ten) and all((frame[c].to_numpy() == ten[c].to_numpy()).all() for c in COLS) and \
            (pd.factorize(frame["card_id"])[0] == pd.factorize(ten["card_id"])[0]).all()
        if not ok:
            return user, False, len(ten), len(frame)
        by_id = pd.DataFrame({"id": r["id"], "ivl": r["interval"], "last": r["last_interval"],
                              "type": r["review_kind"]}).drop_duplicates("id").set_index("id")
        row = by_id.loc[ids]
        cid = frame["card_id"].to_numpy()
        # manual rows (ease 0) between the card's previous answer and this one
        man = pd.DataFrame({"cid": r["cid"][~m], "id": r["id"][~m]}).sort_values(["cid", "id"])
        prev = pd.Series(ids).groupby(cid).shift(1).to_numpy()
        after_manual = np.zeros(len(ids), bool)
        if len(man):
            mc, mi = man["cid"].to_numpy(), man["id"].to_numpy()
            key_m = mc.astype(np.float64) * 1e13 + mi  # card-major ordering of manual rows
            o = np.argsort(key_m)
            key_m = key_m[o]
            lo = np.where(np.isnan(prev), -np.inf, cid * 1e13 + np.nan_to_num(prev))
            hi = cid * 1e13 + ids
            after_manual = (np.searchsorted(key_m, hi, "left") - np.searchsorted(key_m, lo, "right")) > 0
            after_manual &= ~np.isnan(prev)
        pd.DataFrame({"review_th": np.arange(1, len(ids) + 1), "rid": ids, "ivl": row["ivl"].to_numpy(),
                      "last_ivl": row["last"].to_numpy(), "rtype": row["type"].to_numpy(),
                      "after_manual": after_manual}).to_parquet(OUT / f"user_id={user}.parquet", index=False)
        return user, True, len(ten), len(frame)
    except Exception as e:  # noqa: BLE001
        return user, False, -1, repr(e)[:200]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    users = json.load(open(USERS))
    users = [int(u) for u in (users.get("users", users) if isinstance(users, dict) else users)]
    with Pool(WORKERS) as p:
        res = p.map(one, users)
    bad = [r for r in res if not r[1]]
    json.dump({"users": len(res), "aligned": len(res) - len(bad), "not_aligned": bad}, open(OUT / "alignment.json", "w"),
              indent=1)
    print(f"aligned {len(res) - len(bad)} / {len(res)}; not aligned: {bad[:10]}")
