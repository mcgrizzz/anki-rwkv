"""EX03: benchmark label entries (rwkv/find_equalize_test_reviews.py, the scorer tree's builder) for the 100 internal
validation users, in a separate LMDB read by the scorer through HELDOUT_EXTRA_LABEL_DB (the run's label DB untouched).
usage: ex03_val_labels.py --tree T --users F --db DIR [--processes 16]"""
import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

DATA = "/mnt/bulk/ML/anki-rwkv-work/anki-rwkv/data/anki-revlogs-10k"


def worker(item):
    toml, tree, user = item
    sys.path.insert(0, tree)
    sys.argv = [sys.argv[0], "--config", toml]
    from rwkv import find_equalize_test_reviews as labels
    labels.process(user)
    return user


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True); ap.add_argument("--users", required=True); ap.add_argument("--db", required=True)
    ap.add_argument("--processes", type=int, default=16)
    a = ap.parse_args()
    db = Path(a.db); db.mkdir(parents=True, exist_ok=True)
    toml = db.parent / (db.name + ".toml")
    toml.write_text(f'DATA_PATH = "{DATA}"\nLABEL_FILTER_LMDB_PATH = "{db.as_posix()}"\n'
                    'LABEL_FILTER_LMDB_SIZE = 10_000_000_000\nALGO = "FSRS-6"\nSHORT = true\nSECS = true\n'
                    'USER_START = 1\nUSER_END = 10000\nPROCESSES = 8\n', encoding="utf-8")
    users = sorted(json.loads(Path(a.users).read_text())["users"])
    tree = str(Path(a.tree).resolve())
    with Pool(a.processes) as pool:
        for done, _ in enumerate(pool.imap_unordered(worker, [(str(toml), tree, u) for u in users], chunksize=2), 1):
            if done % 20 == 0 or done == len(users):
                print(f"[labels] {done}/{len(users)} users", flush=True)


if __name__ == "__main__":
    main()
