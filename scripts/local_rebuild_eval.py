"""local-setup: rebuild, on a machine without the owner's full-run folder, the pieces the held-out scorer reads.

The scorer (scripts/small_model_heldout.py via scripts/compress_common.py) reads artifacts/full-run/run-8k-20261013/run.json
(dataset_path, review_counts, user lists) and that run's benchmark label DB (label-db/). Neither is committed. This script:

  run-json   writes a minimal run.json from the committed artifacts/accuracy/tiers.json user lists and per-user review counts
             read from the Parquet footers (the rule of run_full_training.review_counts), and checks every tier's review
             totals against tiers.json exactly. It is not the owner's file byte for byte (no created_utc, options, epochs).
  check-pool checks that scripts/eval_pools.pool_users(732) of a scorer tree equals the committed eval-users-732 list.
  labels     builds label-db entries for the given users with the scorer tree's rwkv/find_equalize_test_reviews.py and the
             full run's label settings (FSRS-6, short-term, seconds).

CPU only. Usage (from the main checkout, main venv):
  python scripts/local_rebuild_eval.py run-json
  python scripts/local_rebuild_eval.py check-pool --tree ../wt/scorer-b081a802 --expect <eval-users-732.json>
  python scripts/local_rebuild_eval.py labels --tree ../wt/scorer-b081a802 --users-file <json with "users"> [--processes 16]
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts" / "full-run" / "run-8k-20261013"
TIERS = ROOT / "artifacts" / "accuracy" / "tiers.json"
DATASET = "data/anki-revlogs-10k"
REVISION = "75299740cff05894ef42d7ad990666691efdd2da"


def review_counts(base):
    import pyarrow.parquet as pq
    return {user: pq.ParquetFile(base / "revlogs" / f"user_id={user}" / "data.parquet").metadata.num_rows
            for user in range(1, 10001)}


def run_json(args):
    tiers = json.loads(TIERS.read_text())
    if tiers["dataset_revision"] != REVISION:
        sys.exit(f"tiers.json revision {tiers['dataset_revision']} != {REVISION}")
    counts = review_counts(ROOT / DATASET)
    t = tiers["tiers"]
    problems = []
    for name, tier in t.items():
        for users_key, total_key in (("train_users", "train_reviews"), ("eval_users", "eval_reviews")):
            got = sum(counts[u] for u in tier[users_key])
            if got != tier[total_key]:
                problems.append(f"{name}.{total_key}: {got} != {tier[total_key]}")
            print(f"{name}.{total_key}: {got:,} (tiers.json {tier[total_key]:,}) {'OK' if got == tier[total_key] else 'MISMATCH'}")
    final = t["final"]
    validation = sorted(t["gate"]["eval_users"])
    if sorted(final["eval_users"]) != validation:
        problems.append("final and gate eval users differ")
    unseen = sum(1 for u in validation if u < tiers["fork_seen_from_user"])
    print(f"validation users {len(validation)}, fork-unseen {unseen} (tiers.json {t['gate']['eval_users_fork_unseen']})")
    if unseen != t["gate"]["eval_users_fork_unseen"]:
        problems.append("fork-unseen count")
    every = set(final["train_users"]) | set(validation) | set(final["final_test_users"])
    print(f"users in split {len(every)}; overlaps: {len(final['train_users']) + len(validation) + len(final['final_test_users']) - len(every)}")
    if problems:
        sys.exit("NOT written: " + "; ".join(problems))
    RUN.mkdir(parents=True, exist_ok=True)
    out = {"reconstructed": "local_rebuild_eval.py from artifacts/accuracy/tiers.json (user lists) and Parquet footer counts; "
                            "not the owner's run.json (split_sha256 of the original: " + tiers["split_sha256"] + ")",
           "dataset_path": DATASET, "dataset_revision": REVISION,
           "train_users": sorted(final["train_users"]), "validation_users": validation,
           "final_test_users": sorted(final["final_test_users"]), "preserved_final_test_users": [],
           "review_counts": {str(u): c for u, c in counts.items()}}
    (RUN / "run.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {RUN / 'run.json'}")


def check_pool(args):
    tree = Path(args.tree).resolve()
    sys.path.insert(0, str(tree))
    os.environ.setdefault("RWKV_SPLIT_JSON", str(RUN / "run.json"))
    from scripts.eval_pools import pool_users
    got = sorted(pool_users(732))
    expect = json.loads(Path(args.expect).read_text())
    expect = sorted(expect["users"] if isinstance(expect, dict) else expect)
    print(f"pool 732: {len(got)} users; expected file: {len(expect)}; equal: {got == expect}")
    if got != expect:
        print("only in pool:", sorted(set(got) - set(expect))[:20], "only in file:", sorted(set(expect) - set(got))[:20])
        sys.exit(1)


def _label_worker(item):
    toml, tree, user = item
    sys.path.insert(0, tree)
    sys.argv = [sys.argv[0], "--config", toml]
    from rwkv import find_equalize_test_reviews as labels
    labels.process(user)
    return user


def labels(args):
    from multiprocessing import Pool
    tree = str(Path(args.tree).resolve())
    data = json.loads(Path(args.users_file).read_text())
    users = sorted(data["users"] if isinstance(data, dict) else data)
    RUN.mkdir(parents=True, exist_ok=True)
    toml = RUN / "labels.toml"
    toml.write_text(f'DATA_PATH = "{(ROOT / DATASET).as_posix()}"\nLABEL_FILTER_LMDB_PATH = "{(RUN / "label-db").as_posix()}"\n'
                    'LABEL_FILTER_LMDB_SIZE = 10_000_000_000\nALGO = "FSRS-6"\nSHORT = true\nSECS = true\n'
                    'USER_START = 1\nUSER_END = 10000\nPROCESSES = 8\n', encoding="utf-8")
    with Pool(args.processes) as pool:
        for done, _ in enumerate(pool.imap_unordered(_label_worker, [(str(toml), tree, u) for u in users], chunksize=2), 1):
            if done % 50 == 0 or done == len(users):
                print(f"[labels] {done}/{len(users)} users", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("run-json")
    p = sub.add_parser("check-pool"); p.add_argument("--tree", required=True); p.add_argument("--expect", required=True)
    p = sub.add_parser("labels"); p.add_argument("--tree", required=True); p.add_argument("--users-file", required=True)
    p.add_argument("--processes", type=int, default=16)
    args = parser.parse_args()
    {"run-json": run_json, "check-pool": check_pool, "labels": labels}[args.cmd](args)
