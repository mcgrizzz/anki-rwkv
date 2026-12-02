"""EX04: apply EX03's recorded unlabelled-tail trim (user 5599: 32,782 -> 32,768 reviews; EX03 decay.json
"trimmed_unlabelled_tails", from the trainer's replay-based label check) to every EX04 folder, so the training data
are EX03's exactly (67,310,673 reviews, as the design states). Undoes a first attempt with scripts/sm72_label_windows.py
--trim, whose label rule (SM72's leak-free recipe) trimmed 5 further users whose tails EX03 trained with labels.
Every protocol row is checked against EX03's trimmed protocol.
usage: python ex04_trim.py"""
import json
from pathlib import Path
SM = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex04-run/artifacts/small-model")
EX03 = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex03-run/artifacts/small-model/ex03-g1-lr0.0003-lam0.001")
ref_rows = json.loads((EX03 / "protocol.json").read_text())["rows"]
ref_trims = json.loads((EX03 / "decay.json").read_text())["trimmed_unlabelled_tails"]
assert ref_trims == [{"user_id": 5599, "from": 32782, "to": 32768, "dropped_reviews": 14}], ref_trims
for f in sorted(SM.glob("ex04-g1-lr*-lam*")):
    un = f / "protocol.untrimmed.json"
    p = json.loads((un if un.exists() else f / "protocol.json").read_text())
    for r in p["rows"]:
        if r["user_id"] == 5599:
            assert r["train_range"] == [0, 32782]; r["train_range"] = [0, 32768]
    assert [(r["user_id"], r["train_range"]) for r in p["rows"]] == [(r["user_id"], r["train_range"]) for r in ref_rows], f
    (f / "protocol.json").write_text(json.dumps(p, indent=1) + "\n")
    d = json.loads((f / "decay.json").read_text())
    if "label_windows" in d:
        d["label_windows_first_attempt_undone"] = dict(d.pop("label_windows"), note="sm72_label_windows.py --trim, undone: its label rule trimmed 5 users EX03 trained with labels")
    d["trimmed_unlabelled_tails"] = ref_trims
    d["trimmed_unlabelled_tails_source"] = "EX03 (ex03-run ex03-g1-lr0.0003-lam0.001/decay.json): the trainer's replay-based label check"
    d["training_reviews_after_trims"] = sum(r["train_range"][1] - r["train_range"][0] for r in p["rows"])
    assert d["training_reviews_after_trims"] == 67310673
    (f / "decay.json").write_text(json.dumps(d, indent=1) + "\n")
    if (f / "label-windows-sm72.json").exists():
        (f / "label-windows-sm72.json").rename(f / "label-windows-sm72.undone.json")
    print(f.name, d["training_reviews_after_trims"])
