"""EX03 review: scratch copies of the selected runs that resume from their users-00900 snapshot with the real trainer,
to test whether the trainer reproduces its own logged losses (updates 2419-2570: non-zero gates, carried state).
The original folders are not touched. usage: python ex03_resume_setup.py"""
import json, shutil
from pathlib import Path
SM = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex03-run/artifacts/small-model"); TRACK = "E89-F65e-F77a"
for arm, src in (("g1", "ex03-g1-lr0.0003-lam0.001"), ("g2", "ex03-g2-lr0.0003-lam0.001")):
    dst = SM / f"ex03-review-resume-{arm}"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "expertium" / TRACK / "snapshots").mkdir(parents=True)
    for f in ("decay.json", "label-windows.json", "protocol.untrimmed.json"):
        shutil.copy(SM / src / f, dst / f)
    p = json.loads((SM / src / "protocol.json").read_text())
    p["full_run"]["control_dir"] = f"artifacts/small-model/{dst.name}/control"
    (dst / "protocol.json").write_text(json.dumps(p, indent=1) + "\n")
    lw = json.loads((dst / "label-windows.json").read_text()); lw["decay"] = f"artifacts/small-model/{dst.name}"
    (dst / "label-windows.json").write_text(json.dumps(lw, indent=1) + "\n")
    snap = SM / src / "expertium" / TRACK / "snapshots" / "users-00900"
    shutil.copytree(snap, dst / "expertium" / TRACK / "snapshots" / "users-00900")
    meta = json.loads((snap / "snapshot.json").read_text())
    meta["folder"] = f"artifacts/small-model/{dst.name}/expertium/{TRACK}/snapshots/users-00900"
    (dst / "expertium" / TRACK / "snapshots" / "latest.json").write_text(json.dumps(meta, indent=1) + "\n")
    (dst / "expertium" / TRACK / "result.json").write_text(json.dumps({"status": "interrupted (EX03 review resume test)"}) + "\n")
    print(dst.name, "from", snap, "updates", meta["updates"])
