#!/usr/bin/env python
"""EX08 GPU smoke checks (design section 2 G0 and section 6 G1).
  init    write the AF / AT starting checkpoints (the rebuilt base + the adapter at its init: fc2 = 0)
  g0      the rebuilt base's rows vs SM195's committed th-ctl rows (REF and F6) on the smoke users
  g1      AF / AT at init vs the base's rows (same tree, same users), both formats
Tolerances (SM195): REF 3e-6 per user and 1.5e-6 on the mean; F6 3e-4 per user and 1e-4 on the mean (benchmark
LogLoss, curve and instant).
usage: ex08_gcheck.py init --base B --out-dir D | g0 --ours R... --committed C --users U --out J | g1 --base-rows R... --arm-rows R... --users U --out J
"""
import argparse
import json
import sys
from pathlib import Path

REF, F6 = "w8+s8hx8", "w8+lr2.16.4q6x8"
TOL = {REF: (3e-6, 1.5e-6), F6: (3e-4, 1e-4)}
HEADS = {"instant": "instant", "curve": "ahead"}


def rows(paths):
    out = {}
    for p in paths:
        for line in Path(p).read_text().splitlines():
            r = json.loads(line)
            if "benchmark" in r:
                tag, var = r["label"].split("@")[0].split("/", 1)
                out[(tag, var, r["user_id"])] = r
    return out


def cmp(a, b, tag_a, tag_b, users):
    res = {}
    for var in (REF, F6):
        per, diffs = {}, []
        for u in users:
            ra, rb = a.get((tag_a, var, u)), b.get((tag_b, var, u))
            if ra is None or rb is None:
                per[u] = "missing"; continue
            d = {h: abs(ra["benchmark"][k]["LogLoss"] - rb["benchmark"][k]["LogLoss"]) for h, k in HEADS.items()}
            d["sizes_equal"] = all(ra["benchmark"][k]["size"] == rb["benchmark"][k]["size"] for k in HEADS.values())
            per[u] = d; diffs.append(d)
        tu, tm = TOL[var]
        ok = len(diffs) == len(users) and all(x["sizes_equal"] for x in diffs) and all(
            max(x[h] for x in diffs) <= tu and sum(x[h] for x in diffs) / len(diffs) <= tm for h in HEADS)
        res[var] = {"per_user": per, "pass": ok, "tolerance_user_mean": [tu, tm]}
    res["pass"] = all(res[v]["pass"] for v in (REF, F6))
    return res


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("init"); p.add_argument("--base", required=True); p.add_argument("--out-dir", required=True)
    p.add_argument("--run", required=True)
    p = sub.add_parser("g0"); p.add_argument("--ours", nargs="+", required=True); p.add_argument("--committed", required=True)
    p.add_argument("--users", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("g1"); p.add_argument("--base-rows", nargs="+", required=True)
    p.add_argument("--arm-rows", nargs="+", required=True); p.add_argument("--users", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cmd == "init":
        sys.path.insert(0, a.run)
        import hashlib
        import torch
        from expertium import variants
        sd = torch.load(a.base, map_location="cpu", weights_only=True)
        info = {}
        for arch, tag in (("w64-ex08f", "af"), ("w64-ex08t", "at")):
            m = variants.build(arch)
            missing, unexpected = m.load_state_dict(sd, strict=False)
            assert not unexpected and missing and all(k.startswith("ex08_adapter.") for k in missing)
            path = Path(a.out_dir) / f"{tag}-init.pth"
            torch.save({k: v.detach().cpu() for k, v in m.state_dict().items()}, path)
            info[tag] = {"arch": arch, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "fc2_absmax": float(m.ex08_adapter.fc2.weight.abs().max())}
        print(json.dumps(info, indent=1)); return
    users = [int(u) for u in a.users.split(",")]
    if a.cmd == "g0":
        res = cmp(rows(a.ours), rows([a.committed]), "base", "th-ctl", users)
        res["check"] = "G0: rebuilt SM195 th-ctl reproduces the committed SM195 th-ctl rows"
    else:
        base = rows(a.base_rows)
        arms = rows(a.arm_rows)
        res = {arm: cmp(arms, base, arm, "base", users) for arm in ("af", "at")}
        res["pass"] = all(res[x]["pass"] for x in ("af", "at"))
        res["check"] = "G1: AF / AT at init give the base's rows"
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"pass": res["pass"]}))
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
