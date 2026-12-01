"""local-setup: compare per-user scorer rows from this machine with rows recorded upstream (AGENT.md evaluation tolerance).

Per user and label: identical label counts and benchmark sizes; |delta| <= 1e-5 on the four R01 losses and on benchmark LogLoss,
RMSE(bins) and RMSE of both heads (ahead = curve, instant); |delta| <= 1e-4 on AUC. Also reports wall time per user.
usage: python scripts/local_compare_rows.py --ours rows.jsonl --recorded rows.jsonl --label <label> [--json out.json]
"""
import argparse
import json

LOSS = ("curve_log_loss", "curve_raw_log_loss", "instant_log_loss", "instant_rating_cross_entropy")
COUNTS = ("curve_labels", "instant_labels", "reviews")
BENCH = (("LogLoss", 1e-5), ("RMSE(bins)", 1e-5), ("RMSE", 1e-5), ("AUC", 1e-4))


def load(path, label):
    out = {}
    for line in open(path):
        row = json.loads(line)
        if row.get("label") == label and "curve_log_loss" in row:
            out[row["user_id"]] = row
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ours", required=True); p.add_argument("--recorded", required=True); p.add_argument("--label", required=True)
    p.add_argument("--json")
    a = p.parse_args()
    ours, rec = load(a.ours, a.label), load(a.recorded, a.label)
    users = sorted(ours)
    report, fails, worst = [], [], {}
    for u in users:
        o, r = ours[u], rec.get(u)
        if r is None:
            fails.append(f"user {u}: no recorded row"); continue
        entry = {"user_id": u, "reviews": o.get("reviews"), "ours_seconds": round(o.get("prepare_seconds", 0) + o.get("model_seconds", 0), 3),
                 "recorded_seconds": round(r.get("prepare_seconds", 0) + r.get("model_seconds", 0), 3), "deltas": {}}
        for k in COUNTS:
            if o.get(k) != r.get(k):
                fails.append(f"user {u}: {k} {o.get(k)} != {r.get(k)}")
        for k in LOSS:
            d = o[k] - r[k]; entry["deltas"][k] = d; worst[k] = max(worst.get(k, 0), abs(d))
            if abs(d) > 1e-5: fails.append(f"user {u}: {k} delta {d:.3g}")
        for head in ("ahead", "instant"):
            ob, rb = o["benchmark"][head], r["benchmark"][head]
            if ob.get("size") != rb.get("size"):
                fails.append(f"user {u}: benchmark {head} size {ob.get('size')} != {rb.get('size')}")
            for k, tol in BENCH:
                d = ob[k] - rb[k]; key = f"{head}.{k}"; entry["deltas"][key] = d; worst[key] = max(worst.get(key, 0), abs(d))
                if abs(d) > tol: fails.append(f"user {u}: {key} delta {d:.3g} (tol {tol})")
        report.append(entry)
    print(f"label {a.label}: {len(users)} users compared")
    print(f"{'user':>6} {'reviews':>8} {'ours s':>8} {'rec s':>8}  max|d| loss   max|d| bench(no AUC)  |d| AUC curve/inst")
    for e in report:
        d = e["deltas"]
        ml = max(abs(d[k]) for k in LOSS); mb = max(abs(v) for k, v in d.items() if "." in k and not k.endswith("AUC"))
        print(f"{e['user_id']:>6} {e['reviews']:>8} {e['ours_seconds']:>8} {e['recorded_seconds']:>8}  {ml:.2e}      {mb:.2e}          "
              f"{abs(d['ahead.AUC']):.1e}/{abs(d['instant.AUC']):.1e}")
    print("worst |delta|:", {k: f"{v:.2e}" for k, v in worst.items()})
    verdict = "PASS" if not fails and users else "FAIL"
    print(verdict, *fails[:20], sep="\n  ")
    if a.json:
        json.dump({"label": a.label, "users": users, "verdict": verdict, "failures": fails, "worst_abs_delta": worst, "per_user": report},
                  open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
