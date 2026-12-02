"""EX03 training-path proofs: compare the proof runs (checks/proofs/*.json) and write checks/proofs/summary.json."""
import json, math
from pathlib import Path
O = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex03/artifacts/ex/ex03/checks/proofs")
L = lambda n: json.loads((O / n).read_text())
stock, off = L("p1-stock.json"), L("p1-off.json")
keys = ("user", "offset", "reviews", "loss_hex", "start_sha256", "grad_sha256", "params_with_grad")
p1 = [all(a[k] == b[k] for k in keys) for a, b in zip(stock["steps"], off["steps"])]
res = {"P1 flag off = stock (loss, input, every gradient bitwise, 3 real updates x 2 users)":
       {"updates": len(p1), "pass": len(p1) == len(stock["steps"]) == len(off["steps"]) and all(p1)}}
first = {}
for s in stock["steps"]:
    first.setdefault(s["user"], s)
for arm in ("G1", "G2"):
    g = L(f"p2-{arm}.json")
    gf = {}
    for s in g["steps"]:
        gf.setdefault(s["user"], s)
    s0, g0 = stock["steps"][0], g["steps"][0]   # only the very first update: later ones follow different parameter updates
    eq = (s0["user"], s0["offset"], s0["loss_hex"], s0["start_sha256"]) == (g0["user"], g0["offset"], g0["loss_hex"], g0["start_sha256"])
    grads = [s["gate_grads"]["ex03_gate_c"] for s in g["steps"]]
    step0 = [gf[u]["gate_grads"] for u in first]
    nonzero = all(all(v != 0.0 and math.isfinite(v) for v in d["ex03_gate_c"]) for d in step0)
    if arm == "G2":
        nonzero = nonzero and all(any(v != 0.0 for v in d["ex03_gate_w"]) and all(math.isfinite(v) for v in d["ex03_gate_w"]) for d in step0)
    res[f"P2 {arm} gates at zero: the first update loss and input = stock, bitwise"] = {"pass": eq}
    res[f"P3 {arm} gate gradients at step 0 finite and non-zero for every stream"] = {
        "pass": nonzero and all(s["gate_grads_finite"] for s in g["steps"]),
        "dL/dc_s at step 0 (first user)": step0[0]["ex03_gate_c"],
        "trainable parameters with grad": g["steps"][0]["params_with_grad"], "weights finite": all(s["weights_finite"] for s in g["steps"])}
    t = L(f"p3-{arm}.json")
    per = t["steps"][0]["per_layer_step_abs_grad"]
    want = [tuple(x) for x in t["steps"][0]["layer_steps"]]
    got = [(r["stream"], r["layer"]) for r in per]
    res[f"P3 {arm} every (stream, layer) step's gate value gets a non-zero gradient (eager, first update)"] = {
        "pass": got == want and all(r["abs_grad_a"] > 0 for r in per), "steps": len(per),
        "per_step": [[r["stream"], r["layer"], r["abs_grad_a"]] for r in per]}
res["ALL PASS"] = all(v["pass"] for v in res.values() if isinstance(v, dict))
(O / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: (v["pass"] if isinstance(v, dict) else v) for k, v in res.items()}, indent=1))
print("G1 per-step:", res["P3 G1 every (stream, layer) step's gate value gets a non-zero gradient (eager, first update)"]["per_step"])
