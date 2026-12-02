"""EX04: evaluate the proof runs (checks/proofs/) and write checks/proofs/summary.json."""
import json, math
from pathlib import Path
O = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex04/artifacts/ex/ex04/checks/proofs")
STOCK_ROWS = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex03/artifacts/ex/ex03/checks/score-proofs/rows-stock.jsonl")
L = lambda n: json.loads((O / n).read_text())
res = {}
stock, off = L("p1-stock.json"), L("p1-off.json")
keys = ("user", "offset", "reviews", "loss_hex", "start_sha256", "grad_sha256", "params_with_grad")
eq = [all(a[k] == b[k] for k in keys) for a, b in zip(stock["steps"], off["steps"])]
res["P1 training path: flag off = stock (loss, input, every gradient bitwise)"] = {
    "updates": len(eq), "pass": len(eq) == len(stock["steps"]) == len(off["steps"]) > 0 and all(eq)}
META = {"checkpoint", "model_seconds", "parameters", "prepare_seconds", "provenance_commit", "provenance_dirty", "scorer", "weight_bytes"}
rows = lambda p: {r["user_id"]: r for r in map(json.loads, open(p)) if "user_id" in r}
a, b = rows(STOCK_ROWS), rows(O / "rows-off.jsonl")
diff = sorted({k for u in a for k in set(a[u]) | set(b.get(u, {})) if k not in META and a[u].get(k) != b.get(u, {}).get(k)})
res["P1 scoring path: EX04 tree, variables unset = stock scorer rows (8 check users)"] = {
    "users": len(b), "differing_fields": diff, "pass": sorted(a) == sorted(b) and not diff}
h0, h1 = L("p23-hook-s0.json"), L("p23-hook-s1.json")
rel = [abs(s["loss"] - s["recomputed_binary_ll"]) / s["recomputed_binary_ll"] for s in h0["steps"]]
res["P2 objective: loss = recomputed hard-label binary instant LogLoss (rel <= 1e-6), every update"] = {
    "updates": len(rel), "max_rel_difference": max(rel), "pass": max(rel) <= 1e-6 and len(rel) > 0}
same = [(x["loss_hex"], x["grad_sha256"]) == (y["loss_hex"], y["grad_sha256"]) for x, y in zip(h0["steps"], h1["steps"])]
ev = L("p3-eval-s1.json")
same_eval = [(x["loss_hex"], x["grad_sha256"]) == (y["loss_hex"], y["grad_sha256"]) for x, y in zip(h1["steps"], ev["steps"])]
t0, t1 = L("p3-train-s0.json"), L("p3-train-s1.json")
res["P3 dropout off: runner hook, seed offsets 0 vs 1 bitwise equal (loss, gate gradients), every update"] = {
    "updates": len(same), "pass": all(same) and len(same) > 0,
    "training_flag_after_loss": sorted({s["training_flag_after_loss"] for s in h0["steps"] + h1["steps"]})}
res["P3 hooked forward = explicit eval-mode forward, bitwise"] = {"pass": all(same_eval) and len(same_eval) > 0}
res["P3 sensitivity: train mode (dropout on), seed offsets 0 vs 1 differ at the first update"] = {
    "pass": t0["steps"][0]["loss_hex"] != t1["steps"][0]["loss_hex"]}
g = h0["steps"][0]["gate_grads"]["ex03_gate_c"]
res["P4 gate gradients at step 0 finite and non-zero for all 5 streams"] = {
    "dL/dc_s": g, "pass": all(v is not None and math.isfinite(v) and v != 0 for v in g)}
ps = L("p4-per-step.json")["steps"][0]["per_layer_step_abs_grad"]
res["P4 every (stream, layer) step's gate value gets a non-zero gradient (eager)"] = {
    "steps": len(ps), "per_step": [[x["stream"], x["layer"], x["abs_grad_a"]] for x in ps],
    "pass": len(ps) == 13 and all(x["abs_grad_a"] > 0 for x in ps)}
res["ALL PASS"] = all(v["pass"] for v in res.values())
(O / "summary.json").write_text(json.dumps(res, indent=1) + "\n")
print(json.dumps({k: v["pass"] for k, v in res.items() if isinstance(v, dict)}, indent=1), "ALL PASS" if res["ALL PASS"] else "FAILED")
