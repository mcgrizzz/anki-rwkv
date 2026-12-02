"""EX03 (opt-in EX03_GATE_DUMP=1 with --dump): per benchmark review, the gate value a_s(x_l) of every interleaved layer
step at the review's query row, for the reported gate distributions (multiplier 1 + a). Applied after all training."""
from pathlib import Path

R = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex03-run")
p = R / "expertium/model/variant_model.py"; s = p.read_text()
anchor = "def ex03_gate(model, i: int, x_in: torch.Tensor, x_out: torch.Tensor) -> torch.Tensor:\n"
assert s.count(anchor) == 1
s = s.replace(anchor, """# EX03 (opt-in EX03_GATE_DUMP=1, scorer only): (stream, layer, gate value per canonical row) of every layer step of
# the last forward; read and cleared by scripts/heldout_fast_metrics.ex03_collect_gates. Unset: never written.
EX03_GATE_TRACE: list = []


""" + anchor)
old = """        for i, layer in self.layer_steps:
            # Scripted ModuleLists have no Python indexing; children are named by position.
            block = getattr(getattr(self.rwkv_modules, str(i)).blocks, str(layer))
"""
new = """        ex03_trace = bool(self.ex03_mode) and os.environ.get("EX03_GATE_DUMP") == "1"
        if ex03_trace:
            EX03_GATE_TRACE.clear()
        for i, layer in self.layer_steps:
            # Scripted ModuleLists have no Python indexing; children are named by position.
            block = getattr(getattr(self.rwkv_modules, str(i)).blocks, str(layer))
            if ex03_trace:   # EX03 dump: a_s for every canonical row at this step (the gathered rows are these rows)
                a_rows = self.ex03_gate_c[i].float() * torch.ones(x.size(0), device=x.device)
                if self.ex03_mode == "G2":
                    a_rows = a_rows + torch.matmul(x.float(), self.ex03_gate_w[i])
                EX03_GATE_TRACE.append((int(i), int(layer), a_rows.detach().float().cpu()))
"""
assert s.count(old) == 1; s = s.replace(old, new)
p.write_text(s)

q = R / "scripts/heldout_fast_metrics.py"; t = q.read_text()
old = """        if os.environ.get("EX01_DUMP_CURVE") == "1":  # EX01 (opt-in): curve head inputs per ahead review
            predictions.curve = ex01_collect_curve(stats, model)
"""
new = old + """        if os.environ.get("EX03_GATE_DUMP") == "1":  # EX03 (opt-in): gate values at the query rows
            predictions.ex03_gates = ex03_collect_gates(stats)
"""
assert t.count(old) == 1; t = t.replace(old, new)
anchor = "def evaluate_with_arrays(model, batches):\n"
t = t.replace(anchor, '''def ex03_collect_gates(stats):
    """EX03: per labelled query row's review_th, the gate value of every layer step (variant_model.EX03_GATE_TRACE)."""
    from expertium.model import variant_model
    trace = list(variant_model.EX03_GATE_TRACE)
    variant_model.EX03_GATE_TRACE.clear()
    if not trace:
        raise RuntimeError("EX03_GATE_DUMP=1 but no gate trace (EX03_GATES unset?)")
    is_query = stats.is_query.bool().reshape(-1).cpu().numpy()
    has_label = stats.has_label.bool().reshape(-1).cpu().numpy()
    review_th = stats.label_review_th.reshape(-1).cpu().numpy()
    rows = np.flatnonzero(is_query & has_label)
    values = np.stack([a.numpy()[rows] for _, _, a in trace], axis=1)
    keys, values = _last_by_key(review_th[rows].astype(np.int64), values)
    return keys, values, [[i, layer] for i, layer, _ in trace]


''' + anchor, 1)
q.write_text(t)

r = R / "scripts/small_model_heldout.py"; u = r.read_text()
old = """            if args.dump and os.environ.get("EX01_DUMP_CURVE") == "1":   # EX01 (opt-in): curve head inputs
"""
new = """            if args.dump and os.environ.get("EX03_GATE_DUMP") == "1":   # EX03 (opt-in): gate values per benchmark review
                import numpy as np
                gkeys, gvals, gsteps = predictions.ex03_gates
                gset = set(gkeys.tolist())
                ths = np.array([th for th in labels[0] if th in gset], dtype=np.int64)
                pos = np.searchsorted(gkeys, ths)
                (ROOT / args.dump).mkdir(parents=True, exist_ok=True)
                np.savez(ROOT / args.dump / f"{user}_{label.replace('/', '_')}_gates.npz", review_th=ths,
                         a=gvals[pos].astype(np.float32), steps=np.array(gsteps, dtype=np.int64))
""" + old
assert u.count(old) == 1; u = u.replace(old, new)
r.write_text(u)
print("patched")
