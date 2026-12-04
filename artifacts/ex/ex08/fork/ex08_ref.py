#!/usr/bin/env python
"""EX08 fork parity, the independent NumPy reference (test-only).

The package's one-review NumPy reference (artifacts/models/sm92/reference/small_model_recurrent.py, w64, any input
width) extended with the EX08 adapter: x after the tap layer steps, delta = fc2(relu(fc1(concat layer_norm_noaffine)))
added to prehead_norm(x) for the curve head only. Taps from fc1's width: 64 -> the last step; 320 -> the last step of
each stream (card, deck, note, preset, user).

  fixture  --trunk W [--adapter A] --spec architecture.json --vectors <key>-vectors.json.gz [--fork vectors.json]
           reference outputs on the fixture's rows; with --fork, max |diff| vs the fork's rwkv_ex08_vectors dump;
           without an adapter also vs the fixture's published fp32 outputs (sanity of this reference)
  torch    --master M --spec architecture.json --user U --max-reviews N --run TREE
           the training model (VariantSrsRWKV, fp32, eval, CPU) on the user's trainer batch vs this reference fed the
           same rows (canonical row order, entity ids from the batch's gathers, skip flags), curve parameters and
           p_curve at the curve-labelled rows' label times
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

REF = Path("/mnt/bulk/ML/anki-rwkv-work/wt/ex08-run/artifacts/models/sm92/reference")
sys.path.insert(0, str(REF))
from small_model_recurrent import RecurrentModel, _sigmoid  # noqa: E402
from weights_io import read_weights  # noqa: E402

STREAMS = ("card_id", "deck_id", "note_id", "preset_id", "user_id")


class Ex08Model(RecurrentModel):
    def __init__(self, weights, spec, adapter=None):
        super().__init__(weights, spec)
        self.adapter = None
        if adapter:
            self.adapter = {k.split("ex08_adapter.")[1]: np.asarray(v, np.float32) for k, v in adapter.items()}
            steps = spec["layer_steps"]
            width = self.adapter["fc1.weight"].shape[1]
            if width == self.d:
                self.taps = [len(steps) - 1]
            else:
                self.taps = [max(k for k, (i, _) in enumerate(steps) if i == s) for s in range(len(spec["streams"]))]
            assert len(self.taps) * self.d == width

    def delta(self, snaps):
        z = []
        for x in snaps:
            m = x.mean(); v = ((x - m) ** 2).mean()
            z.append((x - m) / np.sqrt(v + np.float32(1e-5)))
        z = np.concatenate(z).astype(np.float32)
        h = np.maximum(z @ self.adapter["fc1.weight"].T + self.adapter["fc1.bias"], 0)
        return h @ self.adapter["fc2.weight"].T + self.adapter["fc2.bias"]

    def step(self, features, ids, skip, store):
        """RecurrentModel.step (verbatim) + the adapter's taps and delta."""
        spec = self.spec
        f = np.array(features, dtype=np.float32)
        for index in spec["zero_features"]:
            f[index] = 0.0
        x = self.linear(f, "features2card.0")
        x = x * _sigmoid(x)
        x = self.layer_norm(x, "features2card.2")
        x = self.linear(x, "features2card.3")
        x = x * _sigmoid(x)
        streams = spec["streams"]
        v0 = [None] * len(streams)
        pending, snaps = [], {}
        for k, (i, layer) in enumerate(spec["layer_steps"]):
            s = streams[i]
            entity = ids[s["name"]]
            old = store[i].get(entity, {}).get(layer)
            p = f"rwkv_modules.{i}.blocks.{layer}"
            x, v0[i], tstate = self.time_mixer(p + ".time_mixer", layer, s["n_heads"], x, v0[i], old)
            if layer not in s["channel_mixer_stripped_layers"]:
                x, cshift = self.channel_mixer(p + ".channel_mixer", x, None if old is None else old.get("cshift"))
                tstate["cshift"] = cshift
            pending.append((i, entity, layer, tstate))
            if self.adapter is not None and k in self.taps:
                snaps[k] = x.copy()
        if not skip:
            for i, entity, layer, tstate in pending:
                store[i].setdefault(entity, {})[layer] = self._compact(i, tstate)
        x = self.layer_norm(x, "prehead_norm")
        xc = x if self.adapter is None else x + self.delta([snaps[k] for k in self.taps])
        hw = np.maximum(self.linear(xc, "head_w.0"), 0)
        hw = self.linear(self.layer_norm(hw, "head_w.2"), "head_w.4")
        return {
            "w_logits": hw @ self.w["gru_w_weight"].T + self.w["gru_w_bias"],
            "s_raw": hw @ self.w["gru_s_weight"].T + self.w["gru_s_bias"],
            "d_raw": hw @ self.w["gru_d_weight"].T + self.w["gru_d_bias"],
            "p_logits": self.linear(np.maximum(self.linear(x, "head_p.0"), 0), "p_linear"),
        }


def softmax(x):
    e = np.exp(x - x.max()); return e / e.sum()


def build(trunk, spec, adapter):
    return Ex08Model(read_weights(trunk), json.loads(Path(spec).read_text()), read_weights(adapter) if adapter else None)


def cmd_fixture(a):
    m = build(a.trunk, a.spec, a.adapter)
    users = json.load(gzip.open(a.vectors))
    ref = []
    pub = 0.0
    for user in users:
        store = m.new_store()
        for row in user["rows"]:
            ids = dict(zip(STREAMS, row["ids"]))
            h = m.step(row["features"], ids, row["skip"], store)
            p = m.p_curve(h, row["elapsed"])
            p_imm, rating = m.instant(h)
            ref.append({"weights": softmax(h["w_logits"]), "s_raw": h["s_raw"], "d_raw": h["d_raw"], "p_curve": p,
                        "buttons": rating})
            if not a.adapter:   # published fp32: [p_imm, 4 buttons, p_curve(elapsed), sweep...]
                pub = max(pub, float(abs(row["fp32"][5] - p)), float(max(abs(row["fp32"][1 + j] - rating[j]) for j in range(4))))
    out = {"rows": len(ref), "adapter": a.adapter, "taps": getattr(m, "taps", None)}
    if not a.adapter:
        out["reference_vs_published_fp32_max_abs"] = pub   # meaningful for the untrained base trunk only
    if a.fork:
        fork = json.loads(Path(a.fork).read_text())
        assert len(fork["rows"]) == len(ref)
        out["fork_taps"] = fork["adapter_taps"]
        for key in ("p_curve", "weights", "s_raw", "d_raw", "buttons"):
            out[f"fork_vs_reference_max_abs_{key}"] = float(max(np.max(np.abs(np.asarray(f[key], np.float64)
                                                                                - np.asarray(r[key], np.float64)))
                                                                for f, r in zip(fork["rows"], ref)))
    print(json.dumps(out))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


def cmd_torch(a):
    import os
    os.chdir(a.run); sys.path.insert(0, a.run)
    import torch
    from expertium import variants
    from scripts.sm195_train import load_user
    sd = torch.load(a.master, map_location="cpu", weights_only=True)
    arch = {0: "w64", 4: None}.get(sum(k.startswith("ex08_adapter.") for k in sd))
    if arch is None:
        arch = "w64-ex08f" if sd["ex08_adapter.fc1.weight"].shape[1] == 64 else "w64-ex08t"
    model = variants.build(arch)
    model.load_state_dict(sd, strict=True)
    model = model.float().eval()
    _, b, n = load_user((a.user, a.max_reviews, 2025))
    with torch.no_grad():
        out = model.forward_batch_variant(b.start.float(), b.sub_gather, b.sub_gather_lens, b.time_shift_selects,
                                          b.skips, b.num_data)
    _, w, _, _, s_raw, d_raw = [o.reshape(-1, o.shape[-1]).double().numpy() if o.dim() > 1 else o for o in out]
    N = b.start.shape[0] if b.start.dim() == 2 else b.start.shape[1]
    # entity per (stream, canonical row) and skip, from the gathers (as _interleaved_streams re-anchors them)
    cur = torch.arange(N)
    ent = np.full((5, N), -1, np.int64); skip = np.zeros(N, bool)
    for i, splits in enumerate(b.sub_gather):
        parts = []
        for s_i, split in enumerate(splits):
            index = split.long()
            canonical = torch.where(index >= 0, cur.index_select(0, index.clamp(min=0)), torch.full_like(index, -1))
            parts.append(canonical)
            length = b.sub_gather_lens[i][s_i]
            seqs = canonical.view(-1, length).numpy()
            sk = b.skips[i][s_i].view(-1, length).numpy()
            for e, (seq, kseq) in enumerate(zip(seqs, sk)):
                for r_, k_ in zip(seq, kseq):
                    if r_ >= 0:
                        ent[i, r_] = (s_i << 32) + e
                        if i == 0:
                            skip[r_] = bool(k_)
        cur = torch.cat(parts)
    assert (ent >= 0).all()
    spec = json.loads(Path(a.spec).read_text())
    w_ = {k: v.numpy() for k, v in model.state_dict().items()}
    adapter = {k: v for k, v in w_.items() if k.startswith("ex08_adapter.")}
    ref = Ex08Model({k: v for k, v in w_.items() if not k.startswith("ex08_adapter.")}, spec, adapter or None)
    store = ref.new_store()
    feats = b.start.reshape(N, -1).float().numpy()
    lab = b.labels.reshape(N, -1).float().numpy()
    dmax = {"weights": 0.0, "s_raw": 0.0, "d_raw": 0.0, "p_curve": 0.0}
    labelled = 0
    for r_ in range(N):
        h = ref.step(feats[r_], {STREAMS[i]: int(ent[i, r_]) for i in range(5)}, bool(skip[r_]), store)
        dmax["weights"] = max(dmax["weights"], float(np.abs(softmax(h["w_logits"]) - w[r_]).max()))
        dmax["s_raw"] = max(dmax["s_raw"], float(np.abs(h["s_raw"] - s_raw[r_]).max()))
        dmax["d_raw"] = max(dmax["d_raw"], float(np.abs(h["d_raw"] - d_raw[r_]).max()))
        if lab[r_, 4] == 1 and lab[r_, 6] == 0:
            t = max(float(lab[r_, 0]), 1.0)
            pt = 1e-5 + (1 - 2e-5) * float((w[r_] * np.exp(-np.exp(np.clip(d_raw[r_], -25, 25))
                                                            * np.log1p(t / (1e-7 + np.exp(np.clip(s_raw[r_], -25, 25)))))).sum())
            pr = ref.p_curve(h, lab[r_, 0])
            pt = 1 / (1 + np.exp(-(np.log(pt / (1 - pt)) + 1e-5)))
            dmax["p_curve"] = max(dmax["p_curve"], abs(pr - pt)); labelled += 1
    res = {"user": a.user, "rows": int(N), "curve_labelled_rows": labelled, "arch": arch,
           "taps": getattr(ref, "taps", None), "torch_vs_reference_max_abs": dmax}
    print(json.dumps(res))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fixture")
    for k in ("trunk", "spec", "vectors"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--adapter"); p.add_argument("--fork"); p.add_argument("--out")
    p = sub.add_parser("torch")
    for k in ("master", "spec", "run"):
        p.add_argument(f"--{k}", required=True)
    p.add_argument("--user", type=int, required=True); p.add_argument("--max-reviews", type=int, default=2000)
    p.add_argument("--out")
    a = ap.parse_args()
    {"fixture": cmd_fixture, "torch": cmd_torch}[a.cmd](a)


if __name__ == "__main__":
    main()
