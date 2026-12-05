#!/usr/bin/env python
"""Prompt 2 pre-training checks on the real trainer code (run tree wt/p2-run), CPU, eager (RWKV_NO_JIT=1):
the trainer's model class for the fork architecture (expertium.variants.build("fork"), session inputs) loaded with the
widened SM72 start of p2-big-ctl, a batch built as scripts/check_sm11_replay_targets.py does, the arms' distillation
specs from their decay.json, and scripts/expertium_options.CatchUp.loss.

  G0   step-0 forward identical across arms: p_curve, p_imm bitwise equal (control vs 2A vs 2B).
  G1   2A (P2_KD_RATING=0): instant loss == control bitwise, curve losses differ; 2B: instant loss differs.
  G2   alignment: each labelled curve row's replay target == 1 - p4_SM188[Again] of its label_review_th (teacher output,
       float16 bound) and label_review_th is the same card's next review in the revlog; query rows read their own review.
  G3   anneal: alpha at reviews_done 0 / half / all = 0.5 / 0.25 / 0.
  G4   a final-test user inside the epoch (no targets): CatchUp.loss == plain get_loss bitwise.
usage: P2_KD_RATING must be unset when launching; the script builds the 2A model in a subprocess-free way by setting the
env var before constructing that model.  python p2_g0_check.py --tree T --teacher-out DIR --out JSON [--user U]
"""
import argparse
import json
import os
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True); ap.add_argument("--teacher-out", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--user", type=int, default=6154)
    ap.add_argument("--final-user", type=int, required=True)
    a = ap.parse_args()
    os.environ["RWKV_NO_JIT"] = "1"
    os.environ.pop("P2_KD_RATING", None)
    tree = Path(a.tree); sys.path.insert(0, str(tree)); os.chdir(tree)
    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(8)
    from rwkv.data_processing import get_rwkv_data
    from rwkv.prepare_batch import prepare
    from scripts.gpu_batch1 import make_samples
    from expertium import variants
    from scripts import expertium_options as xo
    data = Path(os.environ["GPU_BATCH1_DATA_PATH"])
    folders = {arm: tree / "artifacts/small-model" / f"p2-big-{arm}" for arm in ("ctl", "rb", "rbi")}
    decay = {arm: json.loads((f / "decay.json").read_text()) for arm, f in folders.items()}
    start = torch.load(folders["ctl"] / "start/master.pth", map_location="cpu", weights_only=True)
    res = {}

    def model(kd_rating_env):
        if kd_rating_env is None:
            os.environ.pop("P2_KD_RATING", None)
        else:
            os.environ["P2_KD_RATING"] = kd_rating_env
        m = variants.build("fork")
        m.load_state_dict(start, strict=True)
        os.environ.pop("P2_KD_RATING", None)
        return m.eval()   # eval: dropout off, so passes are comparable

    def batch_for(user, span_max=2048):
        frame = get_rwkv_data(data, user)
        span = min(len(frame), span_max)
        b = prepare(make_samples(frame.iloc[:span], user, 512), seed=2025 + user)
        return b, (user, 0, span, 2025 + user), frame

    def run(arm, m, b, key, reviews_done=0):
        spec = decay[arm]["options"].get("distillation")
        options = {"distillation": spec} if spec else {}
        cu = xo.CatchUp(options, None, [{"train_range": [0, 1]}])
        cu.load_teacher(torch.device("cpu"), torch.float32)
        torch.manual_seed(11)
        with torch.no_grad():
            return cu.loss(m, b, reviews_done, key, b.labels.cpu()), cu

    b, key, frame = batch_for(a.user)
    mc, mb = model(None), model("0")
    s_ctl, _ = run("ctl", mc, b, key); s_rb, cu_rb = run("rb", mb, b, key); s_rbi, cu_rbi = run("rbi", mc, b, key)
    res["G0_forward_identical"] = all(torch.equal(getattr(x, f), getattr(s_ctl, f)) for x in (s_rb, s_rbi) for f in ("p_curve", "p_imm"))
    res["G1"] = {"imm_ctl": float(s_ctl.imm_avg), "imm_rb": float(s_rb.imm_avg), "imm_rbi": float(s_rbi.imm_avg),
                 "ahead_ctl": float(s_ctl.ahead_avg), "ahead_rb": float(s_rb.ahead_avg), "ahead_rbi": float(s_rbi.ahead_avg),
                 "ahead_raw_ctl": float(s_ctl.ahead_raw_avg), "ahead_raw_rb": float(s_rb.ahead_raw_avg),
                 "rb_instant_equals_ctl_bitwise": bool(torch.equal(s_rb.imm_avg, s_ctl.imm_avg)),
                 "rb_curve_differs": bool(not torch.equal(s_rb.ahead_avg, s_ctl.ahead_avg)),
                 "rbi_instant_differs": bool(not torch.equal(s_rbi.imm_avg, s_ctl.imm_avg)),
                 "rbi_curve_equals_rb": bool(torch.equal(s_rbi.ahead_avg, s_rb.ahead_avg))}
    # G2 alignment
    curve, rating = cu_rb.teacher.replay.targets(b, key, b.labels.cpu())
    lab = b.labels.cpu(); th = b.label_review_th.cpu().long()
    is_q, has = lab[:, :, 6].bool(), lab[:, :, 4].bool()
    t = np.load(Path(a.teacher_out) / f"{a.user}.npz")
    p_imm = dict(zip(t["q_th"].tolist(), (1 - t["q_p4"][:, 0]).tolist()))
    rev = pd.read_parquet(data / "revlogs" / f"user_id={a.user}", columns=["card_id"])
    cid = rev["card_id"].to_numpy()
    nxt = pd.Series(np.arange(1, len(cid) + 1)).groupby(cid).shift(-1).to_numpy()
    # review_th of each row itself: the trainer frame's rows are revlog rows; take the update rows' own review_th via
    # the previous occurrence of the card before label_review_th
    prev = pd.Series(np.arange(1, len(cid) + 1)).groupby(cid).shift(1).to_numpy()
    cm = (~is_q & has); qm = (is_q & has)
    cth = th[cm].numpy(); cval = curve[cm].numpy()
    exp_c = np.clip(np.array([p_imm[x] for x in cth]), 1e-5, 1 - 1e-5)
    own = prev[cth - 1]                       # the update row's own review = the card's review before its label
    res["G2"] = {"curve_rows": int(cm.sum()), "query_rows": int(qm.sum()),
                 "curve_target_max_abs_vs_teacher_next_review": float(np.abs(cval - exp_c).max()),
                 "label_is_same_cards_next_review": bool(np.all(nxt[(own - 1).astype(int)] == cth)),
                 "query_target_max_abs_vs_own_review": float(np.abs(rating[qm][:, 0].numpy() - np.array([1 - p_imm[x] for x in th[qm].numpy()])).max())}
    # G3 anneal
    total = decay["rb"]["options"]["distillation"]["anneal_reviews"]
    alphas = {}
    for frac in (0.0, 0.5, 1.0):
        captured = {}
        orig = mb.get_loss
        def spy(batch, kd_mix=None, _o=orig):
            captured["alpha"] = None if kd_mix is None else float(kd_mix[2]); return _o(batch, kd_mix=kd_mix)
        mb.get_loss = spy
        run("rb", mb, b, key, reviews_done=int(frac * total))
        mb.get_loss = orig
        alphas[str(frac)] = captured["alpha"]
    res["G3_alpha_at_progress"] = alphas
    # G4 final-test user: hard path
    bf, kf, _ = batch_for(a.final_user, 1024)
    s_plain = mb.get_loss(bf) if False else None
    with torch.no_grad():
        torch.manual_seed(11); plain = mc.get_loss(bf)
    s_h, cu_h = run("rbi", mc, bf, kf)
    res["G4_missing_user_equals_plain"] = bool(torch.equal(plain.average_loss, s_h.average_loss))
    res["G4_hard_label_batches"] = cu_h.teacher.replay.stats.get("hard_label_batches")
    res["pass"] = bool(res["G0_forward_identical"] and res["G1"]["rb_instant_equals_ctl_bitwise"] and res["G1"]["rb_curve_differs"]
                       and res["G1"]["rbi_instant_differs"] and res["G1"]["rbi_curve_equals_rb"]
                       and res["G2"]["curve_target_max_abs_vs_teacher_next_review"] <= 1e-3 and res["G2"]["label_is_same_cards_next_review"]
                       and res["G2"]["query_target_max_abs_vs_own_review"] <= 1e-3
                       and abs(alphas["0.0"] - 0.5) < 1e-12 and abs(alphas["0.5"] - 0.25) < 1e-6 and alphas["1.0"] == 0.0
                       and res["G4_missing_user_equals_plain"])
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
