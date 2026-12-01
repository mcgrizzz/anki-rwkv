"""EX02 reset-boundary fixture (artifacts/ex/ex02/design.md, "Reset-boundary fixture"). Must pass before any reset replay.

Runs the scorer tree's real batch preparation (scripts/sm31_inputs.samples, e2s-query inputs, deleted cards neighbour,
rwkv.prepare_batch.prepare) and the release Small model (scorer's build_expertium) on real users.
  A  grouping: an independent event-by-event loop gives the same pieces as rwkv.data_processing.ex02_grouping; every piece
     holds whole (query, answer) pairs and starts with the query of its first answered event or with an answered row;
     features, labels and review identities are unchanged by the regrouping.
  B  prepared batch: the stream's sequence lengths are the piece sizes; every token-shift source is the row itself or an
     earlier answered (non-skip) row of the same sequence; no query row is ever another row's shift source.
  C  model, other streams bypassed: perturbing a piece's inputs changes no output outside that piece (and, as a
     sensitivity control, does change later rows of the same entity when there is no reset); perturbing one query row
     changes only that row's outputs.
  D  K = 1 equals an independent event-by-event implementation: stream s run separately on each piece (its own call,
     shift rule recomputed here), then the model's own heads, vs the batched replay; max |difference| of the head outputs.
usage: ex02_fixture.py --tree <scorer tree> --checkpoint <master.pth> --users u1,u2 --out json [--device cuda]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

STREAMS = ["card_id", "deck_id", "note_id", "preset_id", "user_id"]


def set_env(reset=None, bypass=()):
    for k in ("EX02_RESET", "EX02_BYPASS", "EX02_DECK_RANDOM", "EX02_DECK_IDS"):
        os.environ.pop(k, None)
    if reset:
        os.environ["EX02_RESET"] = reset
    if bypass:
        os.environ["EX02_BYPASS"] = ",".join(bypass)


def independent_pieces(df, stream, k):
    """Event-by-event: walk rows in order; counter of answered events per entity; a query takes the piece its answer will have."""
    count, out = {}, []
    for e, skip in zip(df[stream].tolist(), df["skip"].tolist()):
        n = count.get(e, 0)
        out.append(f"{e}#{n // k}")
        if not skip:
            count[e] = n + 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True); ap.add_argument("--checkpoint", required=True); ap.add_argument("--users", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.tree).resolve()))
    os.chdir(a.tree)
    from scripts.small_model_heldout import build_expertium  # first: it installs the state-quant model before rwkv.model loads
    from rwkv import data_processing as dp
    from rwkv.prepare_batch import prepare
    from scripts import compress_common as cc, sm31_inputs as sm31
    data = cc.data_path(cc.run_info())
    users = [int(u) for u in a.users.split(",")]
    dev = torch.device(a.device)
    state = {k: v.float() for k, v in torch.load(a.checkpoint, map_location="cpu", weights_only=True).items()}
    res = {"users": users, "device": str(dev), "checks": []}

    def record(name, ok, **info):
        res["checks"].append({"check": name, "pass": bool(ok), **info})
        print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(info)[:300], flush=True)

    # capture create_sample's section_df (after add_queries and the EX02 grouping) through a wrapper
    captured = {}
    orig_group = dp.ex02_grouping

    def spy(user_id, section_df):
        out = orig_group(user_id, section_df)
        captured["df"] = section_df.copy(); captured["groups"] = dict(out)
        return out
    dp.ex02_grouping = spy
    orig_active = dp.ex02_active

    def build_batch(user, reset=None, bypass=()):
        set_env(reset, bypass)
        captured.clear()
        dp.ex02_active = lambda: True          # always capture; ex02_grouping itself returns {} when nothing is set
        samples = sm31.samples(data, user, "e2s-query", "neighbour")
        dp.ex02_active = orig_active
        df = captured["df"]
        batch = prepare(samples, seed=2025 + user)
        return samples, batch, df

    def build_model(bypass=()):
        set_env(None, bypass)
        from scripts.small_model_heldout import set_expertium_state_bits
        m = build_expertium("w64", state).to(dev)
        set_expertium_state_bits(m, 0)   # float state for the structural checks; the int8 path is checked through the scorer (E)
        return m

    def heads(model, batch):
        b = batch.to(dev)
        with torch.inference_mode():
            out = model.forward_batch_variant(b.start, b.sub_gather, b.sub_gather_lens, b.time_shift_selects, b.skips, b.num_data)
        return [o.float().reshape(-1, o.shape[-1]).cpu().numpy() if o.dim() > 1 else o.float().cpu().numpy() for o in out[:4]]

    for user in users:
        # ---------------- A: grouping and invariance
        s0, b0, df0 = build_batch(user)
        for stream in STREAMS:
            for k in (1, 4, 16):
                _, bk, dfk = build_batch(user, reset=f"{stream}:{k}")
                col = captured["groups"].get(stream)
                ok_ind = col is not None and list(dfk[col]) == independent_pieces(dfk, stream, k)
                pieces = dfk[col].tolist()
                skips = dfk["skip"].tolist()
                first_ok, pairs_ok, seen = True, True, set()
                th = dfk["review_th"].tolist()
                piece_rows = {}
                for i, p in enumerate(pieces):
                    piece_rows.setdefault(p, []).append(i)
                for p, rows in piece_rows.items():
                    r0 = rows[0]
                    if skips[r0]:   # starts with a query: it must be the query of the piece's first answered event
                        ans = [r for r in rows if not skips[r]]
                        first_ok &= bool(ans) and th[ans[0]] == th[r0]
                    qs = {th[r] for r in rows if skips[r]}; an = {th[r] for r in rows if not skips[r]}
                    pairs_ok &= qs <= an
                record(f"A grouping user {user} {stream} K={k}", ok_ind and first_ok and pairs_ok,
                       pieces=len(piece_rows), independent_equal=ok_ind, first_row_rule=first_ok, whole_pairs=pairs_ok)
            # invariance on the largest K tested
            sk, bk, dfk = build_batch(user, reset=f"{stream}:4")
            inv = (torch.equal(s0[0].card_features, sk[0].card_features) and torch.equal(s0[0].global_labels, sk[0].global_labels)
                   and list(df0["review_th"]) == list(dfk["review_th"]) and list(df0["card_id"]) == list(dfk["card_id"]))
            record(f"A invariance user {user} {stream}", inv, note="card features, global labels, review_th and ids unchanged")
            # ---------------- B: prepared batch shift rule and sequence lengths
            si = STREAMS.index(stream)
            ok_shift, n_seq = True, 0
            lens = []
            for gat, sel, skip, L in zip(bk.sub_gather[si], bk.time_shift_selects[si], bk.skips[si], bk.sub_gather_lens[si]):
                sel = sel.view(-1, L).numpy(); skip = skip.view(-1, L).numpy(); gat = gat.view(-1, L).numpy()
                for b in range(sel.shape[0]):
                    n_seq += 1
                    real = int((gat[b] >= 0).sum())   # padding (gather -1, skip True) sits at the end and is never read
                    ok_shift &= bool((gat[b, :real] >= 0).all())
                    lens.append(real)
                    for t in range(real):
                        u = int(sel[b, t])
                        if u != t:
                            ok_shift &= u < t and not skip[b, u] and not any(not skip[b, v] for v in range(u + 1, t))
                        if u == t and t > 0:
                            ok_shift &= all(skip[b, v] for v in range(0, t))
            pieces4 = {}
            for p in dfk[captured["groups"][stream]].tolist():
                pieces4[p] = pieces4.get(p, 0) + 1
            same_lens = sorted(lens) == sorted(pieces4.values())
            record(f"B shift rule user {user} {stream} K=4", ok_shift and same_lens, sequences=n_seq, pieces=len(pieces4), lengths_equal_piece_sizes=same_lens)

        # ---------------- C: perturbation with the other streams bypassed
        for stream in ("card_id", "deck_id", "user_id"):
            others = [s for s in STREAMS if s != stream]
            model = build_model(others)
            for reset in (f"{stream}:4", None):
                _, b, df = build_batch(user, reset=reset)
                key = captured["groups"].get(stream, stream) if reset else stream
                labels = df[key].tolist()
                ent = df[stream].tolist()
                # an entity with at least three pieces (or, without reset, the same entity)
                counts = {}
                for e, s in zip(ent, df["skip"].tolist()):
                    counts[e] = counts.get(e, 0) + (0 if s else 1)
                e_star = max(counts, key=counts.get)
                rows_e = [i for i, e in enumerate(ent) if e == e_star]
                if reset:
                    p1 = sorted({labels[i] for i in rows_e}, key=lambda s: int(s.split("#")[1]))[1]
                    target = [i for i in rows_e if labels[i] == p1]
                else:
                    target = rows_e[len(rows_e) // 4: len(rows_e) // 2]
                base = heads(model, b)
                pert = b.start.clone(); pert[target] += 0.5
                b.start, saved = pert, b.start
                new = heads(model, b)
                b.start = saved
                changed = np.zeros(len(df), dtype=bool)
                for x, y in zip(base, new):
                    xr = x.reshape(len(df), -1) if x.size % len(df) == 0 else None
                    if xr is None:
                        continue
                    changed |= np.any(xr != y.reshape(len(df), -1), axis=1)
                outside = np.ones(len(df), dtype=bool); outside[target] = False
                later_same = np.array([i in set(rows_e) and i > max(target) for i in range(len(df))])
                if reset:
                    record(f"C piece isolation user {user} {stream} K=4", not changed[outside].any() and changed[target].any(),
                           target_rows=len(target), changed_outside=int(changed[outside].sum()))
                else:
                    record(f"C sensitivity control (no reset) user {user} {stream}", changed[later_same].any(),
                           later_rows_changed=int(changed[later_same].sum()))
                if reset:
                    qrow = next(i for i in rows_e if df["skip"].iloc[i] and i not in target and i > max(target))
                    pert = b.start.clone(); pert[qrow] += 0.5
                    b.start, saved = pert, b.start
                    new = heads(model, b); b.start = saved
                    ch = np.zeros(len(df), dtype=bool)
                    for x, y in zip(base, new):
                        if x.size % len(df) == 0:
                            ch |= np.any(x.reshape(len(df), -1) != y.reshape(len(df), -1), axis=1)
                    record(f"C query read-only user {user} {stream} K=4", ch.sum() <= 1 and not np.delete(ch, qrow).any(), changed_rows=int(ch.sum()))

        # ---------------- D: K = 1 vs per-piece separate calls of the stream
        for stream in ("card_id", "note_id"):
            others = [s for s in STREAMS if s != stream]
            model = build_model(others)
            _, b, df = build_batch(user, reset=f"{stream}:1")
            batched = heads(model, b)
            si = STREAMS.index(stream)
            sub = model.rwkv_modules[si]
            with torch.inference_mode():
                start = b.start.to(dev)
                if model.zero_features_on:   # as forward_batch_variant: RWKV_ZERO_FEATURES columns are 0 before features2card
                    start = start.index_fill(-1, torch.tensor(model.zero_features, dtype=torch.long, device=dev), 0.0)
                x0 = model.features2card(start)
                pieces = df[captured["groups"][stream]].tolist()
                skips = df["skip"].tolist()
                order = {}
                for i, p in enumerate(pieces):
                    order.setdefault(p, []).append(i)
                y = x0.clone()
                for p, rows in order.items():
                    L = len(rows)
                    sel, last = [], -1
                    for t, r in enumerate(rows):
                        sel.append(last if last >= 0 else t)
                        if not skips[r]:
                            last = t
                    xin = x0[rows].view(1, L, -1)
                    out = sub(xin, time_shift_select_BT=torch.tensor([sel], device=dev, dtype=torch.long),
                              skip_BT=torch.tensor([[skips[r] for r in rows]], device=dev))
                    y[rows] = out.view(L, -1)
                ind = model.head_and_out_variant(y.view(1, len(df), -1))
            ind = [o.float().reshape(-1, o.shape[-1]).cpu().numpy() if o.dim() > 1 else o.float().cpu().numpy() for o in ind[:4]]
            diffs = [float(np.max(np.abs(x - z))) for x, z in zip(batched, ind) if x.shape == z.shape]
            record(f"D K=1 vs event-by-event user {user} {stream}", bool(diffs) and max(diffs) <= 1e-5, max_abs_diff=max(diffs) if diffs else None,
                   pieces=len(order))
    res["pass"] = all(c["pass"] for c in res["checks"])
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print("ALL PASS" if res["pass"] else "SOME CHECKS FAILED", flush=True)
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
