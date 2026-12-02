"""EX02 stage-2 report (artifacts/ex/ex02/design.md "Measurement", A1, A2): every stage-1 and stage-2 replay vs C0 on the
same 200 pilot users, both heads; exact Shapley values over the 32 bypass coalitions; the reset-period curve with effects by
position since reset (A2); random deck groups. Descriptive: no go rule.

Inputs (all read-only):
  <ex02>/stage{1,2}/gpu{0,1}/rows-<replay>.jsonl   scorer rows (user lists; every replay must have the same users as C0)
  <dumps>/stage{1,2}/<replay>-gpu<g>/             per-review dumps (review_th, y, p_ahead, p_instant per benchmark review)
  <dumps>/stage2/rank-reset<K>-<stream>-gpu<g>/   A2 rank side output (review_th, rank of every answered event in the
                                                  reset stream's scope); ranks do not depend on K (checked here)
Per-review log loss on clip(p, 1e-15, 1 - 1e-15), as in stage 1 (ex02_report.py: ll, auc, masks, pct_ci imported).
  delta% = 100 (sum_u L_u - sum_u L0_u) / sum_u L0_u; paired user bootstrap, 2,000 resamples, seed 0, 95% percentile CI;
  the same resample indices for every replay, coalition and bin.
Shapley (design "Measurement"): v(S) = L(empty) - L(S), summed over all users' benchmark reviews, per head;
  phi_s = sum_{S without s} |S|! (4 - |S|)! / 5! (v(S + s) - v(S)); reported per review (divided by the benchmark review
  count) and as a share of v(N) (suppressed when v(N)'s CI includes 0); CI: all 32 coalitions resampled together.
Position since reset (A2), reset stream s, period K, benchmark review i of card c:
  instant: p = r_i mod K, piece q = r_i // K (r_i: rank of answered event i in its s-entity);
  curve:   p = (r_j mod K) + 1, piece q = r_j // K, j = card c's previous answer (the curve prediction scored at i was
           made at j). Bins 0, 1, 2-3, 4-7, 8-15, 16-63, 64-255 (the curve's p = 256 at K = 256 goes in the last bin).
  Supplementary split (not registered): reviews whose piece q >= 1 (their s-entity has been reset at least once before
  the state they read) vs q = 0 (no reset yet in that entity; any change there reaches them only through other streams'
  layer steps, or, for the user stream, not at all).
usage: ex02_stage2_report.py --ex02 artifacts/ex/ex02 --dumps .../dumps/ex02 --data <dataset> --counts run.json
                             --scripts <ex02 tree>/scripts --out-dir artifacts/ex/ex02/stage2/report
"""
import argparse
import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

B, SEED = 2000, 0
LABEL = "sm118-e26-dec2ep32k-t91s2/w8+s8@e2s-query"
STREAMS = ["card_id", "deck_id", "note_id", "preset_id", "user_id"]
SHORT = {s: s[:-3] for s in STREAMS}
KS = [1, 4, 16, 64, 256]
PBINS = [("0", 0, 0), ("1", 1, 1), ("2-3", 2, 3), ("4-7", 4, 7), ("8-15", 8, 15), ("16-63", 16, 63), ("64-255", 64, 256)]
G = {}


def coalition_replay(kept):
    """kept: tuple of streams kept (others bypassed) -> (stage, replay name)."""
    if len(kept) == 5:
        return "stage1", "c0"
    if len(kept) == 4:
        return "stage1", "bypass-" + next(s for s in STREAMS if s not in kept)
    return "stage2", "keep-" + ("+".join(SHORT[s] for s in STREAMS if s in kept) or "none")


def all_replays():
    reps = {}
    for n in range(6):
        for kept in itertools.combinations(STREAMS, n):
            st, r = coalition_replay(kept)
            reps[r] = st
    for s in STREAMS:
        reps[f"reset1-{s}"] = "stage1"
        for k in KS[1:]:
            reps[f"reset{k}-{s}"] = "stage2"
    for seed in range(3):
        reps[f"decks{seed}"] = "stage2"; reps[f"decksid{seed}"] = "stage2"
    return reps


def init(scripts):
    sys.path.insert(0, scripts)
    import ex02_report
    G["m"] = ex02_report


def pos_bin(p):
    out = np.full(len(p), -1, dtype=np.int64)
    for b, (_, lo, hi) in enumerate(PBINS):
        out[(p >= lo) & (p <= hi)] = b
    assert (out >= 0).all()
    return out


def per_user(args):
    dumps, data, user, gpu, reps = args
    m = G["m"]
    import pandas as pd
    name = f"{user}_{LABEL.replace('/', '_')}.npz"
    z0 = np.load(Path(dumps) / "stage1" / f"c0-gpu{gpu}" / name)
    th, y = z0["review_th"], np.clip(z0["y"].astype(np.float64), 0, 1)
    sl = m.masks(data, user, th)
    df = pd.read_parquet(Path(data) / "revlogs" / f"user_id={user}", columns=["card_id"])
    prow = pd.Series(np.arange(len(df))).groupby(df["card_id"].to_numpy()).shift(1).to_numpy()
    th_prev = prow[th - 1]
    assert not np.isnan(th_prev).any(), "benchmark review without a previous answer of its card"
    th_prev = th_prev.astype(np.int64) + 1
    # ranks per stream (A2 side output); identical across K by construction (checked)
    ranks, rank_check = {}, {}
    for s in STREAMS:
        arrs = []
        for k in KS[1:]:
            f = sorted((Path(dumps) / "stage2" / f"rank-reset{k}-{s}-gpu{gpu}").glob(f"{user}_*.npz"))
            assert len(f) == 1, (user, s, k, f)
            r = np.load(f[0]); assert int(r["k"]) == k
            arrs.append((r["review_th"], r["rank"]))
        same = all(np.array_equal(a[0], arrs[0][0]) and np.array_equal(a[1], arrs[0][1]) for a in arrs[1:])
        rank_check[s] = bool(same)
        rt, rk = arrs[0]
        assert np.array_equal(rt, np.arange(1, len(df) + 1)), "rank side output does not cover every answered row"
        ranks[s] = rk
    out = {"user_id": int(user), "gpu": int(gpu), "n": int(len(th)), "rank_same_across_K": rank_check,
           "slice_n": {k: int(v.sum()) for k, v in sl.items()}, "loss": {}, "auc": {}, "slices": {}, "pos": {}}
    L0 = {}
    for r in ["c0"] + [r for r in reps if r != "c0"]:
        st = reps.get(r, "stage1")
        z = np.load(Path(dumps) / st / f"{r}-gpu{gpu}" / name)
        if not np.array_equal(z["review_th"], th):
            raise ValueError(f"user {user} replay {r}: benchmark reviews differ from C0")
        out["loss"][r], out["auc"][r], out["slices"][r] = {}, {}, {}
        for head, key in (("curve", "p_ahead"), ("instant", "p_instant")):
            p = z[key].astype(np.float64)
            l = m.ll(p, y)
            if r == "c0":
                L0[head] = l
            out["loss"][r][head] = float(l.sum())
            out["auc"][r][head] = m.auc(y, p)
            out["slices"][r][head] = {k: float(l[v].sum()) for k, v in sl.items()}
            if r.startswith("reset"):
                k = int(r[len("reset"):r.index("-")]); s = r[r.index("-") + 1:]
                rk = ranks[s]
                if head == "instant":
                    rr = rk[th - 1]; p_ = rr % k; q = rr // k
                else:
                    rr = rk[th_prev - 1]; p_ = rr % k + 1; q = rr // k
                b = pos_bin(p_); late = q >= 1
                rec = []
                for bi in range(len(PBINS)):
                    mk = b == bi; ml = mk & late
                    rec.append([int(mk.sum()), float(L0[head][mk].sum()), float(l[mk].sum()),
                                int(ml.sum()), float(L0[head][ml].sum()), float(l[ml].sum())])
                out["pos"].setdefault(r, {})[head] = rec
    return out


def deck_diag(args):
    """Real decks vs the random groups of seed s (the scorer's rule, recomputed from the same frame): per group, answered
    events, distinct review days and the mean gap in days between consecutive answered events of the group."""
    scorer, data, user = args
    import os
    os.environ["RWKV_DELETED_CARDS"] = "neighbour"
    for v in ("EXPERTIUM_END_TO_START", "SM179_INPUTS", "SM11_INPUTS"):
        os.environ.pop(v, None)
    if scorer not in sys.path:
        sys.path.insert(0, scorer)
    import pandas as pd
    from rwkv.data_processing import get_rwkv_data
    df = get_rwkv_data(Path(data), user)
    decks = df.groupby("card_id")["deck_id"].agg(["first", "nunique"])
    assert not (decks["nunique"] > 1).any()

    def stats(group):
        g = pd.DataFrame({"g": group, "day": df["day_offset"].to_numpy()})
        ev = g.groupby("g").size().to_numpy()
        days = g.groupby("g")["day"].nunique().to_numpy()
        gap = g.groupby("g")["day"].apply(lambda x: float(np.diff(x.to_numpy()).mean()) if len(x) > 1 else np.nan).to_numpy()
        return ev, days, gap

    res = {"user_id": int(user)}
    real = df["deck_id"].to_numpy()
    res["real"] = [a.tolist() for a in stats(real)]
    for seed in range(3):
        rng = np.random.default_rng([seed, int(user)])
        mapping = dict(zip(decks.index.tolist(), decks["first"].to_numpy()[rng.permutation(len(decks))].tolist()))
        grp = df["card_id"].map(mapping).to_numpy()
        # each deck's card count preserved (the design's rule)
        c_real = pd.Series(decks["first"].to_numpy()).value_counts().sort_index()
        c_rand = pd.Series(list(mapping.values())).value_counts().sort_index()
        assert c_real.equals(c_rand)
        res[f"seed{seed}"] = [a.tolist() for a in stats(grp)]
        res[f"seed{seed}_cards_moved_share"] = float((decks["first"].to_numpy() != np.array([mapping[c] for c in decks.index])).mean())
    return res


def pct(num, den, idx):
    """As stage 1's pct_ci; resamples whose denominator is 0 (rare bins) are dropped from the percentiles."""
    if den.sum() <= 0:
        return None   # no reviews in this cell
    point = 100 * num.sum() / den.sum()
    d = den[idx].sum(1); ok = d > 0
    bs = 100 * num[idx].sum(1)[ok] / d[ok]
    return [round(float(point), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])]


def summarize(U, reps, idx, groups):
    res = {}
    n = np.array([u["n"] for u in U])
    for r in reps:
        if r == "c0":
            continue
        res[r] = {}
        for head in ("curve", "instant"):
            L0 = np.array([u["loss"]["c0"][head] for u in U]); L = np.array([u["loss"][r][head] for u in U])
            ua, ua0 = L / n, L0 / n
            bs = 100 * (ua[idx].mean(1) - ua0[idx].mean(1)) / ua0[idx].mean(1)
            da = np.array([(u["auc"][r][head] - u["auc"]["c0"][head]) if u["auc"][r][head] is not None and u["auc"]["c0"][head] is not None else np.nan for u in U])
            ok = ~np.isnan(da); dd = da[ok]; sidx = np.random.default_rng(SEED).integers(0, ok.sum(), size=(B, ok.sum()))
            o = {"logloss_c0": round(float(L0.sum() / n.sum()), 6), "logloss": round(float(L.sum() / n.sum()), 6),
                 "delta_pct": pct(L - L0, L0, idx),
                 "user_avg_delta_pct": [round(float(100 * (ua.mean() - ua0.mean()) / ua0.mean()), 4)] + [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                 "users_improved_share": round(float((L < L0).mean()), 4),
                 "within_user_auc_delta": [round(float(dd.mean()), 6)] + [round(float(x), 6) for x in np.percentile(dd[sidx].mean(1), [2.5, 97.5])],
                 "slices": {}}
            for g, mk in groups.items():
                gi = np.flatnonzero(mk); gidx = np.random.default_rng(SEED).integers(0, len(gi), size=(B, len(gi)))
                o["slices"][g] = {"users": int(len(gi)), "delta_pct": pct((L - L0)[gi], L0[gi], gidx)}
            for k in U[0]["slice_n"]:
                s0 = np.array([u["slices"]["c0"][head][k] for u in U]); s1 = np.array([u["slices"][r][head][k] for u in U])
                o["slices"][k] = {"reviews": int(sum(u["slice_n"][k] for u in U)), "delta_pct": pct(s1 - s0, s0, idx) if s0.sum() > 0 else None}
            res[r][head] = o
    return res


def shapley_weights():
    """W (5 x 32) with phi = W @ v over coalitions indexed by bitmask over STREAMS."""
    W = np.zeros((5, 32))
    for s in range(5):
        for mask in range(32):
            if mask >> s & 1:
                continue
            k = bin(mask).count("1")
            w = math.factorial(k) * math.factorial(5 - k - 1) / math.factorial(5)
            W[s, mask | (1 << s)] += w; W[s, mask] -= w
    return W


def shapley(Lmat, n, idx, Wt):
    """Lmat: (32, U) summed loss per coalition mask and user; n: (U,) reviews. v(S) = L(empty) - L(S)."""
    def phi_of(Ls, nn):
        v = Ls[..., :1] - Ls                     # (..., 32)
        ph = v @ Wt.T                            # (..., 5)
        return ph / nn[..., None], v[..., 31] / nn
    ph, vN = phi_of(Lmat.sum(1), np.array(n.sum(), dtype=float))
    counts = np.zeros((B, Lmat.shape[1])); np.add.at(counts, (np.repeat(np.arange(B), idx.shape[1]), idx.reshape(-1)), 1)
    Lb = counts @ Lmat.T; nb = counts @ n
    phb, vNb = phi_of(Lb, nb)
    share_b = phb / vNb[:, None]
    vN_ci = np.percentile(vNb, [2.5, 97.5])
    out = {"v_N_per_review": [float(vN)] + [float(x) for x in vN_ci],
           "efficiency_residual": float(ph.sum() - vN), "players": {}}
    for i, s in enumerate(STREAMS):
        sh = None
        if not (vN_ci[0] <= 0 <= vN_ci[1]):
            sh = [round(float(100 * ph[i] / vN), 3)] + [round(float(x), 3) for x in np.percentile(100 * share_b[:, i], [2.5, 97.5])]
        out["players"][SHORT[s]] = {"phi_per_review": [float(ph[i])] + [float(x) for x in np.percentile(phb[:, i], [2.5, 97.5])],
                                    "share_of_v_N_pct": sh}
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("ex02", "dumps", "data", "counts", "scripts", "scorer", "out_dir"):
        ap.add_argument(f"--{k.replace('_', '-')}", dest=k, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N users per GPU")
    a = ap.parse_args()
    init(a.scripts)
    E = Path(a.ex02)
    reps = all_replays()
    assert len([r for r in reps if r == "c0" or r.startswith("bypass") or r.startswith("keep")]) == 32
    users = []
    for g in (0, 1):
        base = [json.loads(l)["user_id"] for l in open(E / "stage1" / f"gpu{g}" / "rows-c0.jsonl") if "curve_log_loss" in l]
        for r, st in reps.items():
            got = [json.loads(l)["user_id"] for l in open(E / st / f"gpu{g}" / f"rows-{r}.jsonl") if "curve_log_loss" in l]
            if sorted(got) != sorted(base):
                raise SystemExit(f"replay {r} on GPU {g}: users differ from C0")
        users += [(u, g) for u in (base[:a.limit] if a.limit else base)]
    with ProcessPoolExecutor(a.workers, initializer=init, initargs=(a.scripts,)) as ex:
        U = list(ex.map(per_user, [(a.dumps, a.data, u, g, reps) for u, g in users], chunksize=1))
        D = list(ex.map(deck_diag, [(a.scorer, a.data, u) for u, _ in users], chunksize=1))
    U.sort(key=lambda r: r["user_id"])
    counts = json.loads(Path(a.counts).read_text())["review_counts"]
    rc = np.array([counts[str(u["user_id"])] for u in U]); t1, t2 = np.percentile(rc, [100 / 3, 200 / 3])
    groups = {"light users": rc <= t1, "mid users": (rc > t1) & (rc <= t2), "heavy users": rc > t2}
    idx = np.random.default_rng(SEED).integers(0, len(U), size=(B, len(U)))
    n = np.array([u["n"] for u in U], dtype=float)
    res = {"users": len(U), "benchmark_reviews": int(n.sum()),
           "bootstrap": {"resamples": B, "seed": SEED, "interval": "95% percentile, paired over users, same indices everywhere"},
           "rank_same_across_K": all(all(u["rank_same_across_K"].values()) for u in U)}
    res["replays"] = summarize(U, reps, idx, groups)
    # Shapley, overall and per slice
    W = shapley_weights()
    res["shapley"] = {}
    for head in ("curve", "instant"):
        Lm = np.zeros((32, len(U)))
        for mask in range(32):
            kept = tuple(s for i, s in enumerate(STREAMS) if mask >> i & 1)
            r = coalition_replay(kept)[1]
            Lm[mask] = [u["loss"][r][head] for u in U]
        h = {"overall": shapley(Lm, n, idx, W), "slices": {}}
        for g, mk in groups.items():
            gi = np.flatnonzero(mk); gidx = np.random.default_rng(SEED).integers(0, len(gi), size=(B, len(gi)))
            h["slices"][g] = shapley(Lm[:, gi], n[gi], gidx, W)
        for k in U[0]["slice_n"]:
            Ls = np.zeros((32, len(U)))
            for mask in range(32):
                kept = tuple(s for i, s in enumerate(STREAMS) if mask >> i & 1)
                r = coalition_replay(kept)[1]
                Ls[mask] = [u["slices"][r][head][k] for u in U]
            ns = np.array([u["slice_n"][k] for u in U], dtype=float)
            if ns.sum() > 0:
                h["slices"][k] = shapley(Ls, ns, idx, W)
        h["coalition_logloss"] = {coalition_replay(tuple(s for i, s in enumerate(STREAMS) if mask >> i & 1))[1]: round(float(Lm[mask].sum() / n.sum()), 6) for mask in range(32)}
        res["shapley"][head] = h
    # position since reset
    res["positions"] = {}
    for s in STREAMS:
        for k in KS:
            r = f"reset{k}-{s}"
            res["positions"][r] = {}
            for head in ("curve", "instant"):
                rows = {}
                for bi, (lab, lo, hi) in enumerate(PBINS):
                    A = np.array([u["pos"][r][head][bi] for u in U])   # (U, 6)
                    if A[:, 0].sum() == 0:
                        continue
                    rec = {"reviews": int(A[:, 0].sum()), "logloss_c0": round(float(A[:, 1].sum() / A[:, 0].sum()), 6),
                           "delta_pct": pct(A[:, 2] - A[:, 1], A[:, 1], idx),
                           "after_reset_reviews": int(A[:, 3].sum()),
                           "after_reset_delta_pct": pct(A[:, 5] - A[:, 4], A[:, 4], idx) if A[:, 4].sum() > 0 else None}
                    b0 = A[:, 1] - A[:, 4]; b1 = A[:, 2] - A[:, 5]
                    rec["before_first_reset_reviews"] = int(A[:, 0].sum() - A[:, 3].sum())
                    rec["before_first_reset_delta_pct"] = pct(b1 - b0, b0, idx) if b0.sum() > 0 else None
                    rows[lab] = rec
                A = np.array([[sum(u["pos"][r][head][bi][j] for bi in range(len(PBINS))) for j in range(6)] for u in U])
                rows["all, after a reset (q >= 1)"] = {"reviews": int(A[:, 3].sum()), "delta_pct": pct(A[:, 5] - A[:, 4], A[:, 4], idx)}
                b0 = A[:, 1] - A[:, 4]; b1 = A[:, 2] - A[:, 5]
                rows["all, before the first reset (q = 0)"] = {"reviews": int(A[:, 0].sum() - A[:, 3].sum()), "delta_pct": pct(b1 - b0, b0, idx) if b0.sum() > 0 else None}
                res["positions"][r][head] = rows
    # random deck diagnostics
    def q(a):
        a = np.asarray([x for x in a if not (isinstance(x, float) and math.isnan(x))], dtype=float)
        return [round(float(v), 3) for v in np.percentile(a, [10, 50, 90])]
    dd = {}
    for key in ("real", "seed0", "seed1", "seed2"):
        ev = np.concatenate([np.array(d[key][0], dtype=float) for d in D])
        days = np.concatenate([np.array(d[key][1], dtype=float) for d in D])
        gap = np.concatenate([np.array(d[key][2], dtype=float) for d in D])
        evw = np.concatenate([np.array(d[key][0], dtype=float) for d in D])
        dd[key] = {"groups": int(len(ev)), "answered_events_per_group_p10_50_90": q(ev),
                   "event_weighted_mean_group_events": round(float((evw * ev).sum() / evw.sum()), 1),
                   "distinct_review_days_per_group_p10_50_90": q(days),
                   "event_weighted_mean_group_review_days": round(float((evw * days).sum() / evw.sum()), 1),
                   "mean_gap_days_between_group_events_p10_50_90 (groups with 2+ events)": q(gap[~np.isnan(gap)]),
                   "event_weighted_mean_gap_days": round(float(np.nansum(evw * gap) / evw[~np.isnan(gap)].sum()), 3)}
        if key != "real":
            dd[key]["cards_moved_share_mean_over_users"] = round(float(np.mean([d[f"{key}_cards_moved_share"] for d in D])), 4)
    dd["note"] = ("recomputed from the scorer's frame (get_rwkv_data, deleted cards neighbour) with the scorer's mapping rule "
                  "(EX02_DECK_RANDOM, rng [seed, user]); each deck's card count preserved (asserted); not a side output of the replays")
    res["random_deck_groups"] = dd
    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    (od / "ex02-stage2-result.json").write_text(json.dumps(res, indent=1) + "\n")
    with open(od / "ex02-stage2-users.jsonl", "w") as fh:   # per-user aggregates only
        for u in U:
            fh.write(json.dumps({"user_id": u["user_id"], "gpu": u["gpu"], "n": u["n"], "loss": u["loss"], "auc": u["auc"]}) + "\n")
    print(json.dumps({"users": res["users"], "reviews": res["benchmark_reviews"], "rank_same_across_K": res["rank_same_across_K"],
                      "shapley_curve": {k: v["phi_per_review"][0] for k, v in res["shapley"]["curve"]["overall"]["players"].items()},
                      "shapley_instant": {k: v["phi_per_review"][0] for k, v in res["shapley"]["instant"]["overall"]["players"].items()}}))


if __name__ == "__main__":
    main()
