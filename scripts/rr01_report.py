"""Aggregate rr01_coverage.py outputs into markdown tables (stdout) and a JSON summary."""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1])
EPS = 1e-6


def _md(self, index=True, floatfmt=".3f"):
    df = self.reset_index() if index else self
    fmt = lambda v: (format(v, floatfmt[1:] if floatfmt.startswith(".") else floatfmt) if isinstance(v, (float, np.floating)) else str(v))
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(fmt(v) for v in row) + " |")
    return "\n".join(out)


pd.DataFrame.to_markdown = _md


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fisher(R, decay):
    R = np.clip(R, 1e-6, 1 - 1e-6)
    x = R ** (1 / decay) - 1
    return (decay * R * x / (1 + x)) ** 2 / (R * (1 - R))


frames, cands = [], []
for f in sorted(glob.glob(str(OUT / "rows/*.npz"))):
    u = int(Path(f).stem)
    z = np.load(f)
    d = {k: z[k] for k in z.files if z[k].ndim == 1}
    df = pd.DataFrame(d)
    df["user"] = u
    df["decay"] = float(z["decay"])
    frames.append(df)
    cf = OUT / "cand" / f"{u}.npy"
    if cf.exists():
        c = pd.DataFrame(np.load(cf))
        c["user"] = u
        c["decay"] = float(z["decay"])
        cands.append(c)
A = pd.concat(frames, ignore_index=True)
C = pd.concat(cands, ignore_index=True)
A["y"] = (A["rating"] > 1).astype(np.int8)
users = A["user"].nunique()
print(f"# RR01 coverage: {users} users, {len(A):,} revlog rows\n")

# graduated interday reviews: state==2 (review), elapsed_days>=1, FSRS prediction available
G = A[(A["state"] == 2) & (A["ed"] >= 1) & A["Rf"].notna()].copy()
G["ratio"] = G["ed"] / G["S"]
G["fi"] = fisher(G["Rf"].to_numpy(), G["decay"].to_numpy())
B = G[G["p_rwkv"].notna()].copy()  # benchmark rows with RWKV Small predictions
print(f"Graduated interday reviews: {len(G):,} ({len(G)/len(A):.1%} of rows); with RWKV Small benchmark predictions: {len(B):,}\n")

ratio_bins = [0, 0.25, 0.5, 0.8, 1.25, 2, 4, 1e9]
ratio_lab = ["<0.25", "0.25-0.5", "0.5-0.8", "0.8-1.25", "1.25-2", "2-4", ">4"]
r_bins = [0, 0.3, 0.5, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0001]
r_lab = ["<0.3", "0.3-0.5", "0.5-0.7", "0.7-0.8", "0.8-0.85", "0.85-0.9", "0.9-0.95", "0.95-0.98", ">0.98"]
s_bins = [0, 1, 7, 30, 90, 365, 1e9]
s_lab = ["S<1d", "1-7d", "7-30d", "30-90d", "90-365d", ">365d"]
ed_bins = [0, 1, 3, 7, 14, 30, 90, 365, 1e9]
ed_lab = ["1", "2-3", "4-7", "8-14", "15-30", "31-90", "91-365", ">365"]
h_bins = [0, 1000, 10000, 50000, 200000, 1e9]
h_lab = ["<1k", "1k-10k", "10k-50k", "50k-200k", ">200k"]
for df in (G, B, ):
    df["ratio_b"] = pd.cut(df["ratio"], ratio_bins, labels=ratio_lab, right=False)
    df["r_b"] = pd.cut(df["Rf"], r_bins, labels=r_lab, right=False)
    df["s_b"] = pd.cut(df["S"], s_bins, labels=s_lab, right=False)
    df["ed_b"] = pd.cut(df["ed"], ed_bins, labels=ed_lab, right=True)
    df["h_b"] = pd.cut(df["th"], h_bins, labels=h_lab, right=False)

summary = {}


def table(df, key, title, with_models=True):
    rows = []
    for k, g in df.groupby(key, observed=True):
        r = dict(bin=str(k), n=len(g), share=len(g) / len(df), users=g["user"].nunique(), recall=g["y"].mean(),
                 fsrs_mean=g["Rf"].mean(), fisher=g["fi"].mean())
        if with_models and g["p_rwkv"].notna().any():
            h = g[g["p_rwkv"].notna()]
            r.update(nb=len(h), rwkv_mean=h["p_rwkv"].mean(), fsrs_b=h["Rf"].mean(), recall_b=h["y"].mean(),
                     ll_fsrs=ll(h["y"].to_numpy(), h["Rf"].to_numpy()), ll_rwkv=ll(h["y"].to_numpy(), h["p_rwkv"].to_numpy()),
                     dis=np.mean(np.abs(logit(h["p_rwkv"].to_numpy()) - logit(h["Rf"].to_numpy()))))
        rows.append(r)
    t = pd.DataFrame(rows)
    summary[title] = t.to_dict(orient="records")
    print(f"## {title}\n")
    print(t.to_markdown(index=False, floatfmt=".3f"))
    print()


table(G, "ratio_b", "By elapsed / FSRS stability (t/S; 1 = FSRS 90% point)")
table(G, "r_b", "By FSRS-6 predicted retention at review")
table(G, "ed_b", "By actual elapsed days")
table(G, "s_b", "By card maturity (FSRS stability before review)")
table(G, "prev_rating", "By previous grade of the card")
table(G, "h_b", "By user history length (reviews before this one)")

# coverage grid: maturity x ratio, review share and user support
grid = G.groupby(["s_b", "ratio_b"], observed=False).agg(n=("y", "size"), users=("user", "nunique")).reset_index()
pv = grid.pivot(index="s_b", columns="ratio_b", values="n").fillna(0)
print("## Coverage grid: maturity x t/S, share of graduated interday reviews (%)\n")
print((100 * pv / pv.values.sum()).round(2).to_markdown())
print()
pu = grid.pivot(index="s_b", columns="ratio_b", values="users").fillna(0)
print("## Coverage grid: users with >=1 review in cell (of %d)\n" % users)
print(pu.astype(int).to_markdown())
print()
# cells with RWKV vs FSRS calibration error
cal = B.groupby(["s_b", "ratio_b"], observed=True).apply(
    lambda g: pd.Series(dict(n=len(g), obs=g["y"].mean(), rwkv=g["p_rwkv"].mean(), fsrs=g["Rf"].mean()))).reset_index()
cal["rwkv_err"] = cal["rwkv"] - cal["obs"]; cal["fsrs_err"] = cal["fsrs"] - cal["obs"]
print("## Calibration by cell (benchmark rows; error = mean prediction - observed recall)\n")
print(cal[cal["n"] >= 200].to_markdown(index=False, floatfmt=".3f"))
print()

# natural exploration
per_user = G.groupby("user")["ratio"].median()
nat = dict(
    share_ratio_lt_0_5=float((G["ratio"] < 0.5).mean()), share_ratio_lt_0_8=float((G["ratio"] < 0.8).mean()),
    share_ratio_gt_1_5=float((G["ratio"] > 1.5).mean()), share_ratio_gt_2=float((G["ratio"] > 2).mean()),
    share_ratio_gt_4=float((G["ratio"] > 4).mean()),
    share_R_lt_0_7=float((G["Rf"] < 0.7).mean()), share_R_lt_0_5=float((G["Rf"] < 0.5).mean()),
    share_R_gt_0_95=float((G["Rf"] > 0.95).mean()),
    share_after_user_gap_ge2=float((G["user_gap"] >= 2).mean()), share_after_user_gap_ge7=float((G["user_gap"] >= 7).mean()),
    user_median_ratio_q10_50_90=[float(x) for x in per_user.quantile([0.1, 0.5, 0.9])],
    user_share_R_lt_0_7_q10_50_90=[float(x) for x in G.groupby("user")["Rf"].apply(lambda r: (r < 0.7).mean()).quantile([0.1, 0.5, 0.9])],
)
gap = G.groupby(pd.cut(G["user_gap"], [0, 1, 2, 7, 30, 1e9], labels=["1", "2", "3-7", "8-30", ">30"], right=True), observed=True).agg(
    n=("y", "size"), ratio_med=("ratio", "median"), R_mean=("Rf", "mean"), recall=("y", "mean"))
gap["share"] = gap["n"] / len(G)
print("## Natural exploration\n")
print(json.dumps(nat, indent=1))
print("\nBy days since the user's previous active day:\n")
print(gap.to_markdown(floatfmt=".3f"))
print()
summary["natural"] = nat

# disagreement
B["dis"] = np.abs(logit(B["p_rwkv"].to_numpy()) - logit(B["Rf"].to_numpy()))
q = B["dis"].quantile([0.5, 0.9, 0.99]).to_dict()
top = B[B["dis"] >= B["dis"].quantile(0.9)]
print("## FSRS-6 vs RWKV Small disagreement (|logit difference|), benchmark rows\n")
print(f"quantiles 50/90/99: {q}")
print(f"top decile: n={len(top):,}, recall={top['y'].mean():.3f}, mean FSRS={top['Rf'].mean():.3f}, mean RWKV={top['p_rwkv'].mean():.3f}, "
      f"LL FSRS={ll(top['y'].to_numpy(), top['Rf'].to_numpy()):.4f}, LL RWKV={ll(top['y'].to_numpy(), top['p_rwkv'].to_numpy()):.4f}")
print(f"share of top-decile rows by t/S bin:\n{(top['ratio_b'].value_counts(normalize=True).sort_index()).round(3).to_dict()}")
print(f"overall: LL FSRS={ll(B['y'].to_numpy(), B['Rf'].to_numpy()):.4f}, LL RWKV={ll(B['y'].to_numpy(), B['p_rwkv'].to_numpy()):.4f}\n")
summary["disagreement"] = dict(q=q, top_n=len(top))

# ---------------------- candidate simulation (uniform insertion of graduated cards not reviewed that day)
C["ratio"] = C["t"] / C["S"]
C["fi"] = fisher(C["Rf"].to_numpy(), C["decay"].to_numpy())
C["dis"] = np.abs(logit(C["Rr"].to_numpy()) - logit(C["Rf"].to_numpy()))
C["overdue"] = C["Rf"] < 0.9
print(f"## Candidate simulation: {len(C):,} (user, day, card) candidates on {C.groupby(['user','d']).ngroups:,} sampled user-days\n")
per_day = C.groupby(["user", "d"]).agg(pool=("t", "size"), n_today=("n_today", "first"))
print("pool size per user-day quantiles 10/50/90:", per_day["pool"].quantile([0.1, 0.5, 0.9]).round(0).tolist())
print("reviews that day quantiles 10/50/90:", per_day["n_today"].quantile([0.1, 0.5, 0.9]).round(0).tolist())
for p in (0.02,):
    exp_ins = np.minimum(p * per_day["n_today"], 10)
    print(f"p={p}: expected inserts/day quantiles 10/50/90 = {np.quantile(p*per_day['n_today'], [0.1,0.5,0.9]).round(2).tolist()}, "
          f"cap 10 binds on {(p*per_day['n_today'] > 10).mean():.1%} of user-days; mean inserts/day with cap {exp_ins.mean():.2f}")


def cdesc(df, name):
    w = df.get("w", pd.Series(1.0, index=df.index))
    w = w / w.sum()
    r = dict(name=name, n=len(df), R_fsrs_mean=float((w * df["Rf"]).sum()), R_rwkv_mean=float((w * df["Rr"].fillna(df["Rf"])).sum()),
             share_R_gt_0_95=float((w * (df["Rf"] > 0.95)).sum()), share_R_lt_0_8=float((w * (df["Rf"] < 0.8)).sum()),
             share_overdue_R_lt_0_9=float((w * df["overdue"]).sum()),
             frac_median=float(df["frac"].median()), fisher_mean=float((w * df["fi"]).sum()),
             disagreement_mean=float((w * df["dis"].fillna(0)).sum()))
    return r


rows = [cdesc(C, "uniform over pool")]
# not-overdue only (cards that were plausibly not yet due)
nd = C[~C["overdue"]]
rows.append(cdesc(nd, "uniform over pool, FSRS R>=0.9 only (plausibly not due)"))
# stratified by elapsed fraction quartile: equal weight per frac quartile
C["frac_q"] = pd.cut(C["frac"], [0, 0.25, 0.5, 0.75, 1.0001], labels=False, right=False)
w = 1.0 / C.groupby("frac_q")["t"].transform("size")
rows.append(cdesc(C.assign(w=w), "stratified: equal per elapsed-fraction quartile"))
# stratified by log-ratio bins (t/S)
C["ratio_q"] = pd.cut(C["ratio"], [0, 0.1, 0.25, 0.5, 1.0, 1e9], labels=False, right=False)
w = 1.0 / C.groupby("ratio_q")["t"].transform("size")
rows.append(cdesc(C.assign(w=w), "stratified: equal per t/S bin (<.1,.1-.25,.25-.5,.5-1,>1)"))
# disagreement-weighted (proportional to |dis|) mixed 50/50 with uniform
Cd = C[C["Rr"].notna()].copy()
wd = Cd["dis"] / Cd["dis"].sum(); wu = 1.0 / len(Cd)
rows.append(cdesc(Cd.assign(w=0.5 * wd + 0.5 * wu), "50% uniform + 50% disagreement-proportional"))
ordinary = dict(name="ordinary scheduled reviews (graduated interday)", n=len(G), R_fsrs_mean=float(G["Rf"].mean()),
                R_rwkv_mean=float(B["p_rwkv"].mean()), share_R_gt_0_95=float((G["Rf"] > 0.95).mean()),
                share_R_lt_0_8=float((G["Rf"] < 0.8).mean()), share_overdue_R_lt_0_9=float((G["Rf"] < 0.9).mean()),
                frac_median=1.0, fisher_mean=float(G["fi"].mean()), disagreement_mean=float(B["dis"].mean()))
rows.insert(0, ordinary)
t = pd.DataFrame(rows)
print("\n## Per-observation comparison: ordinary reviews vs simulated insertion policies\n")
print(t.to_markdown(index=False, floatfmt=".3f"))
summary["candidates"] = rows
cr = C.groupby(pd.cut(C["ratio"], ratio_bins, labels=ratio_lab, right=False), observed=True).agg(
    n=("t", "size"), Rf=("Rf", "mean"), Rr=("Rr", "mean"), fisher=("fi", "mean"), dis=("dis", "mean"))
cr["share"] = cr["n"] / len(C)
print("\nCandidates by t/S:\n")
print(cr.to_markdown(floatfmt=".3f"))
# fisher info curve vs R for typical decay
dec = float(np.median(A.groupby("user")["decay"].first()))
Rs = np.array([0.99, 0.97, 0.95, 0.9, 0.85, 0.8, 0.7, 0.5, 0.3, 0.2, 0.1])
print(f"\nFisher information about ln S per Bernoulli observation, median user decay={dec:.3f}:")
print({float(r): round(float(fisher(np.array([r]), dec)[0]), 4) for r in Rs})
expo = {float(r): round(float(np.log(r) ** 2 * r / (1 - r)), 4) for r in Rs}
print(f"exponential curve for reference: {expo}")
summary["fisher_decay_median"] = dec
json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=str)
