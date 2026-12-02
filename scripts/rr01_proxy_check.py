"""RR01: validate the simulation's past-only due proxy (I_hat = c_u(d) * S_after, FSRS-6) against the real revlog.ivl
on one full collection. Read-only on a copy; prints aggregates only. FSRS-6 default parameters (the collection's own
fitted parameters are not read), so this is a conservative check of the proxy.
usage: python3 rr01_proxy_check.py collection.anki2"""
import json, sqlite3, sys
import numpy as np, pandas as pd
W = np.array([0.212, 1.2931, 2.3065, 8.2956, 6.4133, 0.8334, 3.0194, 0.001, 1.8722, 0.1666, 0.796, 1.4835, 0.0614,
              0.2629, 1.6483, 0.6014, 1.8729, 0.5425, 0.0912, 0.0658, 0.1542])
con = sqlite3.connect(f"file:{sys.argv[1]}?mode=ro", uri=True)
cfg = {k: v for k, v in con.execute("select key, val from config")}
cv = lambda k, d: json.loads(cfg[k]) if k in cfg else d  # noqa: E731
roll, west = cv("rollover", 4), cv("localOffset", 0) or 0
rv = pd.read_sql("select id, cid, ease, ivl, lastIvl, factor, type from revlog where ease between 1 and 4 order by cid, id", con)
rv = rv[~((rv.type == 3) & (rv.factor == 0))].reset_index(drop=True)
rv["day"] = np.floor((rv.id / 1000 - west * 60 - roll * 3600) / 86400).astype(np.int64)
# FSRS-6 replay per card (srs-benchmark rules, same as rr01_sim.fsrs6_replay)
dec = -W[20]; fac = 0.9 ** (1 / dec) - 1
S_b = np.full(len(rv), np.nan); S_a = np.full(len(rv), np.nan)
for _, g in rv.groupby("cid", sort=False):
    idx = g.index.to_numpy(); r = g.ease.to_numpy(); d = g.day.to_numpy()
    s = np.clip(W[r[0] - 1], 0.001, 36500); dd = np.clip(W[4] - np.exp(W[5] * (r[0] - 1)) + 1, 1, 10); S_a[idx[0]] = s
    for k in range(1, len(idx)):
        t = d[k] - d[k - 1]; S_b[idx[k]] = s; gg = r[k]
        if t < 1:
            sinc = np.exp(W[17] * (gg - 3 + W[18])) * s ** (-W[19]); s2 = s * (max(sinc, 1) if gg >= 2 else sinc)
        else:
            R = (1 + fac * t / s) ** dec
            if gg > 1:
                s2 = s * (1 + np.exp(W[8]) * (11 - dd) * s ** (-W[9]) * (np.exp((1 - R) * W[10]) - 1)
                          * (W[15] if gg == 2 else 1) * (W[16] if gg == 4 else 1))
            else:
                s2 = min(W[11] * dd ** (-W[12]) * ((s + 1) ** W[13] - 1) * np.exp((1 - R) * W[14]), s / np.exp(W[17] * W[18]))
        dd = np.clip(W[7] * (W[4] - np.exp(W[5] * 3) + 1) + (1 - W[7]) * (dd + (-W[6] * (gg - 3)) * (10 - dd) / 9), 1, 10)
        s = float(np.clip(s2, 0.001, 36500)); S_a[idx[k]] = s
rv["S_b"], rv["S_a"] = S_b, S_a
rv["el"] = rv.groupby("cid").day.diff()
grad = (rv.type == 1) & (rv.el >= 1) & rv.S_b.notna()
rv["ratio"] = np.where(grad, rv.el / rv.S_b, np.nan)
# causal c_u(d): median ratio of graduated interday reviews strictly before day d (all prior days)
gr = rv.loc[grad, ["day", "ratio"]].sort_values("day")
days = np.sort(rv.day.unique())
cu = {}
vals = gr.ratio.to_numpy(); gd = gr.day.to_numpy()
for d in days[:: max(1, len(days) // 300)]:
    m = gd < d
    cu[d] = np.median(vals[m]) if m.sum() >= 50 else np.nan
cu_days = np.array(sorted(cu)); cu_vals = np.array([cu[d] for d in cu_days])
k = np.searchsorted(cu_days, rv.day.to_numpy(), side="right") - 1
rv["c_u"] = np.where(k >= 0, cu_vals[np.maximum(k, 0)], np.nan)
# rows where the real scheduler assigned a day interval after a passed graduated answer
P = rv[(rv.type == 1) & (rv.ease > 1) & (rv.ivl > 0) & rv.c_u.notna()].copy()
P["ihat"] = np.maximum(1, np.round(P.c_u * P.S_a)); P["ihat_raw"] = np.maximum(1, np.round(P.S_a))
lr = np.log(P.ihat / P.ivl); lr1 = np.log(P.ihat_raw / P.ivl)
print(f"passed graduated answers with real ivl: {len(P):,}; c_u median {P.c_u.median():.2f}")
for name, x in (("proxy c_u*S", lr), ("S alone", lr1)):
    print(f"{name:12s} ihat/ivl q10/q25/q50/q75/q90: {np.exp(np.quantile(x, [.1,.25,.5,.75,.9])).round(2).tolist()}; "
          f"median |log ratio| {np.median(np.abs(x)):.2f}; within x/÷1.5 {(np.abs(x) < np.log(1.5)).mean():.1%}; "
          f"spearman {pd.Series(P.ihat if name.startswith('proxy') else P.ihat_raw).corr(P.ivl, method='spearman'):.3f}")
# E1 pool agreement on sampled days: card not due at d by real ivl (last answer day + ivl > d) vs by proxy
rng = np.random.default_rng(1); out = []
last_rows = rv[(rv.ease > 1) & (rv.type.isin([1]))]
for d in rng.choice(days[days > days[0] + 60], size=24, replace=False):
    prev = rv[rv.day < d].groupby("cid").tail(1)
    prev = prev[(prev.ease > 1) & (prev.type == 1) & (prev.ivl > 0) & prev.c_u.notna()]
    real = prev.day + prev.ivl > d
    prox = prev.day + np.maximum(1, np.round(prev.c_u * prev.S_a)) > d
    tp = (real & prox).sum()
    out.append(dict(d=d, n=len(prev), real=int(real.sum()), proxy=int(prox.sum()),
                    precision=tp / max(prox.sum(), 1), recall=tp / max(real.sum(), 1)))
o = pd.DataFrame(out)
print(f"E1 pool on 24 days: real pool median {o.real.median():.0f}, proxy pool median {o.proxy.median():.0f}; "
      f"precision {o.precision.median():.3f} (q10 {o.precision.quantile(.1):.3f}), recall {o.recall.median():.3f} "
      f"(q10 {o.recall.quantile(.1):.3f})")
