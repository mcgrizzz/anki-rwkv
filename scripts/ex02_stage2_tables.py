"""EX02 stage 2: Markdown tables from ex02-stage2-result.json (every number in REPORT.md's tables comes from here).
usage: ex02_stage2_tables.py RESULT_JSON [HEADLINE_JSON] > tables.md   (HEADLINE_JSON: the small machine-readable table
of the reported headline numbers: Shapley per head, reset-period curve, position bins after a reset, random decks)"""
import json
import sys

r = json.load(open(sys.argv[1]))
STREAMS = ["card", "deck", "note", "preset", "user"]
KS = [1, 4, 16, 64, 256]
BINS = ["0", "1", "2-3", "4-7", "8-15", "16-63", "64-255"]


def ci(x, nd=3, sign=True):
    if x is None:
        return "n/a"
    f = f"{{:{'+' if sign else ''}.{nd}f}}"
    return f"{f.format(x[0])} [{f.format(x[1])}, {f.format(x[2])}]"


out = []
p = out.append
p(f"Users {r['users']}, benchmark reviews {r['benchmark_reviews']:,}; bootstrap {r['bootstrap']}; ranks identical across K: {r['rank_same_across_K']}\n")

for head in ("curve", "instant"):
    s = r["shapley"][head]
    o = s["overall"]
    p(f"### Shapley values, {head} head\n")
    p(f"v(N) = L(all bypassed) − L(full), per review: {ci(o['v_N_per_review'], 5, False)}; "
      f"efficiency residual Σφ − v(N) = {o['efficiency_residual']:.2e}; LogLoss full {s['coalition_logloss']['c0']:.5f}, all bypassed {s['coalition_logloss']['keep-none']:.5f}\n")
    p("| stream | φ (LogLoss per review) [95% CI] | share of v(N) % [95% CI] |\n|---|---|---|")
    for k in STREAMS:
        v = o["players"][k]
        p(f"| {k} | {ci(v['phi_per_review'], 5, False)} | {ci(v['share_of_v_N_pct'], 1, False)} |")
    p("")
    p(f"Shapley shares of v(N) by slice, {head} head (% of the slice's v(N), point; CI in the JSON)\n")
    p("| slice | v(N) per review | " + " | ".join(STREAMS) + " |\n|---|---|" + "---|" * 5)
    for sl, v in s["slices"].items():
        sh = [("n/a" if v["players"][k]["share_of_v_N_pct"] is None else f"{v['players'][k]['share_of_v_N_pct'][0]:.1f}") for k in STREAMS]
        p(f"| {sl} | {v['v_N_per_review'][0]:.5f} | " + " | ".join(sh) + " |")
    p("")

p("### All 32 coalitions: LogLoss and Δ% vs C0\n")
p("| kept streams | curve LogLoss | curve Δ% [95% CI] | instant LogLoss | instant Δ% [95% CI] |\n|---|---|---|---|---|")
names = sorted(r["shapley"]["curve"]["coalition_logloss"], key=lambda n: (-(5 if n == "c0" else 4 if n.startswith("bypass") else 0 if n == "keep-none" else n.count("+") + 1), n))
for n in names:
    lab = "all (C0)" if n == "c0" else ("all but " + n.split("-")[1][:-3]) if n.startswith("bypass") else n[5:]
    if n == "c0":
        p(f"| {lab} | {r['shapley']['curve']['coalition_logloss'][n]:.5f} | 0 | {r['shapley']['instant']['coalition_logloss'][n]:.5f} | 0 |")
        continue
    c, i = r["replays"][n]["curve"], r["replays"][n]["instant"]
    p(f"| {lab} | {c['logloss']:.5f} | {ci(c['delta_pct'])} | {i['logloss']:.5f} | {ci(i['delta_pct'])} |")
p("")

for head in ("curve", "instant"):
    p(f"### Reset-period curve, {head} head: Δ% vs C0 [95% CI], all benchmark reviews\n")
    p("| stream | " + " | ".join(f"K = {k}" for k in KS) + " |\n|---|" + "---|" * len(KS))
    for st in STREAMS:
        p(f"| {st} | " + " | ".join(ci(r["replays"][f"reset{k}-{st}_id"][head]["delta_pct"], 2) for k in KS) + " |")
    p("")

for head in ("curve", "instant"):
    for form, key, title in (("registered", "delta_pct", "all reviews in the bin (registered A2 form)"),
                             ("after", "after_reset_delta_pct", "reviews whose entity has been reset at least once (q ≥ 1; supplementary)")):
        p(f"### Position since reset, {head} head: Δ% vs C0, {title}\n")
        p("| stream, K | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
        for st in STREAMS:
            for k in KS:
                rows = r["positions"][f"reset{k}-{st}_id"][head]
                cells = []
                for b in BINS:
                    v = rows.get(b)
                    cells.append("–" if v is None or v.get(key) is None else f"{v[key][0]:+.2f} [{v[key][1]:+.2f}, {v[key][2]:+.2f}]")
                p(f"| {st}, {k} | " + " | ".join(cells) + " |")
        p("")
    p(f"### Position bins, {head} head: review counts (all / after a reset)\n")
    p("| stream, K | " + " | ".join(BINS) + " |\n|---|" + "---|" * len(BINS))
    for st in STREAMS:
        for k in KS:
            rows = r["positions"][f"reset{k}-{st}_id"][head]
            p(f"| {st}, {k} | " + " | ".join("–" if b not in rows else f"{rows[b]['reviews']:,} / {rows[b]['after_reset_reviews']:,}" for b in BINS) + " |")
    p("")
    p(f"### Before vs after an entity's first reset, {head} head: Δ% vs C0\n")
    p("| stream, K | after a reset (q ≥ 1): reviews, Δ% | before the first reset (q = 0): reviews, Δ% |\n|---|---|---|")
    for st in STREAMS:
        for k in KS:
            rows = r["positions"][f"reset{k}-{st}_id"][head]
            a = rows["all, after a reset (q >= 1)"]; b = rows["all, before the first reset (q = 0)"]
            p(f"| {st}, {k} | {a['reviews']:,}, {ci(a['delta_pct'], 2)} | {b['reviews']:,}, {ci(b['delta_pct'], 2)} |")
    p("")

p("### Random deck groups: Δ% vs C0 [95% CI]\n")
p("| replay | curve Δ% | instant Δ% | curve AUC Δ | instant AUC Δ | users improved (curve / instant) |\n|---|---|---|---|---|---|")
for n in [f"decks{s}" for s in range(3)] + [f"decksid{s}" for s in range(3)]:
    c, i = r["replays"][n]["curve"], r["replays"][n]["instant"]
    p(f"| {n} | {ci(c['delta_pct'])} | {ci(i['delta_pct'])} | {c['within_user_auc_delta'][0]:+.5f} | {i['within_user_auc_delta'][0]:+.5f} | {c['users_improved_share']:.2f} / {i['users_improved_share']:.2f} |")
p("")
d = r["random_deck_groups"]
p("| grouping | groups | answered events per group p10/50/90 | distinct review days per group p10/50/90 | mean gap (days) between a group's consecutive events p10/50/90 | event-weighted mean gap (days) |\n|---|---|---|---|---|---|")
for k in ("real", "seed0", "seed1", "seed2"):
    v = d[k]
    p(f"| {k} | {v['groups']:,} | {v['answered_events_per_group_p10_50_90']} | {v['distinct_review_days_per_group_p10_50_90']} | {v['mean_gap_days_between_group_events_p10_50_90 (groups with 2+ events)']} | {v['event_weighted_mean_gap_days']} |")
p("")
p("### Slices for the stage-2 replays (Δ% point; CIs in the JSON)\n")
sl = list(r["replays"]["keep-none"]["curve"]["slices"])
for head in ("curve", "instant"):
    p(f"{head} head\n")
    p("| replay | " + " | ".join(sl) + " |\n|---|" + "---|" * len(sl))
    for n in [f"reset{k}-{st}_id" for st in STREAMS for k in KS[1:]] + [f"decks{s}" for s in range(3)] + [f"decksid{s}" for s in range(3)]:
        v = r["replays"][n][head]["slices"]
        p(f"| {n} | " + " | ".join("n/a" if v[x]["delta_pct"] is None else f"{v[x]['delta_pct'][0]:+.2f}" for x in sl) + " |")
    p("")
print("\n".join(out))
if len(sys.argv) > 2:
    h = {"users": r["users"], "benchmark_reviews": r["benchmark_reviews"], "bootstrap": r["bootstrap"],
         "shapley": {hd: {"v_N_per_review": r["shapley"][hd]["overall"]["v_N_per_review"],
                          "efficiency_residual": r["shapley"][hd]["overall"]["efficiency_residual"],
                          "phi_per_review": {k: v["phi_per_review"] for k, v in r["shapley"][hd]["overall"]["players"].items()},
                          "share_of_v_N_pct": {k: v["share_of_v_N_pct"] for k, v in r["shapley"][hd]["overall"]["players"].items()}}
                     for hd in ("curve", "instant")},
         "reset_period_delta_pct": {f"{st}:{k}": {hd: r["replays"][f"reset{k}-{st}_id"][hd]["delta_pct"] for hd in ("curve", "instant")}
                                    for st in STREAMS for k in KS},
         "position_delta_pct_registered": {f"{st}:{k}": {hd: {b: v["delta_pct"] for b, v in r["positions"][f"reset{k}-{st}_id"][hd].items() if b in BINS}
                                                         for hd in ("curve", "instant")} for st in STREAMS for k in KS},
         "position_delta_pct_after_reset": {f"{st}:{k}": {hd: {b: v["after_reset_delta_pct"] for b, v in r["positions"][f"reset{k}-{st}_id"][hd].items() if b in BINS}
                                                          for hd in ("curve", "instant")} for st in STREAMS for k in KS},
         "before_vs_after_first_reset_delta_pct": {f"{st}:{k}": {hd: {"after": r["positions"][f"reset{k}-{st}_id"][hd]["all, after a reset (q >= 1)"]["delta_pct"],
                                                                      "before": r["positions"][f"reset{k}-{st}_id"][hd]["all, before the first reset (q = 0)"]["delta_pct"]}
                                                                 for hd in ("curve", "instant")} for st in STREAMS for k in KS},
         "random_decks_delta_pct": {n: {hd: r["replays"][n][hd]["delta_pct"] for hd in ("curve", "instant")}
                                    for n in [f"decks{s}" for s in range(3)] + [f"decksid{s}" for s in range(3)]}}
    open(sys.argv[2], "w").write(json.dumps(h, indent=1) + "\n")
