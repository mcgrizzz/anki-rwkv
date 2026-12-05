import json, sys
d=json.load(open(sys.argv[1]))
def g(v): return "%+.4f[%+.4f,%+.4f]n=%d" % (v["mean"], v["ci"][0], v["ci"][1], v["n"])
def f(v): return "%+.4f[%+.4f,%+.4f]" % (v["pct"], v["ci"][0], v["ci"][1])
print("multi-card share", d["A_share_rows_multi_card_note"], "dt_note defined", d["A_share_rows_dt_note_defined"], "rows own>30d", d["A_rows_own_gt30d"])
for k,v in d["A_long_gap_cells_by_dt_note"].items(): print(" A", k, {h:g(x) for h,x in v.items()})
for k,v in d["B_slump_vs_fresh"].items(): print(" B", k, v)
for h,v in d["C_singles_and_per_user"].items():
    print(" C", h, {k:(f(x) if "pct" in x else {kk:(f(vv) if isinstance(vv,dict) else vv) for kk,vv in x.items()}) for k,x in v.items()})
