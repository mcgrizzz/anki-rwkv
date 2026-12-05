import json, sys
d=json.load(open(sys.argv[1]))
print("checks", d["checks"])
def f(v): return "%+.4f[%+.4f,%+.4f]" % (v["pct"], v["ci"][0], v["ci"][1])
def g(v): return "%+.4f[%+.4f,%+.4f] n=%d" % (v["mean"], v["ci"][0], v["ci"][1], v["n"])
A=d["A"]
for m in ("i188","i187"):
    o=A[m+" OOF spline correction"]; print("A",m,"platt",f(o["platt_vs_raw"]),"extras",f(o["extras_vs_platt"]))
    print("  deck in-session:", {k:g(v) for k,v in A[m+" residual by dt_deck in session (pos>5)"].items()})
    print("  long gap:", g(A[m+" residual long gap >90d"]))
    t=A[m+" residual by own delay x dt_note"]; worst=sorted(t.items(), key=lambda kv:-abs(kv[1]["mean"]))[:4]; print("  note worst:", [(k,g(v)) for k,v in worst])
for h,v in d["B"].items(): print("B",h,v)
for h,v in d["C"].items(): print("C",h,{k:(f(x["extras_vs_platt"]),x["rows"]) for k,x in v.items()})
D=d["D"]; m=D["max_abs_bin_bias"]; print("D maxbias",m["cell"],m["bias"],m.get("ci"),m.get("n"),"ratio",D["variance_reduction_ratio"],"LL curve",D["ll_curve_vs_y"],"LL i188",D["ll_i188_vs_y"],"cells",len(D["cells"]))
