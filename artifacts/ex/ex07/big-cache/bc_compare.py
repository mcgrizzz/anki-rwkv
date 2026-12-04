#!/usr/bin/env python3
"""Big cache cleanup: compare release (rel) vs branch (meas) outputs. usage: bc_compare.py OUT_ROOT > report.json"""
import filecmp, hashlib, json, math, mmap, statistics as st, struct, sys
from pathlib import Path

O = Path(sys.argv[1])
H = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
rep = {"cpu": "AMD EPYC 7313P 16-Core (eregion), RAYON_NUM_THREADS=16"}


def curves_at(blob, n, rec_meas):
    """start offset of the curve section, given n basis curves of record size rec_meas (meas layout)."""
    return len(blob) - 4 - n * (8 + rec_meas)


def parse_curves(blob, start):
    n = struct.unpack_from("<I", blob, start)[0]; o = start + 4; out = []
    for _ in range(n):
        cid, flag = struct.unpack_from("<qB", blob, o); o += 9
        vecs = []
        for _k in range(2 + 2 * flag):
            m = struct.unpack_from("<I", blob, o)[0]; o += 4
            vecs.append(blob[o:o + 4 * m]); o += 4 * m
        out.append((cid, flag, vecs))
    assert o == len(blob), (o, len(blob))
    return out


# 1. replay identity
rr = {}
for d in sorted((O / "replay/rel").iterdir()):
    m = d.name; b = O / "replay/meas" / m; r = {}
    for f in ("live.bin", "bulk.bin"):
        if (d / f).exists():
            r[f] = {"bytes": (d / f).stat().st_size, "bitwise_equal": filecmp.cmp(d / f, b / f, shallow=False)}
    for f in ("live-cache.bin", "bulk-cache.bin"):
        if not (d / f).exists():
            continue
        x, y = (d / f).read_bytes(), (b / f).read_bytes()
        e = {"rel_bytes": len(x), "branch_bytes": len(y), "bitwise_equal": x == y}
        if x != y:
            n, rem = divmod(len(x) - len(y), 512)
            assert rem == 0
            s = curves_at(y, n, 521)
            cx, cy = parse_curves(x, s), parse_curves(y, s)
            e.update({"curves": n, "prefix_magic_model_features_equal": x[:s] == y[:s],
                      "rel_ahead_lens": sorted({len(v[0]) // 4 for _, _, v in cx}),
                      "branch_ahead_lens": sorted({len(v[0]) // 4 for _, _, v in cy}),
                      "ids_flags_weights_power_equal": all(a[0] == c[0] and a[1] == c[1] and a[2][1:] == c[2][1:] for a, c in zip(cx, cy)) and len(cx) == len(cy),
                      "feature_section_bytes": s - 16})
        r[f] = e
    rr[m] = r
rep["replay_identity"] = rr


# 2. cross-build compatibility
def cont_intervals(p):
    fh = open(p, "rb"); b = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ); o = 0; q = nan = tot = 0; k = 0
    while o < len(b):
        f = struct.unpack_from("<11f", b, o); o += 44 + 16 + 4
        for _ in range(5):
            m = struct.unpack_from("<Q", b, o)[0]; o += 8 + m
        if k % 2 == 0:   # query record
            q += 1; iv = f[3:7]; tot += 4; nan += sum(math.isnan(v) for v in iv)
        k += 1
    return {"query_records": q, "button_intervals": tot, "nan_intervals": nan}


cc = {}
for d in sorted((O / "compat/write-rel").iterdir()):
    m = d.name; c = {}
    wr, wm = O / "compat/write-rel" / m, O / "compat/write-meas" / m
    c["first_half_live_equal"] = filecmp.cmp(wr / "first.bin", wm / "first.bin", shallow=False)
    c["store_bytes"] = {"rel": (wr / "store.sqlite").stat().st_size, "branch": (wm / "store.sqlite").stat().st_size}
    c["blob_bytes"] = {"rel": (wr / "blob.bin").stat().st_size, "branch": (wm / "blob.bin").stat().st_size}
    combos = {f"{r}<-{w}": O / f"compat/read-{r}-from-{w}" / m for r in ("rel", "meas") for w in ("rel", "meas")}
    c["restored"] = {k: json.loads((p / "read.json").read_text()) for k, p in combos.items()}
    ok = all(v["restored"] for v in c["restored"].values())
    if ok:
        ref = combos["rel<-rel"]
        c["curves_bin_equal_all_combos"] = all((p / "curves.bin").read_bytes() == (ref / "curves.bin").read_bytes() for p in combos.values())
        c["continued_live_equal_all_combos"] = all(filecmp.cmp(p / "cont.bin", ref / "cont.bin", shallow=False) for p in combos.values())
        bm = (wm / "blob.bin").read_bytes(); br = (wr / "blob.bin").read_bytes()
        c["reemit"] = {k: ("branch_blob" if (p / "reemit.bin").read_bytes() == bm else "release_blob" if (p / "reemit.bin").read_bytes() == br else "other") for k, p in combos.items()}
        c["continued_intervals"] = cont_intervals(ref / "cont.bin")
    cc[m] = c
rep["cross_build_compat"] = cc

# 3. measurements
mm = {}
for side in ("rel", "meas"):
    for d in sorted((O / "measure" / side).iterdir()):
        runs = [json.loads((r / "measure.json").read_text()) for r in sorted(d.iterdir()) if (r / "measure.json").exists()]
        if not runs:
            continue
        med = lambda f: st.median(f(r) for r in runs)
        e = {"runs": len(runs), "rows": runs[0]["rows"], "cached_curves": runs[0]["cached_curves"],
             "runtime_cache_blob_bytes": runs[0]["runtime_cache_blob_bytes"], "curve_bytes_total": runs[0]["curve_bytes_total"],
             "curve_bytes_per_card": runs[0]["curve_bytes_per_card"], "feature_state_bytes": runs[0]["feature_state_bytes"],
             "bulk_rebuild_seconds_median": med(lambda r: r["bulk_rebuild_seconds"]),
             "bulk_rebuild_seconds_runs": [r["bulk_rebuild_seconds"] for r in runs],
             "predict_curve_ns_median": med(lambda r: r["repeated_predict_curve_ns"]),
             "interval_for_curve_rho09_ns_median": med(lambda r: r["repeated_interval_for_curve_rho09_ns"])}
        if "live_show_time_query" in runs[0]:
            e["show_time_query_median_us"] = med(lambda r: r["live_show_time_query"]["median_us"])
            e["show_time_query_mean_us"] = med(lambda r: r["live_show_time_query"]["mean_us"])
            e["answer_median_us"] = med(lambda r: r["live_answer"]["median_us"])
            e["answer_mean_us"] = med(lambda r: r["live_answer"]["mean_us"])
            e["show_time_query_median_us_runs"] = [r["live_show_time_query"]["median_us"] for r in runs]
            e["answer_median_us_runs"] = [r["live_answer"]["median_us"] for r in runs]
        mm.setdefault(d.name, {})[side] = e
rep["measurements"] = mm
print(json.dumps(rep, indent=1))
