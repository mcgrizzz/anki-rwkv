"""Build p0b_checks.py from p0_diag.py: same per-user extraction plus three fields, and a new main for the main
session's follow-up checks (A) multi-card notes and curve residuals, (B) prev_p_imm - prev_p_curve split,
(C) single-feature and per-user circadian fits."""
from pathlib import Path

here = Path(__file__).resolve().parent
t = (here / "p0_diag.py").read_text()
old = '''    prev_p = s(P["i187"]).groupby(cid).shift(1).to_numpy()'''
new = '''    prev_p = s(P["i187"]).groupby(cid).shift(1).to_numpy()
    prev_c = s(P["c187"]).groupby(cid).shift(1).to_numpy()
    prev_p188 = s(P["i188"]).groupby(cid).shift(1).to_numpy()
    if cp.exists():
        cards_all = pd.read_parquet(cp, columns=["card_id", "note_id"]).drop_duplicates("card_id")
        size = cards_all.groupby("note_id")["card_id"].transform("size")
        nsz = s(size.to_numpy(), index=cards_all["card_id"].to_numpy()).reindex(cid).fillna(1).to_numpy()
    else:
        nsz = np.ones(n)'''
assert t.count(old) == 1
t = t.replace(old, new)
old = '''           "sdur": sess_med[i]}'''
assert t.count(old) == 1
t = t.replace(old, '''           "sdur": sess_med[i], "prev_c": prev_c[i], "prev_p188": prev_p188[i], "note_size": nsz[i]}''')
t = t[:t.index("def main():")] + (here / "p0b_main.txt").read_text()
t = t.replace('usage: p0_diag.py', 'usage: p0b_checks.py').replace('"""Prompt 0 diagnostics A-D', '"""Prompt 0 follow-up checks (p0b, built by make_p0b.py from p0_diag.py); Prompt 0 diagnostics A-D', 1)
(here / "p0b_checks.py").write_text(t)
print("ok")
