#!/usr/bin/env python
"""EX06: export a seeded sample of 2,000 Big curves (128 weights + 128 ahead logits, f32 LE) for the Rust benchmark."""
import json, sys
from pathlib import Path
import numpy as np
W = Path("/mnt/bulk/ML/anki-rwkv-work")
L = "sm91s2-big-showtime_w8+s8@e2s-query"
users = json.loads((W / "wt/ex01/artifacts/ex/ex01/users-heldout-big.json").read_text())["users"]
rng = np.random.default_rng(7)
out = []
for u in rng.choice(users, size=40, replace=False):
    f = W / f"dumps/ex01/big-heldout/{u}_{L}_curve.npz"
    if f.exists():
        c = np.load(f)["cols"]
        out.append(c[rng.choice(len(c), size=min(50, len(c)), replace=False), 1:257])
x = np.ascontiguousarray(np.vstack(out)[:2000].astype("<f4"))
Path(sys.argv[1]).write_bytes(x.tobytes()); print(len(x))
