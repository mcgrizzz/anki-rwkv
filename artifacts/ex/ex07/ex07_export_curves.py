#!/usr/bin/env python
"""EX07: export a seeded sample of 10,000 Big curves (128 weights + 128 ahead logits, f32 LE) for the Rust checks.
Users: 100 of EX01's Big held-out set (seed 8), up to 100 curves each. Also writes the sample's (user, row) index."""
import json, sys
from pathlib import Path
import numpy as np
W = Path("/mnt/bulk/ML/anki-rwkv-work")
L = "sm91s2-big-showtime_w8+s8@e2s-query"
users = json.loads((W / "wt/ex01/artifacts/ex/ex01/users-heldout-big.json").read_text())["users"]
rng = np.random.default_rng(8)
out, idx = [], []
for u in rng.choice(users, size=100, replace=False):
    f = W / f"dumps/ex01/big-heldout/{u}_{L}_curve.npz"
    if f.exists():
        c = np.load(f)["cols"]
        r = np.sort(rng.choice(len(c), size=min(100, len(c)), replace=False))
        out.append(c[r, 1:257]); idx += [[int(u), int(x)] for x in r]
x = np.ascontiguousarray(np.vstack(out).astype("<f4"))
Path(sys.argv[1]).write_bytes(x.tobytes()); Path(sys.argv[2]).write_text(json.dumps(idx)); print(len(x))
