#!/usr/bin/env python
"""EX10: rebuild a next-family Big master.pth (SM187 / SM188) from the fork package weights.f32.bin. The release Big
package shows the layout: its master.pth is an OrderedDict of the package tensors in package order, all float32, equal
bit for bit (checked here on the release package first). The rebuilt file's sha256 cannot equal the manifest's pin
(torch's serialization id is platform-dependent); tensors are compared instead.
usage: ex10_rebuild_big.py <release_pkg_dir> <pkg_dir> <out master.pth>"""
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

rel, pkg, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, str(rel / "reference"))
from weights_io import read_weights  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
rep = {}
rm = torch.load(rel / "master.pth", map_location="cpu", weights_only=False)
rw = read_weights(rel / "weights.f32.bin")
rep["release_layout_ok"] = (list(rm) == list(rw) and all(rm[k].dtype == torch.float32 for k in rm)
                            and all(torch.equal(rm[k], torch.from_numpy(np.ascontiguousarray(rw[k]))) for k in rm))
man = json.loads((pkg / "manifest.json").read_text())
rep["package_weights_sha_ok"] = sha(pkg / "weights.f32.bin") == man["files"]["weights.f32.bin"]["sha256"]
w = read_weights(pkg / "weights.f32.bin")
rep["names_equal_release"] = list(w) == list(rw)
rep["shape_diffs_vs_release"] = {k: [list(rw[k].shape), list(w[k].shape)] for k in w if k in rw and w[k].shape != rw[k].shape}
sd = collections.OrderedDict((k, torch.from_numpy(np.ascontiguousarray(w[k])).float()) for k in w)
torch.save(sd, out)
back = torch.load(out, map_location="cpu", weights_only=False)
rep["roundtrip_bitwise"] = list(back) == list(w) and all(torch.equal(back[k], torch.from_numpy(np.ascontiguousarray(w[k]))) for k in w)
rep["parameters"] = int(sum(v.numel() for v in sd.values()))
rep["manifest_parameters"] = man.get("parameters")
rep["rebuilt_sha256"], rep["rebuilt_bytes"] = sha(out), out.stat().st_size
rep["pinned_sha256"], rep["pinned_bytes"] = man["checkpoint"]["sha256"], man["checkpoint"]["bytes"]
print(json.dumps(rep, indent=1))
ok = rep["release_layout_ok"] and rep["package_weights_sha_ok"] and rep["names_equal_release"] and rep["roundtrip_bitwise"]
raise SystemExit(0 if ok else 1)
