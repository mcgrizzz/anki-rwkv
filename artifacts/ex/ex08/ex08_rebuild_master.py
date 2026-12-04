#!/usr/bin/env python
"""EX08: rebuild SM195 th-ctl's master.pth from the fork's next-family package (qt/aqt/rwkv_inference/sm195th,
weights.f32.bin), tensor for tensor, into the state-dict layout of `variants.build("w64")` with SM179_INPUTS=session.
Reports name/shape agreement, and the rebuilt file's sha256 against the manifest's pinned master sha256.
usage: SM179_INPUTS=session ex08_rebuild_master.py <package_dir> <out master.pth>"""
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("EX08_RUN", "/mnt/bulk/ML/anki-rwkv-work/wt/ex08-run"))
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "artifacts/models/sm92/reference"))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from weights_io import read_weights  # noqa: E402
from expertium import variants  # noqa: E402

pkg, out = Path(sys.argv[1]), Path(sys.argv[2])
man = json.loads((pkg / "manifest.json").read_text())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(pkg / "weights.f32.bin") == man["files"]["weights.f32.bin"]["sha256"], "package weights sha mismatch"
w = read_weights(pkg / "weights.f32.bin")
model = variants.build("w64")
sd = model.state_dict()
missing = [k for k in sd if k not in w]
extra = [k for k in w if k not in sd]
shape_bad = [k for k in sd if k in w and tuple(sd[k].shape) != tuple(w[k].shape)]
dtype = {k: str(v.dtype) for k, v in sd.items() if v.dtype != torch.float32}
rep = {"package_tensors": len(w), "model_tensors": len(sd), "missing_in_package": missing, "extra_in_package": extra,
       "shape_mismatch": shape_bad, "non_f32_model_tensors": dtype,
       "package_order_equals_state_dict_order": list(w) == list(sd)}
new = {k: torch.from_numpy(np.ascontiguousarray(w[k])).to(sd[k].dtype) for k in sd if k in w}
if not missing:
    model.load_state_dict(new, strict=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out)
    rep["rebuilt_sha256"] = sha(out)
    rep["rebuilt_bytes"] = out.stat().st_size
rep["pinned_sha256"] = man["checkpoint"]["sha256"]; rep["pinned_bytes"] = man["checkpoint"]["bytes"]
rep["sha256_equal"] = rep.get("rebuilt_sha256") == rep["pinned_sha256"]
rep["parameters"] = sum(p.numel() for p in model.parameters())
print(json.dumps(rep, indent=1))
