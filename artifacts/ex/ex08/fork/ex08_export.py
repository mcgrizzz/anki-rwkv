#!/usr/bin/env python
"""EX08 fork export (test-only): a master.pth (w64, w64-ex08f or w64-ex08t) -> the fork package's trunk weights file
(ARWKVWEIGHTS1, every non-adapter tensor in state-dict order, the sm195th package layout) and, if the checkpoint has
an adapter, its side file (ARWKVWEIGHTS1 with ex08_adapter.fc1/fc2 weight and bias). Float32, no quantisation: the
fork runs sm195th from weights.f32.bin at float32 weights.
usage: ex08_export.py MASTER OUT_DIR [--check-package PACKAGE_WEIGHTS]   (--check: the trunk file must equal it byte for byte)
"""
import hashlib
import json
import struct
import sys
from pathlib import Path

import torch


def write(path, tensors):
    out = bytearray(b"ARWKVWEIGHTS1")
    out += struct.pack("<I", len(tensors))
    for name, t in tensors:
        a = t.detach().cpu().contiguous().to(torch.float32)
        nb = name.encode("utf-8")
        out += struct.pack("<H", len(nb)) + nb + struct.pack("<B", a.dim())
        out += struct.pack(f"<{a.dim()}I", *a.shape) if a.dim() else b""
        out += a.numpy().astype("<f4").tobytes()
    Path(path).write_bytes(bytes(out))
    return hashlib.sha256(bytes(out)).hexdigest()


def main():
    master, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    sd = torch.load(master, map_location="cpu", weights_only=True)
    trunk = [(k, v) for k, v in sd.items() if not k.startswith("ex08_adapter.")]
    adapter = [(k, v) for k, v in sd.items() if k.startswith("ex08_adapter.")]
    info = {"master": str(master), "master_sha256": hashlib.sha256(master.read_bytes()).hexdigest(),
            "trunk_tensors": len(trunk), "trunk_sha256": write(out / "weights.f32.bin", trunk)}
    if adapter:
        info["adapter_tensors"] = {k: list(v.shape) for k, v in adapter}
        info["adapter_sha256"] = write(out / "ex08_adapter.f32.bin", adapter)
        info["adapter_fc2_absmax"] = float(sd["ex08_adapter.fc2.weight"].abs().max())
    if "--check-package" in sys.argv:
        ref = Path(sys.argv[sys.argv.index("--check-package") + 1]).read_bytes()
        info["trunk_equals_package_bytes"] = (out / "weights.f32.bin").read_bytes() == ref
    (out / "export.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
