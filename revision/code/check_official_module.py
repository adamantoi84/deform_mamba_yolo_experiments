#!/usr/bin/env python3
"""Check that our copy of the official DefMamba deformable-scan module (G1 in the run files) matches the official code
bit for bit when the inputs are single precision.

    python revision/code/check_official_module.py <Mamba-YOLO clone> [--defmamba <DefMamba clone>]

<Mamba-YOLO clone>: github.com/HZAI-ZJNU/Mamba-YOLO at commit 51f7be9 (it is copied, not modified). CPU only; the
compiled selective-scan kernel is replaced by a stub, because the deformable scan does not call it.
--defmamba: also compares the reference text stored in paper2_patch.py with classification/models/utils.py of a
DefMamba clone at commit 3088a34 (github.com/leiyeliu/DefMamba), class by class.

For each of the four kernel sizes (9, 7, 5, 3), three map sizes and two seeds, both modules get the same random weights
and input. The outputs, the scan indices, the gradient of the input and the gradients of all parameters must be
identical (torch.equal), and the scan must differ from the raster order, so that the test exercises the reordering.
"""
import argparse
import ast
import hashlib
import types
from pathlib import Path

import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

from patched_mamba_yolo import prepare

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("mamba_yolo", type=Path)
ap.add_argument("--defmamba", type=Path)
a = ap.parse_args()

pp, _ = prepare(a.mamba_yolo)
assert hashlib.sha256(pp.OFFICIAL_DEFMAMBA_SRC.encode()).hexdigest() == pp.OFFICIAL_DEFMAMBA_SHA256, "reference text changed"

if a.defmamba:
    upstream = (a.defmamba / "classification/models/utils.py").read_text(encoding="utf-8")
    classes = lambda t: {n.name: ast.dump(n) for n in ast.parse(t).body if isinstance(n, ast.ClassDef)}
    ref, off = classes(pp.OFFICIAL_DEFMAMBA_SRC), classes(upstream)
    for name in ref:
        assert ref[name] == off.get(name), f"{name}: reference text differs from the DefMamba clone"
    print(f"reference text: {len(ref)} classes identical to the DefMamba clone")

from ultralytics.nn.modules.deform_ss2d import DeformableScanG1

official = types.ModuleType("defmamba_official")
official.__dict__.update(torch=torch, nn=nn, F=F, einops=einops, trunc_normal_=nn.init.trunc_normal_)
exec(compile(pp.OFFICIAL_DEFMAMBA_SRC, "defmamba_official.py", "exec"), official.__dict__)

rename = lambda k: k.replace("conv_offset.out.", "conv_offset.conv2.")
n = 0
for index, kernel in enumerate((9, 7, 5, 3)):
    for h, w in ((6, 9), (15, 21), (20, 20)):
        for seed in (0, 1):
            torch.manual_seed(100 * index + seed)
            ours, ref = DeformableScanG1(64, kernel), official.DeformableLayer(index=index, embed_dim=64)
            with torch.no_grad():
                for p in ours.parameters():
                    p.normal_()
            ref.load_state_dict({rename(k): v for k, v in ours.state_dict().items()}, strict=True)
            x1 = torch.randn(2, 64, h, w, requires_grad=True)
            x2 = x1.detach().clone().requires_grad_(True)
            (y1, i1), (y2, i2) = ours(x1), ref(x2)
            g = torch.randn_like(y1)
            (y1 * g).sum().backward()
            (y2 * g).sum().backward()
            where = f"kernel {kernel}, map {h}x{w}, seed {seed}"
            assert torch.equal(i1, i2) and torch.equal(y1, y2), f"forward differs: {where}"
            assert torch.equal(x1.grad, x2.grad), f"input gradient differs: {where}"
            grads = {k: p.grad for k, p in ref.named_parameters()}
            for k, p in ours.named_parameters():
                assert torch.equal(p.grad, grads[rename(k)]), f"gradient of {k} differs: {where}"
            assert (i1 != torch.arange(h * w)).any(), f"scan stayed in raster order: {where}"
            n += 1
print(f"OK: {n} cases, outputs, scan indices and all gradients identical")
