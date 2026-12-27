"""R1.8: FLOPs per citra (640x640, batch 1) untuk B2, tujuh penempatan DeformSS2D, dan modul DefMamba resmi (G1). CPU, tanpa latih.

Dihitung:
- konvolusi, linear, perkalian matriks: torch.utils.flop_counter.FlopCounterMode (1 perkalian-penjumlahan = 2 FLOP);
- selective scan: 9*L*D*N + L*D (rumus `flops_selective_scan_fn` di kode resmi VMamba, with_D=True), dengan L panjang
  urutan, D lebar total semua jalur, N dimensi state. Diambil dari ukuran argumen kernel di setiap pemanggilan.
TIDAK dihitung: normalisasi, aktivasi, penjumlahan elemen, interpolasi grid_sample, argsort/topk, gather/scatter/indeks.
Untuk operasi jalur deformable yang tidak dihitung, jumlah elemen keluarannya dilaporkan.
Kernel CUDA selective scan diganti stub yang hanya mencatat ukuran dan mengembalikan nol; FLOPs tidak bergantung pada nilai.
Pakai: python hitung_flops.py <repo Mamba-YOLO bersih, commit 51f7be9> <paper2_patch.py> <deform_ss2d.py> <keluaran.csv>
"""
import collections, hashlib, importlib.util, shutil, subprocess, sys, tempfile, types
import pandas as pd
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode

repo, patch, deform, out = sys.argv[1:5]
assert hashlib.sha256(open(patch, "rb").read()).hexdigest().startswith("ee163d3a629ab886"), "patch bukan versi Fase 5c"
assert hashlib.sha256(open(deform, "rb").read()).hexdigest().startswith("675445871a2e4d55"), "deform_ss2d bukan grid-fix"
R = tempfile.mkdtemp() + "/r"; shutil.copytree(repo, R)
subprocess.run(["git", "-C", R, "checkout", "-q", "51f7be9bd5ab907b6f7d2c91bb71ca5a4be063aa", "--", "."], check=True)
sp = importlib.util.spec_from_file_location("pp", patch); pp = importlib.util.module_from_spec(sp); sp.loader.exec_module(pp)
pp.patch_paper2(R, open(deform, encoding="utf-8").read(), R + "/_tanpa_data", workers=8)

SCAN = []
core = types.ModuleType("selective_scan_cuda_core")


def fwd(u, delta, A, B, C, D, *a):
    b, d, L = u.shape; assert A.shape[0] == d
    SCAN.append((9 * b * L * d * A.shape[1] + b * L * d, L, d)); return torch.zeros_like(u), None


core.fwd = fwd; sys.modules["selective_scan_cuda_core"] = core; sys.path.insert(0, R)
from ultralytics.nn.tasks import DetectionModel  # noqa: E402

LAIN = ("grid_sampler", "sort", "topk", "gather", "scatter", "index", "upsample_bicubic", "upsample_bilinear")


class Catat(TorchDispatchMode):
    def __init__(s): super().__init__(); s.n = collections.Counter()
    def __torch_dispatch__(s, f, t, a=(), k=None):
        r = f(*a, **(k or {})); nama = f.__name__.split(".")[0]
        for x in LAIN:
            if nama.startswith(x):
                y = r[0] if isinstance(r, tuple) else r; s.n[x] += y.numel(); break
        return r


KONF = {k: (v["yaml"], v["params"], v["ndef"]) for k, v in pp.MODEL_CONFIG.items()}
KONF["BB-Deep"] = ("DeMamba-YOLO-T-bb-deep.yaml", 5_990_718, 1)
rows = []
for v in ["B2", "BB-Deep", "BB-Early", "BB-Late-Alt", "NeckOnly", "BB-Late", "BackboneOnly", "P1", "G1"]:
    y, par, nd = KONF[v]
    m = DetectionModel(f"{R}/ultralytics/cfg/models/mamba-yolo/{y}", ch=3, nc=8, verbose=False)
    assert sum(p.numel() for p in m.parameters()) == par, v
    m = m.fuse().eval(); x = torch.zeros(1, 3, 640, 640); SCAN.clear(); c = Catat()
    with torch.no_grad(), FlopCounterMode(display=False) as fc, c:
        m(x)
    s = sum(q[0] for q in SCAN); f = fc.get_total_flops()
    rows.append(dict(variant=v, n_deform=nd, params=par, conv_linear_G=f / 1e9, scan_G=s / 1e9, total_G=(f + s) / 1e9, n_scan=len(SCAN),
                     **{f"elemen_{k}_M": c.n[k] / 1e6 for k in LAIN}))
T = pd.DataFrame(rows); T["rasio_B2"] = T.total_G / T.total_G[0]
print(T.round(3).to_string(index=False)); T.round(6).to_csv(out, index=False)
