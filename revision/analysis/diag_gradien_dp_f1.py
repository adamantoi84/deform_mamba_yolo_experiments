"""Diagnostik pasca-hasil D2 (18 Des 2026; d2-keluaran-offset-resmi-protokol.md bagian D): norma gradien ke input x lewat
jalur Δp (STE Eq. 9) vs ukuran peta H=W, satu modul DeformableScan (C 64), init P1 (bobot+bias keluaran nol) vs F1 (init
bawaan, tanpa bias); "tanpa jalur Δp" = kanal Δp di-detach. CPU.
Pakai: python diag_gradien_dp_f1.py <klon Mamba-YOLO, commit 51f7be9>
Hasil 18 Des 2026 (CPU): rasio |dL/dx| F1 5,1 / 24,7 / 101,4 / 406,8 untuk H=W 10/20/40/80; P1 1,0 di semua ukuran;
|dL/dW_out| P1 80x80 3,816e6 vs 1,947e3 bila Δp diputus."""
import sys, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from patched_mamba_yolo import prepare
prepare(sys.argv[1])
import ultralytics.nn.modules.deform_ss2d as ds
torch.set_num_threads(1)
C = 64
for H in (10, 20, 40, 80):
    for tag, kw in (("P1", {}), ("F1", dict(offset_out_bias=False, offset_out_init="default"))):
        res = []
        for putus in (False, True):
            torch.manual_seed(0); s = ds.DeformableScan(C, kernel_size=5, **kw)
            if putus:
                s.conv_offset.out.register_forward_hook(lambda m, i, o: torch.cat([o[:, :2], o[:, 2:].detach()], 1))
            torch.manual_seed(1); x = torch.randn(1, C, H, H, requires_grad=True)
            y, idx = s(x)
            torch.manual_seed(2); (y * torch.randn_like(y)).sum().backward()
            gw = s.conv_offset.out.weight.grad.norm().item()
            res.append((x.grad.norm().item(), gw))
        (gx, gw), (gx0, gw0) = res
        print(f"H=W={H:3d} N={H*H:5d} {tag}: |dL/dx| {gx:10.3e}  tanpa jalur Δp {gx0:10.3e}  rasio {gx/gx0:8.1f} | |dL/dW_out| {gw:10.3e} (Δp diputus {gw0:9.3e})", flush=True)
