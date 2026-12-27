"""Patch Paper 2 (Fase 13 grid-fix) ke repo Mamba-YOLO + YAML semua varian + YAML dataset steel-pipe.

Port apa adanya dari Sel 2 (tripwire deform_ss2d.py) dan Sel 4b notebook Colab
`Paper_2_fase_13_rerun_gridfix_steelpipe.ipynb`: patch 1.1-1.4, 2.1, NP-1..NP-4, 3.1-3.3, 4.1, 4.2, 5.1, 6.1,
pembuatan YAML (P1, backbone-only, neck-only, bb-deep, bb-late, bb-early, bb-late-alt, noproj) dan steelpipe.yaml.
Tambahan molab (dicatat, tidak mengubah numerik):
  7.1 HANYA bila os.cpu_count() < jumlah worker yg diminta: build_dataloader Ultralytics tidak lagi memotong jumlah
      worker ke os.cpu_count() (agar aliran augmentasi = run Colab, 8 worker). Di mesin dgn >= 8 CPU tidak dipasang.
Tidak mengimpor torch.
"""
import hashlib
import math
import os
import py_compile
import re
from pathlib import Path

GRIDFIX_SHA256 = "675445871a2e4d55400175ef5f6fda83c90ece651bf818e3f54481bc14a6d9aa"
#   cfed78de317a7781... = PRA-perbaikan (grid & path_ref +0.5 px/token) -> DITOLAK
#   51520b33f9f77f28... = v2 jalur-terbatas (Fase 12)                    -> DITOLAK

STEEL_NAMES = ["air-hole", "bite-edge", "broken-arc", "crack", "dense-gas-hole", "non-fusion", "slag-inclusion", "unfused-hole"]
STEEL_NAMES_NASKAH = ["air-hole", "bite-edge", "broken-arc", "crack", "hollow-bead", "overlap", "slag-inclusion", "unfused"]

# Target params DIHITUNG PADA nc=8 (steel-pipe) = Sel 3 Fase 13 (+ B2 = Mamba-YOLO-T asli, naskah Section IV-B)
MODEL_CONFIG = {
    "B2":           {"yaml": "Mamba-YOLO-T.yaml",                 "params": 5_986_912, "ndef": 0},
    "P1":           {"yaml": "DeMamba-YOLO-T.yaml",               "params": 5_930_869, "ndef": 10},
    "P1-NoProj":    {"yaml": "DeMamba-YOLO-T-noproj.yaml",        "params": 6_329_230, "ndef": 10},
    "BackboneOnly": {"yaml": "DeMamba-YOLO-T-backbone-only.yaml", "params": 5_952_204, "ndef": 6},
    "NeckOnly":     {"yaml": "DeMamba-YOLO-T-neck-only.yaml",     "params": 5_965_577, "ndef": 4},
    "BB-Late":      {"yaml": "DeMamba-YOLO-T-bb-late.yaml",       "params": 5_964_057, "ndef": 4},
    "BB-Early":     {"yaml": "DeMamba-YOLO-T-bb-early.yaml",      "params": 5_975_059, "ndef": 2},
    "BB-Late-Alt":  {"yaml": "DeMamba-YOLO-T-bb-late-alt.yaml",   "params": 5_972_944, "ndef": 3},
}

# D1 (R1.1/R1.2, aturan D6 disetujui 3 Des 2026 18:29 WIB; d1-kontrol-ablasi-protokol.md). Semua varian = 10 blok deformable
# di posisi P1. "scan" = atribut DeformableScan (default = perilaku grid-fix persis). Params dihitung pd nc=8 dan dicek pre-flight.
D1_SPEC = {
    "E1":  dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(lock_spatial=True, lock_path=True)),
    "E2":  dict(mode="k4_vert",    r=1.4, proj=True,  scan=dict()),   # r: grid 0,1 terdekat ke B2 dlm +/-5% (+1,24%), 3 Des
    "E3":  dict(mode="k5_augment", r=1.7, proj=False, scan=dict()),
    "E4a": dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(center_path=True, offset_lr_ratio=0.1, offset_warmup_epochs=5)),
    "E4b": dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(center_path=True, offset_lr_ratio=0.01, offset_warmup_epochs=5)),
    "E4c": dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(center_path=True, offset_lr_ratio=0.01, offset_warmup_epochs=5,
                                                                clamp_path=0.5)),
    "E5":  dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(lock_spatial=True)),
    "E6":  dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(lock_path=True, spatial_px=2.0)),
    # D2 (A8, R1.2; d2-keluaran-offset-resmi-protokol.md): P1 dgn lapisan keluaran jaringan offset spt kode DefMamba resmi
    # (Conv 1x1 TANPA bias, init bawaan PyTorch); selain itu = P1 persis.
    "F1":  dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(offset_out_bias=False, offset_out_init="default")),
    # D3 (A8, R1.2; d3-modul-defmamba-resmi-protokol.md): modul deformable scan DefMamba RESMI (patch D-8: jaringan offset, rpe_table,
    # titik acuan, topk, backward, gabungan /3), kernel per stride spt resmi (ksize [9, 7, 5, 3] utk stride 4/8/16/32).
    "G1":  dict(mode="k3_official", r=2.0, proj=None, scan=dict(), ks="resmi"),   # r 2,0: keputusan K-1 Beny 18 Des 2026 ±06:35 WIB (lebar SSM = B2)
}
D1_PARAMS = {"E1": 5_930_869, "E2": 6_061_351, "E3": 6_215_245, "E4a": 5_930_869, "E4b": 5_930_869, "E4c": 5_930_869,
             "E5": 5_930_869, "E6": 5_930_869, "F1": 5_930_839, "G1": 6_117_316}
for _k, _s in D1_SPEC.items():
    MODEL_CONFIG[_k] = {"yaml": f"DeMamba-YOLO-T-d1-{_k.lower()}.yaml", "params": D1_PARAMS[_k], "ndef": 10, "d1": True}


# D3 G1: kanal argumen YAML P1 -> stride (4/8/16/32) -> ksize resmi DeformableLayer [9, 7, 5, 3][stage]
G1_KS = {128: 9, 256: 7, 512: 5, 1024: 3}


def _d1_names(k, s, base):
    return [f"Deform{base}{k}K{kk}" for kk in (9, 7, 5, 3)] if s.get("ks") == "resmi" else [f"Deform{base}{k}"]


def _d1_block_src():
    """Sumber kelas blok D1 (didefinisikan eksplisit di modul agar checkpoint bisa di-unpickle dgn nama kelasnya)."""
    out = []
    for k, s in D1_SPEC.items():
        for base in ("VSSBlock", "XSSBlock"):
            for nama in _d1_names(k, s, base):
                if s.get("ks") == "resmi":
                    kk = int(nama.rsplit("K", 1)[1])
                    args = f'deform_mode="{s["mode"]}", deform_kernel_size={kk}'
                    doc = f"D3 {k}: modul DefMamba resmi (patch D-8), ksize {kk}, ssm_ratio {s['r']}."
                else:
                    args = f'deform_mode="{s["mode"]}", deform_kernel_size=5, deform_use_proj={s["proj"]}, deform_scan_kwargs={s["scan"]!r}'
                    doc = f'D1 {k}: {s["mode"]}, ssm_ratio {s["r"]}, proj {s["proj"]}, scan {s["scan"]}.'
                out.append(f"\n\nclass {nama}({base}):\n"
                           f'    """{doc}"""\n'
                           f"    SSM_CLASS = partial(DeformSS2D, {args})\n\n"
                           f"    def __init__(self, *args, ssm_ratio=2.0, **kwargs):\n"
                           f"        super().__init__(*args, ssm_ratio={s['r']}, **kwargs)\n")
    return "".join(out)


D1_BLOCKS = [n for k, s in D1_SPEC.items() for b in ("VSSBlock", "XSSBlock") for n in _d1_names(k, s, b)]
D1_XSS = [n for k, s in D1_SPEC.items() for n in _d1_names(k, s, "XSSBlock")]

# D3 G1 (patch D-8): sumber modul resmi yg disisipkan ke deform_ss2d.py, dan salinan VERBATIM 4 kelas resmi (DefMamba commit
# 3088a34, classification/models/utils.py: DeformablePathTrans, ConvOffset, DeformableLayer, DeformableLayerReverse) utk uji
# kesetaraan di pre-flight (verify_g1). sha256 potongan resmi dicek saat impor.
G1_SRC = '\n\n# ============================================================================\n#  D3 (patch D-8): modul deformable scan DefMamba RESMI (varian G1)\n#  Disalin dari github.com/leiyeliu/DefMamba, commit 3088a3434a5584547bb21b8d15abda0aa959d218 (25 Agu 2025):\n#    classification/models/utils.py : DeformablePathTrans, ConvOffset, DeformableLayer, DeformableLayerReverse\n#    classification/models/vmamba.py: _init_weights (Linear trunc_normal std 0,02 + bias 0; LayerNorm 1/0),\n#                                     gabungan x_selective_scan: y = (y0 + flip(y1) + DR(y2, idx)) / 3\n#  Perubahan yang disengaja (hanya teknis, d3-modul-defmamba-resmi-protokol.md):\n#    (1) grid_sample dijalankan di fp32 (x.float(), grid.float()). Di latih AMP hasilnya sama dgn kode resmi (autocast\n#        mempromosikan grid_sample ke tipe terlebar = fp32 krn offset_range resmi fp32); di validasi Ultralytics\n#        (model.half(), tanpa autocast) kode resmi akan crash (Half vs Float).\n#    (2) lapisan keluaran ConvOffset bernama `out` (resmi: `conv2`) agar pemantau latih yg sama dapat membacanya.\n#    (3) kelas turunan DeformableScan (atribut D1 diisi nilai netral) agar pemantau/verifikasi yg sama mengenalinya;\n#        forward, init, dan backward tidak memakai apa pun dari DeformableScan.\n#    (4) bendera `_rekam_rpe` (mati kecuali di mode jalur) utk mencatat |bias rpe| dan |fitur hasil sampling| (D3-4).\n#    (5) keputusan K-3 (Beny 18 Des 2026): titik acuan spasial, acuan jalur, grid kunci rpe, tanh(offset) dan tanh(Δp)\n#        dihitung fp32 (resmi: dtype fitur, = fp16 di AMP; di 160x160 hanya 10,6% acuan jalur yg unik di fp16).\n#        Bila masukan fp32, hasil identik bitwise dgn kode resmi (uji_g1_resmi.py).\n# ============================================================================\n\nimport einops as _einops_g1\n\n\nclass DeformablePathTransG1(torch.autograd.Function):\n    """Salinan persis DeformablePathTrans resmi (forward: topk; backward: aturan gradien resmi)."""\n    @staticmethod\n    def forward(ctx, x, de_index):\n        B, C, N = x.shape\n        _, indices = torch.topk(de_index, k=N, dim=-1, largest=False)\n        x_gathered = torch.gather(x, 2, indices.unsqueeze(1).expand(-1, C, -1)).contiguous()\n        x_out = x_gathered.permute(0, 2, 1).contiguous()\n        ctx.save_for_backward(x, de_index, indices)\n        return x_out, indices\n\n    @staticmethod\n    def backward(ctx, grad_output, grad_indices):\n        x, de_index, indices = ctx.saved_tensors\n        grad_x = torch.zeros_like(x)\n        grad_x.scatter_add_(2, indices.unsqueeze(1).expand(-1, x.shape[1], -1), grad_output.permute(0, 2, 1).contiguous()).contiguous()\n        grad_de_index = (grad_output.permute(0, 2, 1).contiguous()-grad_x).mean(dim=1)\n        grad_de_index = grad_de_index.view_as(de_index)\n        return grad_x, grad_de_index\n\n\nclass ConvOffsetG1(nn.Module):\n    """Salinan persis ConvOffset resmi; conv2 -> out (nama saja)."""\n    def __init__(self, embed_dim, kk, pad_size):\n        super().__init__()\n        self.conv1 = nn.Conv2d(embed_dim, embed_dim, kk, 1, pad_size, groups=embed_dim)\n        self.ca = nn.Sequential(\n                nn.Linear(embed_dim, embed_dim//16),\n                nn.GELU(),\n                nn.Linear(embed_dim//16, embed_dim),\n                nn.Sigmoid()\n                )\n        self.ln = nn.LayerNorm(embed_dim)\n        self.gelu = nn.GELU()\n        self.out = nn.Conv2d(embed_dim, 3, 1, 1, 0, bias=False)\n\n    def forward(self, x):\n        x1 = self.conv1(x)\n        x_c = F.adaptive_avg_pool2d(x, (1, 1))\n        x_c = self.ca(x_c.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)\n        x = x1 * x_c.expand_as(x)\n        x = self.gelu(self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))\n        x = self.out(x)\n        return x\n\n\nclass DeformableScanG1(DeformableScan):\n    """DeformableLayer resmi (kernel = ksize[index] resmi, diberikan langsung sbg kernel_size). forward -> (x (B,N,C), indices)."""\n    official = True\n\n    def __init__(self, embed_dim: int, kernel_size: int = 5):\n        nn.Module.__init__(self)\n        kk = int(kernel_size)\n        pad_size = kk // 2 if kk != 1 else 0\n        self.ksize_g1 = kk\n        self.conv_offset = ConvOffsetG1(embed_dim, kk, pad_size)\n        self.rpe_table = nn.Parameter(\n            torch.zeros(embed_dim, 7, 7)\n        )\n        nn.init.trunc_normal_(self.rpe_table, std=0.01)\n        # init resmi VSSM._init_weights utk Linear/LayerNorm di modul ini (Conv: init bawaan PyTorch)\n        for m in self.conv_offset.modules():\n            if isinstance(m, nn.Linear):\n                nn.init.trunc_normal_(m.weight, std=.02)\n                if m.bias is not None:\n                    nn.init.constant_(m.bias, 0)\n            elif isinstance(m, nn.LayerNorm):\n                nn.init.constant_(m.bias, 0)\n                nn.init.constant_(m.weight, 1.0)\n        # atribut netral agar kode D1 (pemantau, verifikasi, optimizer) memperlakukannya spt P1 tanpa stabilizer\n        self.lock_spatial, self.lock_path, self.spatial_px = False, False, 0.5\n        self.center_path, self.clamp_path = False, None\n        self.offset_lr_ratio, self.offset_warmup_epochs = None, 0\n        self.offset_frozen = False\n        self.offset_out_bias, self.offset_out_init = False, "default"\n\n    @torch.no_grad()\n    def _get_ref_points(self, H_key, W_key, B, dtype, device):\n        ref_y, ref_x = torch.meshgrid(\n            torch.linspace(0.5, H_key - 0.5, H_key, dtype=dtype, device=device),\n            torch.linspace(0.5, W_key - 0.5, W_key, dtype=dtype, device=device),\n            indexing=\'ij\'\n        )\n        ref = torch.stack((ref_y, ref_x), -1)\n        ref[..., 1].div_(W_key - 1.0).mul_(2.0).sub_(1.0)\n        ref[..., 0].div_(H_key - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref[None, ...].expand(B, -1, -1, -1)  # B H W 2\n\n        return ref\n\n    @torch.no_grad()\n    def _get_key_ref_points(self, H, W, B, dtype, device):\n        ref_y, ref_x = torch.meshgrid(\n            torch.linspace(0, H, H, dtype=dtype, device=device),\n            torch.linspace(0, W, W, dtype=dtype, device=device),\n            indexing=\'ij\'\n        )\n        ref = torch.stack((ref_y, ref_x), -1)\n        ref[..., 1].div_(W - 1.0).mul_(2.0).sub_(1.0)\n        ref[..., 0].div_(H - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref[None, ...].expand(B, -1, -1, -1)  # B H W 2\n\n        return ref\n\n    @torch.no_grad()\n    def _get_path_ref_points(self, N, B, dtype, device):\n        ref_path = torch.linspace(0.5, N - 0.5, N, dtype=dtype, device=device),\n        ref_path[0].div_(N - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref_path[0][None, ...].expand(B, -1)  # B H W 1\n        return ref\n\n    def forward(self, x):\n        dtype, device = x.dtype, x.device\n        B, C, H, W = x.size()\n        N = H * W\n\n        offset = self.conv_offset(x).contiguous()  # B 2 Hg Wg\n        offset, de_index = torch.split(offset, [2, 1], dim=1)\n        Hk, Wk = offset.size(2), offset.size(3)\n\n        offset_range = torch.tensor([1.0 / (Hk - 1.0), 1.0 / (Wk - 1.0)], device=device).reshape(1, 2, 1, 1)\n        offset = offset.float().tanh().mul(offset_range)   # perubahan (5): fp32\n\n        offset = _einops_g1.rearrange(offset, \'b p h w -> b h w p\').contiguous()\n        reference = self._get_ref_points(Hk, Wk, B, torch.float32, device)   # perubahan (5): fp32\n\n        de_index = de_index.float().tanh().flatten(1)   # perubahan (5): fp32\n        path_reference = self._get_path_ref_points(N, B, torch.float32, device)   # perubahan (5): fp32\n\n        pos = offset + reference\n\n        path_pos = de_index + path_reference\n\n        with torch.autocast(device_type=device.type, enabled=False):   # perubahan (1): fp32 eksplisit\n            x_sampled = F.grid_sample(\n                input=x.float(),\n                grid=pos[..., (1, 0)].float(),  # y, x -> x, y\n                mode=\'bilinear\', align_corners=True)  # B, C, Hg, Wg\n\n            rpe_table = self.rpe_table.float()\n            rpe_bias = rpe_table[None, ...].expand(B, -1, -1, -1)\n            rpe_bias = F.interpolate(rpe_bias, size=(H, W), mode=\'bilinear\', align_corners=False)\n            key_grid = self._get_key_ref_points(H, W, B, torch.float32, device)   # perubahan (5): fp32\n            displacement = (key_grid - pos) * 0.5\n            pos_bias = F.grid_sample(\n                input=rpe_bias,\n                grid=displacement[..., (1, 0)].float(),\n                mode=\'bilinear\', align_corners=True\n            )\n            if getattr(self, "_rekam_rpe", False):   # D3-4 deskriptif (hanya mode jalur): |bias rpe| dan |fitur hasil sampling|\n                self._rpe_stat = (float(pos_bias.abs().mean()), float(x_sampled.abs().mean()))\n            x = x_sampled + pos_bias\n            x = x.flatten(2)\n            x, indices = DeformablePathTransG1.apply(x, path_pos) #B N C\n        return x, indices\n\n    @staticmethod\n    def reverse_g1(x, indices=None):\n        """Salinan persis DeformableLayerReverse.forward resmi."""\n        x = x.flatten(2)\n        B, C, N = x.size()\n        index_re = torch.zeros_like(indices, device=x.device)\n        index_re.scatter_add_(1, indices, torch.arange(indices.size(-1), device=x.device).unsqueeze(0).expand(indices.size(0), -1))\n        x = torch.gather(x, 2, index_re.unsqueeze(1).expand(-1, C, -1))\n        return x\n'
OFFICIAL_DEFMAMBA_SRC = "class DeformablePathTrans(torch.autograd.Function):\n    @staticmethod\n    def forward(ctx, x, de_index):\n        B, C, N = x.shape\n        _, indices = torch.topk(de_index, k=N, dim=-1, largest=False)\n        x_gathered = torch.gather(x, 2, indices.unsqueeze(1).expand(-1, C, -1)).contiguous()\n        x_out = x_gathered.permute(0, 2, 1).contiguous()\n        ctx.save_for_backward(x, de_index, indices)\n        return x_out, indices\n\n    @staticmethod\n    def backward(ctx, grad_output, grad_indices):\n        x, de_index, indices = ctx.saved_tensors\n        grad_x = torch.zeros_like(x)\n        grad_x.scatter_add_(2, indices.unsqueeze(1).expand(-1, x.shape[1], -1), grad_output.permute(0, 2, 1).contiguous()).contiguous()\n        grad_de_index = (grad_output.permute(0, 2, 1).contiguous()-grad_x).mean(dim=1)\n        grad_de_index = grad_de_index.view_as(de_index)\n        return grad_x, grad_de_index\n\n\nclass ConvOffset(nn.Module):\n    def __init__(self, embed_dim, kk, pad_size):\n        super().__init__()\n        self.conv1 = nn.Conv2d(embed_dim, embed_dim, kk, 1, pad_size, groups=embed_dim)\n        self.ca = nn.Sequential(\n                nn.Linear(embed_dim, embed_dim//16),\n                nn.GELU(),\n                nn.Linear(embed_dim//16, embed_dim),\n                nn.Sigmoid()\n                )\n        self.ln = nn.LayerNorm(embed_dim)\n        self.gelu = nn.GELU()\n        self.conv2 = nn.Conv2d(embed_dim, 3, 1, 1, 0, bias=False)\n\n    def forward(self, x):\n        x1 = self.conv1(x)\n        x_c = F.adaptive_avg_pool2d(x, (1, 1))\n        x_c = self.ca(x_c.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)\n        x = x1 * x_c.expand_as(x)\n        x = self.gelu(self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))\n        x = self.conv2(x)\n        return x\n\n\nclass DeformableLayer(nn.Module):\n    def __init__(\n            self, index=0, embed_dim=192, debug=False, h=0, w=0):\n        super().__init__()\n        self.ksize = [9, 7, 5, 3]\n        self.stride = 1\n        kk = self.ksize[index]\n        pad_size = kk // 2 if kk != 1 else 0\n        self.debug = debug\n        self.conv_offset = ConvOffset(embed_dim, kk, pad_size)\n        self.rpe_table = nn.Parameter(\n            torch.zeros(embed_dim, 7, 7)\n        )\n        trunc_normal_(self.rpe_table, std=0.01)\n\n    @torch.no_grad()\n    def _get_ref_points(self, H_key, W_key, B, dtype, device):\n        ref_y, ref_x = torch.meshgrid(\n            torch.linspace(0.5, H_key - 0.5, H_key, dtype=dtype, device=device),\n            torch.linspace(0.5, W_key - 0.5, W_key, dtype=dtype, device=device),\n            indexing='ij'\n        )\n        ref = torch.stack((ref_y, ref_x), -1)\n        ref[..., 1].div_(W_key - 1.0).mul_(2.0).sub_(1.0)\n        ref[..., 0].div_(H_key - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref[None, ...].expand(B, -1, -1, -1)  # B H W 2\n\n        return ref\n\n    @torch.no_grad()\n    def _get_key_ref_points(self, H, W, B, dtype, device):\n        ref_y, ref_x = torch.meshgrid(\n            torch.linspace(0, H, H, dtype=dtype, device=device),\n            torch.linspace(0, W, W, dtype=dtype, device=device),\n            indexing='ij'\n        )\n        ref = torch.stack((ref_y, ref_x), -1)\n        ref[..., 1].div_(W - 1.0).mul_(2.0).sub_(1.0)\n        ref[..., 0].div_(H - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref[None, ...].expand(B, -1, -1, -1)  # B H W 2\n\n        return ref\n\n    @torch.no_grad()\n    def _get_path_ref_points(self, N, B, dtype, device):\n        ref_path = torch.linspace(0.5, N - 0.5, N, dtype=dtype, device=device),\n        ref_path[0].div_(N - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref_path[0][None, ...].expand(B, -1)  # B H W 1\n        return ref\n\n    @torch.no_grad()\n    def _get_path_key_ref_points(self, N, B, dtype, device):\n        ref_path = torch.linspace(0, N, N, dtype=dtype, device=device),\n        ref_path[0].div_(N - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref_path[0][None, ...].expand(B, -1).flatten(1)  # B H W 1\n        return ref\n\n    @torch.jit.ignore\n    def no_weight_decay_keywords(self):\n        return {'relative_position_bias_table', 'rpe_table'}\n\n    def forward(self, x):\n        dtype, device = x.dtype, x.device\n        B, C, H, W = x.size()\n        N = H * W\n\n        offset = self.conv_offset(x).contiguous()  # B 2 Hg Wg\n        offset, de_index = torch.split(offset, [2, 1], dim=1)\n        Hk, Wk = offset.size(2), offset.size(3)\n\n        offset_range = torch.tensor([1.0 / (Hk - 1.0), 1.0 / (Wk - 1.0)], device=device).reshape(1, 2, 1, 1)\n        offset = offset.tanh().mul(offset_range)\n\n        offset = einops.rearrange(offset, 'b p h w -> b h w p').contiguous()\n        reference = self._get_ref_points(Hk, Wk, B, dtype, device)\n\n        de_index = de_index.tanh().flatten(1)\n        path_reference = self._get_path_ref_points(N, B, dtype, device)\n\n        pos = offset + reference\n\n        path_pos = de_index + path_reference\n\n        x_sampled = F.grid_sample(\n            input=x,\n            grid=pos[..., (1, 0)],  # y, x -> x, y\n            mode='bilinear', align_corners=True)  # B, C, Hg, Wg\n\n        rpe_table = self.rpe_table\n        rpe_bias = rpe_table[None, ...].expand(B, -1, -1, -1)\n        rpe_bias = F.interpolate(rpe_bias, size=(H, W), mode='bilinear', align_corners=False)\n        key_grid = self._get_key_ref_points(H, W, B, dtype, device)\n        displacement = (key_grid - pos) * 0.5\n        pos_bias = F.grid_sample(\n            input=rpe_bias,\n            grid=displacement[..., (1, 0)],\n            mode='bilinear', align_corners=True\n        )\n        x = x_sampled + pos_bias\n        x = x.flatten(2)\n        x, indices = DeformablePathTrans.apply(x, path_pos) #B N C\n        return x, indices\n\n\nclass DeformableLayerReverse(nn.Module):\n    def __init__(self):\n        super().__init__()\n    def forward(self, x, indices=None):\n        x = x.flatten(2)\n        B, C, N = x.size()\n        index_re = torch.zeros_like(indices, device=x.device)\n        index_re.scatter_add_(1, indices, torch.arange(indices.size(-1), device=x.device).unsqueeze(0).expand(indices.size(0), -1))\n        x = torch.gather(x, 2, index_re.unsqueeze(1).expand(-1, C, -1))\n        return x\n"
OFFICIAL_DEFMAMBA_SHA256 = "8d6a99a03df9e6418152720e0978f9620a6a10d0aee4a91a36887c9d577dcc1c"
assert hashlib.sha256(OFFICIAL_DEFMAMBA_SRC.encode()).hexdigest() == OFFICIAL_DEFMAMBA_SHA256


def check_deform_gridfix(path):
    """Tripwire berkas SUMBER deform_ss2d.py (sebelum patch runtime) = Sel 2 Fase 13."""
    raw = open(path, "rb").read()
    sha = hashlib.sha256(raw).hexdigest()
    norm = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
    txt = raw.decode("utf-8", "replace")
    if "linspace(0.5, H - 0.5" in txt or "linspace(0.5, N - 0.5" in txt:
        raise RuntimeError("deform_ss2d.py = versi PRA-PERBAIKAN (grid +0.5 px) -> STOP")
    if "bounded_path_positions" in txt:
        raise RuntimeError("deform_ss2d.py = versi v2 jalur-terbatas (Fase 12), bukan grid-fix -> STOP")
    req = {"STE (x_soft)": "x_soft" in txt, "ssm_ratio=1.4": "ssm_ratio=1.4" in txt,
           "class DeformVSSBlock": "class DeformVSSBlock" in txt and "class DeformXSSBlock" in txt}
    assert all(req.values()), f"deform_ss2d.py bukan versi final: {req}"
    assert GRIDFIX_SHA256 in (sha, norm), f"deform_ss2d.py sha256 {sha[:16]}... BUKAN grid-fix ({GRIDFIX_SHA256[:16]}...) -> STOP"
    return GRIDFIX_SHA256


def _patch(repo, path, subs, log):
    p = Path(repo) / path
    src = p.read_text()
    for old, new, tag in subs:
        if new in src:
            log.append(f"~ {tag}: skip")
            continue
        assert src.count(old) == 1, f"GAGAL {tag}: {src.count(old)}x (harus 1x)"
        src = src.replace(old, new)
        log.append(f"OK {tag}")
    p.write_text(src)


def _swap_positions(text, positions):
    lines = text.split("\n")
    hit = {p: 0 for p in positions}
    for i, line in enumerate(lines):
        stripped = line.rstrip()
        for p in positions:
            if stripped.endswith(f"# {p}") and "VSSBlock" in line and "Deform" not in line:
                lines[i] = line.replace("VSSBlock", "DeformVSSBlock")
                hit[p] += 1
    for p in positions:
        assert hit[p] == 1, f"posisi {p}: ditemukan {hit[p]}x (harus tepat 1x) -- format YAML berubah?"
    return "\n".join(lines)


def patch_paper2(repo, deform_src_text, steel_base, workers=8, cpu_count=None):
    """Tulis deform_ss2d.py, terapkan patch Fase 13, buat YAML varian + steelpipe.yaml. -> (log, steel_yaml, yaml_sha)."""
    repo = Path(repo)
    log = []
    mod = repo / "ultralytics/nn/modules/deform_ss2d.py"
    mod.write_text(deform_src_text)
    check_deform_gridfix(mod)
    src = mod.read_text()
    checks = {"STE (gradien Delta-p)": "x_soft" in src, "ssm_ratio=1.4 (capacity match P1)": "ssm_ratio=1.4" in src,
              "subclass block terdaftar": "class DeformVSSBlock" in src and "class DeformXSSBlock" in src}
    assert all(checks.values()), f"deform_ss2d.py BUKAN versi final: {checks}"

    _patch(repo, "ultralytics/nn/modules/mamba_yolo.py", [
        ("class XSSBlock(nn.Module):\n    def __init__(",
         "class XSSBlock(nn.Module):\n    SSM_CLASS = SS2D\n    def __init__(", "1.1"),
        ("nn.Sequential(*(SS2D(d_model=self.hidden_dim,",
         "nn.Sequential(*(self.SSM_CLASS(d_model=self.hidden_dim,", "1.2"),
        ("class VSSBlock(nn.Module):\n    def __init__(",
         "class VSSBlock(nn.Module):\n    SSM_CLASS = SS2D\n    def __init__(", "1.3"),
        ("            self.op = SS2D(",
         "            self.op = self.SSM_CLASS(", "1.4"),
    ], log)
    _patch(repo, "ultralytics/nn/modules/deform_ss2d.py", [
        ("from .mamba_yolo import SS2D",
         "from .mamba_yolo import SS2D, VSSBlock, XSSBlock", "2.1"),
    ], log)
    # NP-1..NP-4: varian P1-NoProj, diterapkan RUNTIME ke salinan grid-fix (argumen baru default ke perilaku lama)
    _patch(repo, "ultralytics/nn/modules/deform_ss2d.py", [
        ("    def __init__(self, in_ch: int, kernel_size: int):\n"
         "        super().__init__()\n"
         "        pad = kernel_size // 2 if kernel_size > 1 else 0\n"
         "        self.proj = nn.Conv2d(in_ch, in_ch, kernel_size=1)\n",
         "    def __init__(self, in_ch: int, kernel_size: int, use_proj: bool = True):\n"
         "        super().__init__()\n"
         "        pad = kernel_size // 2 if kernel_size > 1 else 0\n"
         "        self.use_proj = use_proj\n"
         "        self.proj = nn.Conv2d(in_ch, in_ch, kernel_size=1) if use_proj else nn.Identity()\n", "NP-1"),
        ("    def __init__(self, embed_dim: int, kernel_size: int = 5):\n"
         "        super().__init__()\n"
         "        self.conv_offset = ConvOffset(embed_dim, kernel_size)\n",
         "    def __init__(self, embed_dim: int, kernel_size: int = 5, use_proj: bool = True):\n"
         "        super().__init__()\n"
         "        self.conv_offset = ConvOffset(embed_dim, kernel_size, use_proj=use_proj)\n", "NP-2"),
        ("                 deform_kernel_size: int = None,\n"
         "                 **kwargs):\n",
         "                 deform_kernel_size: int = None,\n"
         "                 deform_use_proj: bool = True,\n"
         "                 **kwargs):\n", "NP-3a"),
        ("        self.deform_scans = nn.ModuleList([\n"
         "            DeformableScan(d_inner, kernel_size=ks) for _ in range(n_deform)\n"
         "        ])\n",
         "        self.deform_use_proj = deform_use_proj\n"
         "        self.deform_scans = nn.ModuleList([\n"
         "            DeformableScan(d_inner, kernel_size=ks, use_proj=deform_use_proj) for _ in range(n_deform)\n"
         "        ])\n", "NP-3b"),
        ('\nif __name__ == "__main__":',
         '\n\nclass DeformVSSBlockNP(VSSBlock):\n'
         '    """P1-NoProj (backbone): ssm_ratio TETAP dari YAML/VSSBlock (2.0) + ConvOffset tanpa proj.\n'
         '    Total model 6.329.230 params (+5,72% vs B2) -- sengaja di atas toleransi +/-5% (stress test)."""\n'
         '    SSM_CLASS = partial(DeformSS2D, deform_mode="k3_replace", deform_kernel_size=5, deform_use_proj=False)\n'
         '    # TIDAK meng-override __init__ (beda dgn DeformVSSBlock yg memaksa ssm_ratio=1.4)\n'
         '\n\nclass DeformXSSBlockNP(XSSBlock):\n'
         '    """P1-NoProj (neck). Lihat DeformVSSBlockNP."""\n'
         '    SSM_CLASS = partial(DeformSS2D, deform_mode="k3_replace", deform_kernel_size=5, deform_use_proj=False)\n'
         '\n\nif __name__ == "__main__":', "NP-4"),
    ], log)
    # D-1..D-6: kontrol D1 (RUNTIME; semua argumen baru default ke perilaku grid-fix persis, 1.0/(H-1) tetap bitwise sama)
    _patch(repo, "ultralytics/nn/modules/deform_ss2d.py", [
        ("    def __init__(self, embed_dim: int, kernel_size: int = 5, use_proj: bool = True):\n"
         "        super().__init__()\n"
         "        self.conv_offset = ConvOffset(embed_dim, kernel_size, use_proj=use_proj)\n",
         "    def __init__(self, embed_dim: int, kernel_size: int = 5, use_proj: bool = True,\n"
         "                 lock_spatial: bool = False, lock_path: bool = False, spatial_px: float = 0.5,\n"
         "                 center_path: bool = False, clamp_path: float = None,\n"
         "                 offset_lr_ratio: float = None, offset_warmup_epochs: int = 0):\n"
         "        super().__init__()\n"
         "        self.conv_offset = ConvOffset(embed_dim, kernel_size, use_proj=use_proj)\n"
         "        # D1 (patch D-1): kunci offset, batas spasial (px), stabilizer E4; offset_frozen diatur callback warm-up\n"
         "        self.lock_spatial, self.lock_path, self.spatial_px = bool(lock_spatial), bool(lock_path), float(spatial_px)\n"
         "        self.center_path, self.clamp_path = bool(center_path), clamp_path\n"
         "        self.offset_lr_ratio, self.offset_warmup_epochs = offset_lr_ratio, int(offset_warmup_epochs)\n"
         "        self.offset_frozen = False\n", "D-1"),
        ("        spatial_off, path_off = torch.split(offset, [2, 1], dim=1)\n",
         "        spatial_off, path_off = torch.split(offset, [2, 1], dim=1)\n"
         "        # D1 (patch D-2): getattr -> checkpoint lama tanpa atribut = perilaku grid-fix persis\n"
         "        _frz = getattr(self, 'offset_frozen', False)\n"
         "        if getattr(self, 'lock_spatial', False) or _frz:\n"
         "            spatial_off = torch.zeros_like(spatial_off)\n"
         "        if getattr(self, 'lock_path', False) or _frz:\n"
         "            path_off = torch.zeros_like(path_off)\n"
         "        else:\n"
         "            if getattr(self, 'center_path', False):\n"
         "                path_off = path_off - path_off.mean(dim=(2, 3), keepdim=True)\n"
         "            if getattr(self, 'clamp_path', None) is not None:\n"
         "                path_off = path_off.clamp(-self.clamp_path, self.clamp_path)\n"
         "        _s = 2.0 * getattr(self, 'spatial_px', 0.5)\n", "D-2"),
        ("        off_range = torch.tensor([1.0 / max(H - 1, 1), 1.0 / max(W - 1, 1)],\n",
         "        off_range = torch.tensor([_s / max(H - 1, 1), _s / max(W - 1, 1)],\n", "D-3"),
        ('    VALID_MODES = {"k3_replace", "k5_augment", "k4_replace_all"}\n',
         '    VALID_MODES = {"k3_replace", "k5_augment", "k4_replace_all", "k4_vert"}\n', "D-4a"),
        ('        K_map = {"k3_replace": 3, "k5_augment": 5, "k4_replace_all": 4}\n',
         '        K_map = {"k3_replace": 3, "k5_augment": 5, "k4_replace_all": 4, "k4_vert": 4}\n', "D-4b"),
        ("                 deform_use_proj: bool = True,\n"
         "                 **kwargs):\n",
         "                 deform_use_proj: bool = True,\n"
         "                 deform_scan_kwargs: dict = None,\n"
         "                 **kwargs):\n", "D-4c"),
        ('        n_deform = {"k3_replace": 1, "k5_augment": 1, "k4_replace_all": 4}[deform_mode]\n',
         '        n_deform = {"k3_replace": 1, "k5_augment": 1, "k4_replace_all": 4, "k4_vert": 1}[deform_mode]\n', "D-4d"),
        ("            DeformableScan(d_inner, kernel_size=ks, use_proj=deform_use_proj) for _ in range(n_deform)\n",
         "            DeformableScan(d_inner, kernel_size=ks, use_proj=deform_use_proj, **dict(deform_scan_kwargs or {}))\n"
         "            for _ in range(n_deform)\n", "D-4e"),
        ("        elif self.deform_mode == \"k4_replace_all\":\n"
         "            xs_list = []\n",
         "        elif self.deform_mode == \"k4_vert\":\n"
         "            # D1 E2 (patch D-5): row-major, kebalikannya, column-major, deformable\n"
         "            x_fwd = x.flatten(2)\n"
         "            x_bwd = torch.flip(x_fwd, dims=[-1])\n"
         "            x_col = x.transpose(2, 3).flatten(2)\n"
         "            x_def, idx = self.deform_scans[0](x)\n"
         "            xs = torch.stack([x_fwd, x_bwd, x_col, x_def], dim=1)\n"
         "            deform_indices.append((3, idx))\n\n"
         "        elif self.deform_mode == \"k4_replace_all\":\n"
         "            xs_list = []\n", "D-5a"),
        ("        elif self.deform_mode == \"k4_replace_all\":\n"
         "            y_total = torch.zeros(",
         "        elif self.deform_mode == \"k4_vert\":\n"
         "            y_fwd = ys[:, 0]\n"
         "            y_bwd = torch.flip(ys[:, 1], dims=[-1])\n"
         "            y_col = ys[:, 2].reshape(B, C, W, H).transpose(2, 3).reshape(B, C, L)\n"
         "            y_def = DeformableScan.reverse(ys[:, 3], deform_indices[0][1])\n"
         "            return y_fwd + y_bwd + y_col + y_def\n\n"
         "        elif self.deform_mode == \"k4_replace_all\":\n"
         "            y_total = torch.zeros(", "D-5b"),
        ('\n\nif __name__ == "__main__":',
         "\n\n# ===== D1 (patch D-6): blok varian E1-E6 =====" + _d1_block_src() + '\n\nif __name__ == "__main__":', "D-6"),
    ], log)
    # D2 (patch D-7): lapisan keluaran ConvOffset opsional tanpa bias / init bawaan (default = grid-fix persis, termasuk aliran RNG:
    # Conv2d tetap dibuat dgn bias lalu dinolkan spt sumber; hanya F1 memakai bias=False dan tidak dinolkan)
    _patch(repo, "ultralytics/nn/modules/deform_ss2d.py", [
        ("    def __init__(self, in_ch: int, kernel_size: int, use_proj: bool = True):\n",
         "    def __init__(self, in_ch: int, kernel_size: int, use_proj: bool = True, out_bias: bool = True, out_init: str = \"zero\"):\n", "D-7a"),
        ("        self.out = nn.Conv2d(in_ch, 3, kernel_size=1)\n"
         "        # Init offset kecil supaya awal training mirip SS2D\n"
         "        nn.init.zeros_(self.out.weight)\n"
         "        nn.init.zeros_(self.out.bias)\n",
         "        self.out = nn.Conv2d(in_ch, 3, kernel_size=1, bias=bool(out_bias))\n"
         "        # Init offset kecil supaya awal training mirip SS2D\n"
         "        # D2 (patch D-7): out_init \"default\" = init bawaan PyTorch (kode DefMamba resmi), tanpa penolan\n"
         "        assert out_init in (\"zero\", \"default\"), out_init\n"
         "        if out_init == \"zero\":\n"
         "            nn.init.zeros_(self.out.weight)\n"
         "            if self.out.bias is not None:\n"
         "                nn.init.zeros_(self.out.bias)\n", "D-7b"),
        ("                 offset_lr_ratio: float = None, offset_warmup_epochs: int = 0):\n"
         "        super().__init__()\n"
         "        self.conv_offset = ConvOffset(embed_dim, kernel_size, use_proj=use_proj)\n",
         "                 offset_lr_ratio: float = None, offset_warmup_epochs: int = 0,\n"
         "                 offset_out_bias: bool = True, offset_out_init: str = \"zero\"):\n"
         "        super().__init__()\n"
         "        self.conv_offset = ConvOffset(embed_dim, kernel_size, use_proj=use_proj,\n"
         "                                      out_bias=offset_out_bias, out_init=offset_out_init)\n"
         "        self.offset_out_bias, self.offset_out_init = bool(offset_out_bias), str(offset_out_init)\n", "D-7c"),
    ], log)
    # D3 (patch D-8): modul deformable scan DefMamba RESMI (G1). Hanya MENAMBAH mode "k3_official" dan kelasnya; mode lain tidak berubah.
    _patch(repo, "ultralytics/nn/modules/deform_ss2d.py", [
        ('    VALID_MODES = {"k3_replace", "k5_augment", "k4_replace_all", "k4_vert"}\n',
         '    VALID_MODES = {"k3_replace", "k5_augment", "k4_replace_all", "k4_vert", "k3_official"}\n', "D-8a"),
        ('        K_map = {"k3_replace": 3, "k5_augment": 5, "k4_replace_all": 4, "k4_vert": 4}\n',
         '        K_map = {"k3_replace": 3, "k5_augment": 5, "k4_replace_all": 4, "k4_vert": 4, "k3_official": 3}\n', "D-8b"),
        ('        n_deform = {"k3_replace": 1, "k5_augment": 1, "k4_replace_all": 4, "k4_vert": 1}[deform_mode]\n',
         '        n_deform = {"k3_replace": 1, "k5_augment": 1, "k4_replace_all": 4, "k4_vert": 1, "k3_official": 1}[deform_mode]\n'
         '        assert deform_mode != "k3_official" or not deform_scan_kwargs, "k3_official (G1) tidak menerima deform_scan_kwargs"\n', "D-8c"),
        ("            DeformableScan(d_inner, kernel_size=ks, use_proj=deform_use_proj, **dict(deform_scan_kwargs or {}))\n"
         "            for _ in range(n_deform)\n",
         "            (DeformableScanG1(d_inner, kernel_size=ks) if deform_mode == \"k3_official\" else\n"
         "             DeformableScan(d_inner, kernel_size=ks, use_proj=deform_use_proj, **dict(deform_scan_kwargs or {})))\n"
         "            for _ in range(n_deform)\n", "D-8d"),
        ("        elif self.deform_mode == \"k5_augment\":\n"
         "            xs_ss2d = cross_scan_axial(x)\n",
         "        elif self.deform_mode == \"k3_official\":\n"
         "            # D3 G1 (patch D-8): x_selective_scan resmi: xs[:, 2] = DS(x)[0].permute(0, 2, 1), ditulis ke tensor ber-dtype x\n"
         "            x_fwd = x.flatten(2)\n"
         "            x_bwd = torch.flip(x_fwd, dims=[-1])\n"
         "            temp, idx = self.deform_scans[0](x)\n"
         "            xs = torch.stack([x_fwd, x_bwd, temp.permute(0, 2, 1).to(x_fwd.dtype)], dim=1)\n"
         "            deform_indices.append((2, idx))\n\n"
         "        elif self.deform_mode == \"k5_augment\":\n"
         "            xs_ss2d = cross_scan_axial(x)\n", "D-8e"),
        ("        elif self.deform_mode == \"k5_augment\":\n"
         "            y_ss2d = cross_merge_axial(ys[:, :4], H, W)\n",
         "        elif self.deform_mode == \"k3_official\":\n"
         "            # D3 G1 (patch D-8): gabungan resmi (y0 + flip(y1) + DR(y2, idx)) / 3\n"
         "            return (ys[:, 0] + ys[:, 1].flip(dims=[-1]) + DeformableScanG1.reverse_g1(ys[:, 2], deform_indices[0][1])) / 3.\n\n"
         "        elif self.deform_mode == \"k5_augment\":\n"
         "            y_ss2d = cross_merge_axial(ys[:, :4], H, W)\n", "D-8f"),
        ("\n\n# ===== D1 (patch D-6): blok varian E1-E6 =====",
         G1_SRC + "\n\n# ===== D1 (patch D-6): blok varian E1-E6 =====", "D-8g"),
    ], log)
    _patch(repo, "ultralytics/nn/tasks.py", [
        ("    XSSBlock\n)\n",
         "    XSSBlock\n)\nfrom ultralytics.nn.modules.deform_ss2d import DeformVSSBlock, DeformXSSBlock, DeformVSSBlockNP, DeformXSSBlockNP\n", "3.1"),
        ("SimpleStem, VisionClueMerge, VSSBlock, XSSBlock\n        }:",
         "SimpleStem, VisionClueMerge, VSSBlock, XSSBlock, DeformVSSBlock, DeformXSSBlock, DeformVSSBlockNP, DeformXSSBlockNP\n        }:", "3.2"),
        ("RepC3, XSSBlock}:",
         "RepC3, XSSBlock, DeformXSSBlock, DeformXSSBlockNP}:", "3.3"),
        ('            ckpt = torch.load(file, map_location="cpu")\n\n    except ModuleNotFoundError as e:',
         '            ckpt = torch.load(file, map_location="cpu", weights_only=False)\n\n    except ModuleNotFoundError as e:', "4.1"),
        ('        check_requirements(e.name)  # install missing module\n        ckpt = torch.load(file, map_location="cpu")',
         '        check_requirements(e.name)  # install missing module\n        ckpt = torch.load(file, map_location="cpu", weights_only=False)', "4.2"),
    ], log)
    _patch(repo, "ultralytics/nn/tasks.py", [
        ("from ultralytics.nn.modules.deform_ss2d import DeformVSSBlock, DeformXSSBlock, DeformVSSBlockNP, DeformXSSBlockNP\n",
         "from ultralytics.nn.modules.deform_ss2d import DeformVSSBlock, DeformXSSBlock, DeformVSSBlockNP, DeformXSSBlockNP\n"
         f"from ultralytics.nn.modules.deform_ss2d import {', '.join(D1_BLOCKS)}  # D1\n", "D-T1"),
        # nama D1 DIDEPANKAN agar teks baru 3.2/3.3 tetap utuh (patch ulang idempoten)
        ("SimpleStem, VisionClueMerge, VSSBlock, XSSBlock, DeformVSSBlock, DeformXSSBlock, DeformVSSBlockNP, DeformXSSBlockNP\n        }:",
         f"{', '.join(D1_BLOCKS)},\n            SimpleStem, VisionClueMerge, VSSBlock, XSSBlock, DeformVSSBlock, DeformXSSBlock, "
         "DeformVSSBlockNP, DeformXSSBlockNP\n        }:", "D-T2"),
        ("RepC3, XSSBlock, DeformXSSBlock, DeformXSSBlockNP}:",
         f"{', '.join(D1_XSS)}, RepC3, XSSBlock, DeformXSSBlock, DeformXSSBlockNP}}:", "D-T3"),
    ], log)
    # D-O: build_optimizer -> grup ke-4 utk SEMUA parameter jaringan offset bila model punya DeformableScan dgn
    # offset_lr_ratio (E4): lr = lr dasar x rasio, weight_decay 0. Model lain: tidak ada grup ke-4 (perilaku lama).
    _patch(repo, "ultralytics/engine/trainer.py", [
        ("        if name in {\"Adam\", \"Adamax\", \"AdamW\", \"NAdam\", \"RAdam\"}:\n"
         "            optimizer = getattr(optim, name, optim.Adam)(g[2],",
         "        _offm = [m for m in model.modules() if getattr(m, \"offset_lr_ratio\", None) is not None]  # D-O (D1 E4)\n"
         "        _off = []\n"
         "        if _offm:\n"
         "            _rat = {float(m.offset_lr_ratio) for m in _offm}\n"
         "            assert len(_rat) == 1, f\"offset_lr_ratio tidak seragam: {_rat}\"\n"
         "            _rat = _rat.pop()\n"
         "            _seen = set()\n"
         "            for m in _offm:\n"
         "                for p in m.parameters():\n"
         "                    if id(p) not in _seen:\n"
         "                        _seen.add(id(p))\n"
         "                        _off.append(p)\n"
         "            g = tuple([p for p in gi if id(p) not in _seen] for gi in g)\n"
         "        if name in {\"Adam\", \"Adamax\", \"AdamW\", \"NAdam\", \"RAdam\"}:\n"
         "            optimizer = getattr(optim, name, optim.Adam)(g[2],", "D-O1"),
        ("        optimizer.add_param_group({\"params\": g[1], \"weight_decay\": 0.0})  # add g1 (BatchNorm2d weights)\n",
         "        optimizer.add_param_group({\"params\": g[1], \"weight_decay\": 0.0})  # add g1 (BatchNorm2d weights)\n"
         "        if _off:  # D-O (D1 E4): grup ke-4 = jaringan offset, lr x rasio, tanpa weight decay\n"
         "            optimizer.add_param_group({\"params\": _off, \"lr\": lr * _rat, \"weight_decay\": 0.0})\n"
         "            LOGGER.info(f\"D1 E4: grup offset {len(_off)} params, lr {lr * _rat:.3g} (x{_rat}), weight_decay 0\")\n", "D-O2"),
    ], log)
    _patch(repo, "ultralytics/utils/torch_utils.py", [
        ('    x = torch.load(f, map_location=torch.device("cpu"))\n    if "model" not in x:',
         '    x = torch.load(f, map_location=torch.device("cpu"), weights_only=False)\n    if "model" not in x:', "5.1"),
    ], log)

    cfg = repo / "ultralytics/cfg/models/mamba-yolo"
    base_yaml = (cfg / "Mamba-YOLO-T.yaml").read_text()
    y = re.sub(r"\bVSSBlock\b", "DeformVSSBlock", base_yaml)
    y = re.sub(r"\bXSSBlock\b", "DeformXSSBlock", y)
    (cfg / "DeMamba-YOLO-T.yaml").write_text(y)

    split_marker = "# Mamba-YOLO PAFPN"
    idx = base_yaml.find(split_marker)
    assert idx != -1, "penanda split YAML tidak ketemu -- struktur Mamba-YOLO-T.yaml berubah?"
    backbone_part, head_part = base_yaml[:idx], base_yaml[idx:]
    assert "VSSBlock" in backbone_part and "XSSBlock" not in backbone_part
    assert "XSSBlock" in head_part and "VSSBlock" not in head_part
    (cfg / "DeMamba-YOLO-T-backbone-only.yaml").write_text(re.sub(r"\bVSSBlock\b", "DeformVSSBlock", backbone_part) + head_part)
    (cfg / "DeMamba-YOLO-T-neck-only.yaml").write_text(backbone_part + re.sub(r"\bXSSBlock\b", "DeformXSSBlock", head_part))
    for vname, positions in {"bb-deep": [7], "bb-late": [5, 7], "bb-early": [1, 3]}.items():
        (cfg / f"DeMamba-YOLO-T-{vname}.yaml").write_text(_swap_positions(base_yaml, positions))

    _lines = base_yaml.split("\n")
    _t5 = None
    for _i, _l in enumerate(_lines):
        if _l.rstrip().endswith("# 5") and "VSSBlock" in _l and "Deform" not in _l:
            assert _t5 is None, "posisi 5: >1 baris cocok"
            _t5 = _i
    assert _t5 is not None, "posisi 5 tidak ditemukan"
    _dsd = ["  - [-1, 1, DeformVSSBlock, [512]]      # 5a (D)",
            "  - [-1, 1, VSSBlock, [512]]             # 5b (S)",
            "  - [-1, 1, DeformVSSBlock, [512]]      # 5c (D)"]
    _lines = _lines[:_t5] + _dsd + _lines[_t5 + 1:]
    _hit7 = 0
    for _i, _l in enumerate(_lines):
        if _l.rstrip().endswith("# 7") and "VSSBlock" in _l and "Deform" not in _l:
            _lines[_i] = _l.replace("VSSBlock", "DeformVSSBlock")
            _hit7 += 1
    assert _hit7 == 1, f"posisi 7: {_hit7}x"
    _text = "\n".join(_lines)
    for _old, _new in [
        ("  - [[-1, 5], 1, Concat, [1]]  # cat backbone P4",
         "  - [[-1, 7], 1, Concat, [1]]  # cat backbone P4 (geser +2 krn split posisi 5)"),
        ("  - [[-1, 11], 1, Concat, [1]]  # cat head P4",
         "  - [[-1, 13], 1, Concat, [1]]  # cat head P4 (geser +2 krn split posisi 5)"),
        ("  - [[-1, 8], 1, Concat, [1]]  # cat head P5",
         "  - [[-1, 10], 1, Concat, [1]]  # cat head P5 (geser +2 krn split posisi 5)"),
        ("  - [[14, 17, 20], 1, Detect, [nc]]  # Detect(P3, P4, P5)",
         "  - [[16, 19, 22], 1, Detect, [nc]]  # Detect(P3, P4, P5) (geser +2 krn split posisi 5)")]:
        assert _text.count(_old) == 1, f"GAGAL cari saat reindex: {_old!r}"
        _text = _text.replace(_old, _new)
    (cfg / "DeMamba-YOLO-T-bb-late-alt.yaml").write_text(_text)

    _patch(repo, "ultralytics/utils/metrics.py", [
        ("ap = np.trapz(np.interp(x, mrec, mpre), x)",
         "ap = (np.trapezoid if hasattr(np, 'trapezoid') else np.trapz)(np.interp(x, mrec, mpre), x)", "6.1"),
    ], log)

    _y = (cfg / "DeMamba-YOLO-T.yaml").read_text()
    assert _y.count("DeformVSSBlock") == 4 and _y.count("DeformXSSBlock") == 4, "YAML P1 tak terduga"
    _y = re.sub(r"\bDeformVSSBlock\b", "DeformVSSBlockNP", _y)
    _y = re.sub(r"\bDeformXSSBlock\b", "DeformXSSBlockNP", _y)
    (cfg / "DeMamba-YOLO-T-noproj.yaml").write_text(_y)

    # D1: YAML = YAML P1 dgn nama blok varian (10 blok, posisi P1)
    _y = (cfg / "DeMamba-YOLO-T.yaml").read_text()
    for _k, _sp in D1_SPEC.items():
        if _sp.get("ks") == "resmi":   # D3 G1: kelas per ksize resmi dipilih dari kanal argumen YAML (= stride)
            _yk = re.sub(r"\b(Deform[VX]SSBlock), \[(\d+)\]",
                         lambda mt, _k=_k: f"{mt.group(1)}{_k}K{G1_KS[int(mt.group(2))]}, [{mt.group(2)}]", _y)
            assert sum(_yk.count(f"Deform{b}{_k}K") for b in ("VSSBlock", "XSSBlock")) == 8, "YAML G1 tak terduga"
        else:
            _yk = re.sub(r"\bDeformVSSBlock\b", f"DeformVSSBlock{_k}", _y)
            _yk = re.sub(r"\bDeformXSSBlock\b", f"DeformXSSBlock{_k}", _yk)
            assert _yk.count(f"DeformVSSBlock{_k}") == 4 and _yk.count(f"DeformXSSBlock{_k}") == 4
        (cfg / MODEL_CONFIG[_k]["yaml"]).write_text(_yk)

    # 7.1 (molab): jumlah worker dataloader TIDAK dipotong ke os.cpu_count() bila CPU < worker yg diminta
    cpu = os.cpu_count() if cpu_count is None else cpu_count
    if cpu < workers:
        _patch(repo, "ultralytics/data/build.py", [
            ("    nw = min(os.cpu_count() // max(nd, 1), workers)  # number of workers",
             f"    nw = min(max(os.cpu_count(), {int(workers)}) // max(nd, 1), workers)  # number of workers (patch 7.1 molab)", "7.1"),
        ], log)
    else:
        log.append(f"- 7.1 tidak perlu (os.cpu_count() {cpu} >= {workers} worker)")

    import yaml as _yaml
    steel_yaml = repo / "ultralytics/cfg/datasets/steelpipe.yaml"
    with open(steel_yaml, "w") as _f:
        _yaml.safe_dump({"path": str(steel_base), "train": "images/train2021", "val": "images/val2021",
                         "nc": 8, "names": STEEL_NAMES}, _f, sort_keys=False, allow_unicode=True)

    for f in ["ultralytics/nn/modules/mamba_yolo.py", "ultralytics/nn/modules/deform_ss2d.py", "ultralytics/nn/tasks.py",
              "ultralytics/utils/torch_utils.py", "ultralytics/utils/metrics.py", "ultralytics/data/build.py",
              "ultralytics/engine/trainer.py"]:
        py_compile.compile(str(repo / f), doraise=True)
    yaml_sha = {v["yaml"]: hashlib.sha256((cfg / v["yaml"]).read_bytes()).hexdigest() for v in MODEL_CONFIG.values()}
    return log, str(steel_yaml), yaml_sha


def dataset_fingerprint(base):
    """sha256 atas daftar terurut (split/nama berkas, sha256 isi) citra + label steel-pipe -> membandingkan salinan data."""
    h = hashlib.sha256()
    n = 0
    for sub in ("images/train2021", "images/val2021", "labels/train2021", "labels/val2021"):
        d = Path(base) / sub
        for p in sorted(d.iterdir()):
            if p.is_file() and not p.name.endswith(".cache"):
                h.update(f"{sub}/{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
                n += 1
    return h.hexdigest(), n


def cache_bytes(base, split, imgsz=640):
    """Perkiraan byte cache RAM Ultralytics (citra di-resize sisi panjang -> imgsz, BGR uint8) dari header citra."""
    from PIL import Image
    tot, n = 0, 0
    for p in sorted((Path(base) / "images" / split).iterdir()):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        with Image.open(p) as im:
            w0, h0 = im.size
        r = imgsz / max(h0, w0)
        w, h = (min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz)) if r != 1 else (w0, h0)
        tot += w * h * 3
        n += 1
    return tot, n
