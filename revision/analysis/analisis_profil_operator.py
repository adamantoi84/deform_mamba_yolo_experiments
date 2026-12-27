"""R1.8 (V-G): ringkasan profil per operator Fase 5c run 2 (T4, batch 1, 640, FP32, fuse), deskriptif.

Masukan: folder isi zip p2gf_kirim_latensi5c2_t4.zip (latensi_t4_profil_operator.csv, latensi_t4_utama.csv, latensi_t4_meta.json).
Profil diambil notebook dengan torch.profiler, PROFIL_ITER iterasi per varian (B2, P1, G1), sesudah pengukuran latensi utama
(latensi tidak diukur di bawah profiler). Baris CSV berisi dua tingkat: operator (aten::*, SelectiveScanCore) dan kernel GPU
(nama kernel CUDA/cuDNN). Waktu GPU kernel tidak tumpang tindih (satu stream), jadi:
  - waktu GPU total per citra = jumlah self_device kernel-level;
  - jumlah peluncuran kernel per citra = jumlah calls_per_iter kernel-level;
  - waktu per kelompok operator = jumlah self_device operator-level per kelompok (konvolusi cuDNN tidak tercatat di
    tingkat operator, jadi kelompok ini TIDAK menjumlah ke total GPU).
Selisih latensi terukur (ukuran utama, tanpa profiler) dan waktu GPU total = waktu GPU menunggu (peluncuran dari CPU,
sinkronisasi), dilaporkan deskriptif.

Pakai: python3 -I analisis_profil_operator.py <folder latensi_t4> [keluar.csv]
"""
import csv, json, os, sys
from collections import defaultdict

d = sys.argv[1]
meta = json.load(open(os.path.join(d, "latensi_t4_meta.json")))
assert meta["fase"] == "5c" and meta["run"] == 2 and meta["sesi_sah"] is True, "bukan sesi Fase 5c run 2 yang sah"
lat = {r["variant"]: float(r["lat_utama_ms"])
       for r in csv.DictReader(open(os.path.join(d, "latensi_t4_utama.csv")))}

KELOMPOK = [  # (nama, predikat atas nama operator-level)
    ("selective scan", lambda o: o == "SelectiveScanCore"),
    ("deformable: sampling (grid_sample, bilinear resize of the position table)",
     lambda o: o in ("aten::grid_sampler_2d", "aten::upsample_bilinear2d")),
    ("deformable: ordering (sort/topk, gather, scatter, index)",
     lambda o: o in ("aten::sort", "aten::topk", "aten::gather", "aten::scatter_", "aten::scatter_add_", "aten::index")),
    ("layer norm", lambda o: o == "aten::native_layer_norm"),
    ("depthwise conv", lambda o: o == "aten::_conv_depthwise2d"),
]


def is_operator(op):
    """Operator CPU-side: aten::* dan fungsi autograd kustom (SelectiveScanCore, CrossScan, CrossMerge, DeformablePathTrans*)."""
    return op.startswith("aten::") or op in ("SelectiveScanCore", "CrossScan", "CrossMerge") or op.startswith("DeformablePathTrans")


KERNEL_AWAL = ("void ", "_5x_cudnn", "Memcpy ", "Memset ", "volta_", "turing_", "ampere_", "sm", "cutlass",
               "std::enable_if", "at::native::")


def is_kernel(op):
    """Aktivitas GPU (kernel CUDA/cuDNN/cuBLAS, memcpy/memset). Panggilan runtime cuda* dan penanda profiler bukan kernel."""
    return op.startswith(KERNEL_AWAL) and not op.startswith("aten::")


rows = list(csv.DictReader(open(os.path.join(d, "latensi_t4_profil_operator.csv"))))
lain = sorted({r["op"] for r in rows if not is_operator(r["op"]) and not is_kernel(r["op"])})
print("baris bukan operator/kernel (tidak dihitung):", lain)
out = []
for v in ("B2", "P1", "G1"):
    R = [r for r in rows if r["variant"] == v]
    assert R, v
    ker = [r for r in R if is_kernel(r["op"])]
    opr = [r for r in R if is_operator(r["op"])]
    gpu = sum(float(r["self_device_ms_per_iter"]) for r in ker)
    nk = sum(float(r["calls_per_iter"]) for r in ker)
    cpu = sum(float(r["self_cpu_ms_per_iter"]) for r in opr)
    rec = dict(varian=v, latensi_ms=lat[v], gpu_kernel_ms=gpu, gpu_menganggur_ms=lat[v] - gpu,
               peluncuran_kernel=nk, cpu_operator_ms=cpu)
    for nama, f in KELOMPOK:
        rec[nama] = sum(float(r["self_device_ms_per_iter"]) for r in opr if f(r["op"]))
    out.append(rec)

for r in out:
    print(f"{r['varian']}: latensi {r['latensi_ms']:.2f} ms | GPU kernel {r['gpu_kernel_ms']:.2f} ms | GPU menunggu "
          f"{r['gpu_menganggur_ms']:.2f} ms | kernel {r['peluncuran_kernel']:.0f}/citra | CPU operator {r['cpu_operator_ms']:.2f} ms")
    for nama, _ in KELOMPOK:
        print(f"    {nama}: {r[nama]:.3f} ms")
if len(sys.argv) > 2:
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print("tulis", sys.argv[2])
