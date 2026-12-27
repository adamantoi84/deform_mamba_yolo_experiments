"""Analisis latensi Fase 5c (T4) dari zip notebook `paper2_fase5c*_latensi_g1_t4.ipynb`.

Pakai: python3 -I analisis_latensi_5c.py <p2gf_kirim_latensi5c2_t4.zip> [<keluaran.csv>]

Aturan (ditetapkan sebelum data, `naskah-revisi-arah-hibrida.md` §6 butir 1, Beny 10:52 dan 11:13 WIB 21 Des 2026):
- median per varian per putaran dihitung ulang dari latensi per iterasi (300 iterasi);
- ukuran utama = rerata median putaran 1 dan putaran 2; rasio terhadap B2 dari ukuran utama;
- sesi sah bila |median B2 putaran 2 / putaran 1 - 1| <= 0,05.
Skrip ini menghitung semuanya dari `latensi_t4_per_iterasi.csv` dan membandingkannya dengan CSV/meta notebook.
"""
import io, json, sys, zipfile
import numpy as np
import pandas as pd

URUTAN = ["B2", "BB-Deep", "BB-Early", "BB-Late-Alt", "BB-Late", "NeckOnly", "BackboneOnly", "P1", "G1"]
BATAS_SAH = 0.05

z = zipfile.ZipFile(sys.argv[1])
baca = lambda n: pd.read_csv(io.BytesIO(z.read(f"latensi_t4/{n}")))
it, ut_nb, pp_nb = baca("latensi_t4_per_iterasi.csv"), baca("latensi_t4_utama.csv"), baca("latensi_t4_per_putaran.csv")
meta = json.loads(z.read("latensi_t4/latensi_t4_meta.json"))

assert meta["gpu"].startswith("Tesla T4") and meta["precision"] == "FP32" and meta["batch"] == 1 and meta["imgsz"] == 640
assert set(it.variant) == set(URUTAN) and it.groupby(["variant", "putaran"]).size().eq(meta["repeat"]).all()

med = it.groupby(["variant", "putaran"]).lat_ms.median().unstack()
hasil = pd.DataFrame({"median_p1_ms": med[1], "median_p2_ms": med[2]}).loc[URUTAN]
hasil["lat_utama_ms"] = (hasil.median_p1_ms + hasil.median_p2_ms) / 2
hasil["rasio_p2_p1"] = hasil.median_p2_ms / hasil.median_p1_ms
hasil["slowdown_vs_B2"] = hasil.lat_utama_ms / hasil.loc["B2", "lat_utama_ms"]
hasil["fps_utama"] = 1000.0 / hasil.lat_utama_ms
hasil["tambahan_vs_B2_ms"] = hasil.lat_utama_ms - hasil.loc["B2", "lat_utama_ms"]
rasio_b2 = hasil.loc["B2", "rasio_p2_p1"]
sah = abs(rasio_b2 - 1) <= BATAS_SAH

# cocokkan dengan angka notebook
u = ut_nb.set_index("variant").loc[URUTAN]
for kol in ["median_p1_ms", "median_p2_ms", "lat_utama_ms", "rasio_p2_p1", "slowdown_vs_B2"]:
    assert np.allclose(hasil[kol].values, u[kol].values, rtol=0, atol=1e-9), kol
assert bool(meta["sesi_sah"]) == bool(sah) and abs(meta["rasio_b2_p2_p1"] - rasio_b2) < 1e-12

pd.set_option("display.width", 200)
print(f"Fase 5c run {meta.get('run', 1)}: pemanasan {meta['pemanasan']}, rasio B2 p2/p1 = {rasio_b2:.4f} -> "
      f"{'SESI SAH' if sah else 'SESI TIDAK SAH'}")
print(hasil.round(4).to_string())
g, p, b = (hasil.loc[k, "lat_utama_ms"] for k in ("G1", "P1", "B2"))
print(f"\nG1/B2 {g/b:.4f} | P1/B2 {p/b:.4f} | G1/P1 {g/p:.4f} | G1 - B2 {g-b:+.3f} ms | G1 - P1 {g-p:+.3f} ms")
print("Semua angka cocok dengan CSV dan meta notebook.")
if len(sys.argv) > 2:
    hasil.reset_index(names="variant").to_csv(sys.argv[2], index=False)
    print("Tersimpan:", sys.argv[2])
