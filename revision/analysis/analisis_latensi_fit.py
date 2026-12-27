"""V-G: garis kuadrat terkecil latensi vs jumlah blok deformable (DeformSS2D dan varian penempatan), Fase 5c run 2.

G1 (modul resmi) tidak ikut garis (implementasi lain); dilaporkan terpisah. Deskriptif.
Pakai: python3 -I analisis_latensi_fit.py <latensi_t4_utama.csv>
"""
import csv, sys
import numpy as np
from scipy import stats

R = {r["variant"]: r for r in csv.DictReader(open(sys.argv[1]))}
P1FAM = ["B2", "BB-Deep", "BB-Early", "BB-Late-Alt", "BB-Late", "NeckOnly", "BackboneOnly", "P1"]
n = np.array([int(R[v]["n_deform"]) for v in P1FAM], float)
y = np.array([float(R[v]["lat_utama_ms"]) for v in P1FAM])
f = stats.linregress(n, y)
print(f"latensi = {f.intercept:.2f} + {f.slope:.3f} n  (R^2 = {f.rvalue**2:.3f}, {len(n)} konfigurasi)")
for v in P1FAM + ["G1"]:
    print(f"  {v}: n {R[v]['n_deform']}, {float(R[v]['lat_utama_ms']):.2f} ms, x{float(R[v]['slowdown_vs_B2']):.3f}, "
          f"FPS {float(R[v]['fps_utama']):.1f}, throughput {100 / float(R[v]['slowdown_vs_B2']):.1f}% dari B2")
nl, nn = float(R["BB-Late"]["lat_utama_ms"]), float(R["NeckOnly"]["lat_utama_ms"])
print(f"empat blok: backbone (BB-Late) {nl:.2f} vs neck (NeckOnly) {nn:.2f} ms, selisih {nl - nn:.2f} ms")
g, p = float(R["G1"]["lat_utama_ms"]), float(R["P1"]["lat_utama_ms"])
b = float(R["B2"]["lat_utama_ms"])
print(f"G1 - P1 {g - p:+.2f} ms (x{g / p:.3f}); G1 - B2 {g - b:+.2f} ms; per blok G1 {(g - b) / 10:.2f} ms, P1 {(p - b) / 10:.2f} ms")
