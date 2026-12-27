"""Varian (P1 atau varian penempatan) vs B2 di set molab grid-fix (steel-pipe val2021), berpasangan per seed 1-7.

Aturan U1-U5 disetujui Beny 25 Nov 2026 05:42 WIB; pasca-hasil untuk B2, P1, dan BackboneOnly seed 1-2,
sebelum hasil untuk run varian lainnya (aturan kerja 5).
  - Delta = varian - B2 molab seed sama (positif = varian lebih baik), mAP50-95 utama, mAP50 selalu dilaporkan.
  - Uji: t berpasangan dua sisi dan Wilcoxon bertanda eksak; per-protokol (pasangan dengan varian sehat)
    dan ITT (semua pasangan, varian kolaps dengan best.pt-nya) dilaporkan berdampingan.
  - Kolaps: kriteria a+b+c terkunci (acuan c = B2 A100 0,5452).
Pakai: python3 -I analisis_varian_vs_b2_molab.py runs_molab.csv <MODEL>   (MODEL: P1, BackboneOnly, NeckOnly, BB-Late, BB-Early, BB-Late-Alt)
Tiap varian diuji terpisah terhadap B2 molab, tanpa koreksi uji berganda (U5).
"""
import csv, sys
import numpy as np
from scipy import stats

rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["run_mode"] == "utama" and r["ulang"] == "1"]
b2 = {int(r["seed"]): r for r in rows if r["model"] == "B2"}
MODEL = sys.argv[2]
p1 = {int(r["seed"]): r for r in rows if r["model"] == MODEL}
seeds = sorted(set(b2) & set(p1))
kp = sum(p1[s]["status_latih"] == "KOLAPS" for s in seeds); kb = sum(b2[s]["status_latih"] == "KOLAPS" for s in seeds)
print(f"pasangan seed: {seeds}; {MODEL} kolaps: {[s for s in seeds if p1[s]['status_latih'] == 'KOLAPS']}")
print(f"kolaps {MODEL} {kp}/{len(seeds)} vs B2 {kb}/{len(seeds)}; Fisher eksak dua sisi p = {stats.fisher_exact([[kp, len(seeds) - kp], [kb, len(seeds) - kb]])[1]:.3f}")

for metr in ("mAP50_95", "mAP50"):
    print(f"\n== {metr} ==")
    for label, ss in (("ITT (semua)", seeds), ("per-protokol (varian sehat)", [s for s in seeds if p1[s]["status_latih"] == "sehat"])):
        a = np.array([float(b2[s][metr]) for s in ss]); b = np.array([float(p1[s][metr]) for s in ss]); d = b - a
        t = stats.ttest_rel(b, a)
        w = stats.wilcoxon(d, alternative="two-sided", method="exact")
        lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d)))
        print(f"{label}: n={len(d)}  B2 {a.mean():.4f} ± {a.std(ddof=1):.4f}  {MODEL} {b.mean():.4f} ± {b.std(ddof=1):.4f}")
        print(f"   Δ per seed {[round(float(x), 4) for x in d]}")
        print(f"   Δ rerata {d.mean():+.4f} ± {d.std(ddof=1):.4f}, CI95 [{lo:+.4f}, {hi:+.4f}]  t={t.statistic:.3f} p={t.pvalue:.4f}  Wilcoxon p={w.pvalue:.4f}  positif {int((d > 0).sum())}/{len(d)}")
