"""
SWRD v4 Paper 2: AP per kelas, B2 vs P1, resep studi, seed 1 sampai 7 (swrd-v4-paper2-protokol.md).
  S2 (deskriptif): keenam kelas, rerata ± sd, Δ = P1 − B2 per seed, jumlah seed P1 lebih tinggi. Tanpa uji.
  S3 (EKSPLORATIF, PASCA-HASIL; ditetapkan 3 Des 2026 16:52 WIB sebelum angka per kelas dilihat): kelas memanjang
     crack, lack_of_fusion, lack_of_penetration. t berpasangan dua sisi + Wilcoxon bertanda eksak, alpha 0,05;
     p mentah dan p Holm (3 kelas, per metrik dan per uji). Bukan dasar kesimpulan utama (itu S1).

Pakai: python analisis_swrdv4_kelas.py <per_class_results_swrdv4_molab.csv> [--keluar prefix]
  CSV = salinan kumulatif terbaru (zip P1 seed 7 memuat ke-14 run).
"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats

TAG = "swrdv4acak_150ep_lr0.002_nocache"
KELAS = ["porosity", "inclusion", "crack", "undercut", "lack_of_fusion", "lack_of_penetration"]
MEMANJANG = ["crack", "lack_of_fusion", "lack_of_penetration"]
SEEDS = list(range(1, 8))

ap = argparse.ArgumentParser(); ap.add_argument("csv"); ap.add_argument("--keluar", default=None)
a = ap.parse_args()
d = pd.read_csv(a.csv)
d = d[(d.dataset == TAG) & (d.split == "val")]
assert set(d["class"]) == set(KELAS + ["ALL"]), set(d["class"])
for m in ("B2", "P1"):
    for c in KELAS + ["ALL"]:
        q = d[(d.model == m) & (d["class"] == c)]
        assert sorted(q.seed) == SEEDS and not q.seed.duplicated().any(), (m, c, list(q.seed))


def ambil(m, c, met):
    return d[(d.model == m) & (d["class"] == c)].set_index("seed").loc[SEEDS, met].to_numpy(float)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); k = len(p); adj = np.empty(k); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (k - i) * p[j])); adj[j] = run
    return adj


# ---- S2 deskriptif
rows = []
for met in ("mAP50_95", "mAP50"):
    for c in KELAS:
        b, p = ambil("B2", c, met), ambil("P1", c, met); dd = p - b
        rows.append(dict(metrik=met, kelas=c, memanjang=c in MEMANJANG, B2_rerata=b.mean(), B2_sd=b.std(ddof=1),
                         P1_rerata=p.mean(), P1_sd=p.std(ddof=1), delta_rerata=dd.mean(), delta_sd=dd.std(ddof=1),
                         P1_lebih_tinggi=int((dd > 0).sum()), delta_per_seed=" / ".join(f"{x:+.4f}" for x in dd)))
D = pd.DataFrame(rows)
pd.set_option("display.width", 250)
with pd.option_context("display.float_format", "{:.4f}".format):
    print("=== S2: AP per kelas, val best.pt, 7 seed (deskriptif, tanpa uji) ===")
    print(D.drop(columns=["delta_per_seed"]).to_string(index=False))

# ---- S3 eksploratif
hasil = []
for met in ("mAP50_95", "mAP50"):
    blok = []
    for c in MEMANJANG:
        b, p = ambil("B2", c, met), ambil("P1", c, met); dd = p - b; n = len(dd)
        t = stats.ttest_rel(p, b); w = stats.wilcoxon(dd, alternative="two-sided", method="exact")
        ci = stats.t.interval(0.95, n - 1, loc=dd.mean(), scale=dd.std(ddof=1) / np.sqrt(n))
        blok.append(dict(metrik=met, kelas=c, n=n, delta_rerata=dd.mean(), delta_sd=dd.std(ddof=1), ci95_bawah=ci[0],
                         ci95_atas=ci[1], t=t.statistic, p_t=t.pvalue, W=w.statistic, p_wilcoxon=w.pvalue,
                         P1_lebih_tinggi=int((dd > 0).sum()), delta_per_seed=" / ".join(f"{x:+.4f}" for x in dd)))
    pt = holm([r["p_t"] for r in blok]); pw = holm([r["p_wilcoxon"] for r in blok])
    for r, x, y in zip(blok, pt, pw):
        r["p_t_holm"] = x; r["p_wilcoxon_holm"] = y
    hasil += blok
H = pd.DataFrame(hasil)
with pd.option_context("display.float_format", "{:.4f}".format):
    print("\n=== S3: EKSPLORATIF, PASCA-HASIL; kelas memanjang (Holm atas 3 kelas, per metrik dan per uji) ===")
    print(H.drop(columns=["delta_per_seed"]).to_string(index=False))
    print(H[["metrik", "kelas", "delta_per_seed"]].to_string(index=False))

# cek silang: ALL di CSV ini = rerata yang dipakai S1
print(f"\nCek: ALL mAP50-95 B2 {ambil('B2', 'ALL', 'mAP50_95').mean():.4f}, P1 {ambil('P1', 'ALL', 'mAP50_95').mean():.4f}")
if a.keluar:
    D.to_csv(a.keluar + "_s2_deskriptif.csv", index=False); H.to_csv(a.keluar + "_s3_eksploratif.csv", index=False)
    print("ditulis:", a.keluar + "_s2_deskriptif.csv,", a.keluar + "_s3_eksploratif.csv")
