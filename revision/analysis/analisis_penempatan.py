"""Tabel penempatan revisi (Section V-E): lima varian parsial, P1 penuh, dan B2 di set molab, steel-pipe, seed 1-7.

Sumber: tabel "Hasil per run" di molab-gridfix-log.md (best.pt, fp32, 4 desimal). Ulangan seed 1 tidak dipakai.
Aturan U1-U5: Delta = varian - B2 per seed; t berpasangan dan Wilcoxon eksak dua sisi; ITT (semua run) dan
per-protokol (pasangan dengan varian kolaps dibuang); Fisher eksak untuk kolaps; tanpa koreksi uji berganda.
Deskriptif tambahan (pasca-hasil): r Pearson antara jumlah blok deformable dan sd antar-seed.
Pakai: python3 -I analisis_penempatan.py molab-gridfix-log.md [keluaran.csv]
"""
import csv
import re
import sys

import numpy as np
from scipy import stats

VARIAN = [("bb-early", "Backbone early", 2), ("bb-late-alt", "Backbone late, interleaved", 3),
          ("neckonly", "Neck only", 4), ("bb-late", "Backbone late", 4),
          ("backboneonly", "Backbone only", 6), ("p1", "Backbone + neck (full)", 10)]


def ang(x):
    return float(x.strip().replace("−", "-").replace(",", "."))


def muat(path):
    d = {}
    for baris in open(path, encoding="utf-8"):
        m = re.match(r"\|[^|]*\| gfm_([a-z0-9-]+)_seed(\d)( \([^|]*\))? \|([^|]*)\|[^|]*\|([^|]*)\|([^|]*)\|", baris)
        if m:
            k = (m[1], int(m[2]))
            assert k not in d, k
            d[k] = (ang(m[5]), ang(m[6]), "KOLAPS" in m[4])
    return d


def uji(a, b):
    x = np.array(a) - np.array(b)
    lo, hi = stats.t.interval(0.95, len(x) - 1, loc=x.mean(), scale=x.std(ddof=1) / np.sqrt(len(x)))
    return x.mean(), lo, hi, stats.ttest_rel(a, b).pvalue, stats.wilcoxon(x, method="exact").pvalue, int((x > 0).sum()), len(x)


def main():
    d = muat(sys.argv[1])
    S = range(1, 8)
    assert len(d) == 49, len(d)
    kel, jumlah, sds = [], [], []
    b = [d["b2", s] for s in S]
    print("B2", [f"{np.mean([r[i] for r in b]):.4f} ± {np.std([r[i] for r in b], ddof=1):.4f}" for i in (0, 1)])
    jumlah.append(0); sds.append(np.std([r[0] for r in b], ddof=1))
    for kode, nama, blok in VARIAN:
        v = [d[kode, s] for s in S]
        kol = [s for s in S if d[kode, s][2]]
        fis = stats.fisher_exact([[len(kol), 7 - len(kol)], [0, 7]])[1]
        jumlah.append(blok); sds.append(np.std([r[0] for r in v], ddof=1))
        for i, u in ((0, "mAP50_95"), (1, "mAP50")):
            for an, ss in (("ITT", list(S)), ("PP", [s for s in S if s not in kol])):
                if an == "PP" and not kol:
                    continue
                m, lo, hi, pt, pw, pos, n = uji([d[kode, s][i] for s in ss], [d["b2", s][i] for s in ss])
                x = [d[kode, s][i] for s in ss]
                kel.append([nama, blok, u, an, n, f"{np.mean(x):.4f}", f"{np.std(x, ddof=1):.4f}", f"{m:+.4f}",
                            f"{lo:+.4f}", f"{hi:+.4f}", f"{pt:.4f}", f"{pw:.4f}", pos, len(kol), f"{fis:.4f}"])
                print(*kel[-1])
    print("r Pearson blok vs sd antar-seed:", stats.pearsonr(jumlah, sds))
    print("Spearman:", stats.spearmanr(jumlah, sds), np.round(sds, 4))
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", newline="") as f:
            w = csv.writer(f)
            w.writerow("konfigurasi blok ukuran analisis n rerata sd delta ci_lo ci_hi p_t p_wilcoxon positif kolaps fisher".split())
            w.writerows(kel)


if __name__ == "__main__":
    main()
