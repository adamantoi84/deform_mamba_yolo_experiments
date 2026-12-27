"""Fig. token order revisi (Section V-B): menggantikan fig_token_order.pdf naskah submit (P1, dua checkpoint).

Dua panel per blok deformable: (a) proporsi token yang bergeser, (b) perpindahan rerata dalam baris peta fitur.
Model P1, E4a, G1; rerata 7 seed atas 682 citra val, batang galat sd antar-seed (dipotong di 0 dan 100%).
Sumber: jalur_d1_per_model_blok.csv. Pemakaian: python3 gambar_urutan_token.py <csv> <keluaran.pdf|png>
"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SERI = [("G1", "Official DefMamba scan", "#B5432A", "o", "-", -0.12),
        ("E4a", "DeformSS2D, stabilized", "#2B6CA3", "s", "--", 0.0),
        ("P1", "DeformSS2D (initial reimpl.)", "#6B6B6B", "^", ":", 0.12)]
BARIS = [120, 60, 30, 30, 30, 15, 30, 60, 30, 15]   # H tiap blok, citra val 480x672


def gambar(path):
    d = {(r["model"], int(r["blok"])): r for r in csv.DictReader(open(path, newline=""))}
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
                         "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    fig, ax = plt.subplots(2, 1, figsize=(3.5, 3.9), sharex=True)
    for a, kol, skala, atas in ((ax[0], "moved32", 100, 100), (ax[1], "baris_rerata", 1, None)):
        for m, nama, warna, tanda, garis, geser in SERI:
            for blok in (range(0, 6), range(6, 10)):          # garis putus antara backbone dan neck
                y = [float(d[m, b][f"{kol}_rerata"]) * skala for b in blok]
                s = [float(d[m, b][f"{kol}_sd"]) * skala for b in blok]
                bawah = [min(si, yi) for yi, si in zip(y, s)]
                naik = [min(si, atas - yi) if atas else si for yi, si in zip(y, s)]
                a.errorbar([b + 1 + geser for b in blok], y, yerr=[bawah, naik], color=warna, marker=tanda,
                           ls=garis, ms=3.8, lw=1.1, elinewidth=0.7, label=nama if blok[0] == 0 else None)
        a.axvline(6.5, color="#BBBBBB", lw=0.7)
    ax[0].set_ylabel("Tokens moved (%)")
    ax[0].set_ylim(-5, 106)
    ax[1].set_ylabel("Mean displacement (rows)")
    ax[1].set_ylim(-0.3, 7.1)
    ax[1].set_xticks(range(1, 11), [f"{b}\n{h}" for b, h in zip(range(1, 11), BARIS)])
    ax[1].set_xlim(0.5, 10.5)
    ax[1].set_xlabel("Deformable block (below: rows in its feature map)")
    for a, huruf in zip(ax, "ab"):
        a.text(-0.17, 1.03, huruf, transform=a.transAxes, fontweight="bold", fontsize=9)
    ax[0].text(3.5, 109, "backbone", ha="center", va="bottom", fontsize=7)
    ax[0].text(8.5, 109, "neck", ha="center", va="bottom", fontsize=7)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="upper center", ncol=1, frameon=False,
               bbox_to_anchor=(0.56, 1.0), handlelength=2.6, labelspacing=0.25)
    fig.subplots_adjust(left=0.15, right=0.985, top=0.835, bottom=0.135, hspace=0.16)
    return fig


if __name__ == "__main__":
    f = gambar(sys.argv[1])
    f.savefig(sys.argv[2], dpi=400)
