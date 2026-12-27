#!/usr/bin/env python3
"""Fig. latensi (V-G), sesi T4 Fase 5c run 2 (keputusan Beny 22 Des 2026: angka lama diganti seluruhnya).

Garis kuadrat terkecil hanya memakai B2 dan tujuh konfigurasi DeformSS2D; modul resmi (G1) digambar sebagai penanda lain
dan tidak ikut garis. Angka yang juga ditulis di naskah di-assert.
Pakai: python3 -I gambar_latensi_revisi.py <latensi_t4_utama.csv> <folder keluaran>
"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BLUE, ORANGE, GRAY, INK, MUTED = "#2a78d6", "#c2410c", "#8d8c88", "#0b0b0b", "#52514e"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})

R = {r["variant"]: (int(r["n_deform"]), float(r["lat_utama_ms"])) for r in csv.DictReader(open(sys.argv[1]))}
FAM = {"B2": ("SS2D baseline", 5, -5, "left"), "BB-Deep": ("backbone deep", 5, -4, "left"),
       "BB-Early": ("backbone early", -3, 7, "right"), "BB-Late-Alt": ("backbone late,\ninterleaved", -5, 7, "right"),
       "BB-Late": ("backbone late", -3, 10, "center"), "NeckOnly": ("neck only", 5, -4, "left"),
       "BackboneOnly": ("backbone only", 5, -4, "left"), "P1": ("DeformSS2D (full)", -6, 4, "right")}
n = np.array([R[v][0] for v in FAM], float); y = np.array([R[v][1] for v in FAM])
f = stats.linregress(n, y)
assert (f"{f.intercept:.2f}", f"{f.slope:.2f}", f"{f.rvalue**2:.2f}") == ("25.54", "1.28", "0.96")
assert (f"{R['B2'][1]:.2f}", f"{R['P1'][1]:.2f}", f"{R['G1'][1]:.2f}") == ("24.93", "38.42", "42.45")

fig, ax = plt.subplots(figsize=(3.5, 2.5))
xx = np.array([-0.3, 10.3])
ax.plot(xx, f.intercept + f.slope * xx, color=GRAY, linewidth=0.9, linestyle=(0, (4, 2)), zorder=1)
ax.scatter(n, y, s=18, color=BLUE, edgecolors="white", linewidths=0.5, zorder=3)
ax.scatter(*R["G1"], s=24, marker="D", color=ORANGE, edgecolors="white", linewidths=0.5, zorder=3)
for v, (nama, dx, dy, ha) in FAM.items():
    ax.annotate(nama, R[v], xytext=(dx, dy), textcoords="offset points", fontsize=7, color=MUTED, ha=ha, va="center", linespacing=0.95)
ax.annotate("official DefMamba scan", R["G1"], xytext=(-6, 0), textcoords="offset points", fontsize=7, color=ORANGE, ha="right", va="center", linespacing=0.95)
ax.text(10.6, 24.0, f"line: {f.intercept:.2f} + {f.slope:.2f}$n$ ms ($R^2$ = {f.rvalue**2:.2f}),\nofficial module not included",
        fontsize=7, color=MUTED, ha="right", va="bottom")
ax.set_xlabel("Number of deformable blocks, $n$"); ax.set_ylabel("Latency (ms)")
ax.set_xticks(range(0, 11, 2)); ax.set_xlim(-0.9, 10.8); ax.set_ylim(23, 44); ax.set_yticks(range(25, 45, 5))
ax.grid(color="#e4e3df", linewidth=0.5); ax.set_axisbelow(True)
os.makedirs(sys.argv[2], exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(sys.argv[2], f"fig_latency.{ext}"), bbox_inches="tight", pad_inches=0.02)
