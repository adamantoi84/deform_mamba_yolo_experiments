"""Fig. per seed (Section V-E): mAP50-95 tiap run, steel-pipe, set molab seed 1-7.

Sumber: molab-gridfix-log.md (B2, varian penempatan, P1) dan summary.json run G1.
Pakai: python3 gambar_per_seed.py molab-gridfix-log.md <dir run berisi gfm_g1_seed*> <keluaran.pdf>
Bila `apply_figure_style`, `check_figure` tersedia (dimuat pemanggil), gaya dan pemeriksaannya dipakai.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analisis_penempatan import muat

BARIS = [("b2", "SS2D baseline (0)"), ("g1", "Official DefMamba scan (10)"), ("bb-early", "Backbone early (2)"),
         ("bb-late-alt", "Backbone late, interl. (3)"), ("neckonly", "Neck only (4)"), ("bb-late", "Backbone late (4)"),
         ("backboneonly", "Backbone only (6)"), ("p1", "DeformSS2D, full (10)")]


def cari(o, kunci):
    if isinstance(o, dict):
        if kunci in o:
            return o[kunci]
        for v in o.values():
            r = cari(v, kunci)
            if r is not None:
                return r


def main(log, dir_run, keluar):
    d = muat(log)
    for s in range(1, 8):
        j = json.loads(next(Path(dir_run).glob(f"gfm_g1_seed{s}_*/summary.json")).read_text())
        d["g1", s] = (float(cari(j, "mAP50_95")), float(cari(j, "mAP50")), False)
    g = [d["g1", s][0] for s in range(1, 8)]
    assert abs(np.mean(g) - 0.5891) < 1e-4 and abs(np.std(g, ddof=1) - 0.0100) < 1e-4, g
    fig, ax = plt.subplots(figsize=(3.5, 2.75), layout="constrained")
    b = [d["b2", s][0] for s in range(1, 8)]
    ax.axvspan(min(b), max(b), color="#E9E8E4", lw=0, zorder=0)
    for i, (k, _) in enumerate(BARIS):
        y0 = len(BARIS) - 1 - i
        warna = {"b2": "#444444", "g1": "#1B7F4B"}.get(k, "#2A78D6")
        v = [d[k, s] for s in range(1, 8)]
        for s, (m, _, kol) in enumerate(v):
            y = y0 + (s - 3) * 0.07
            ax.scatter(m, y, s=13, marker="X" if kol else "o", facecolor="white" if kol else warna,
                       edgecolor="#B3261E" if kol else warna, linewidth=0.8, zorder=3)
        m = np.mean([r[0] for r in v])
        ax.plot([m, m], [y0 - 0.33, y0 + 0.33], color="black", lw=1.4, zorder=4)
    ax.set_yticks(range(len(BARIS)))
    ax.set_yticklabels([n for _, n in BARIS][::-1])
    ax.set_xlabel("mAP$_{50:95}$ (validation)")
    ax.set_xlim(0.38, 0.62)
    ax.set_ylim(-0.6, len(BARIS) - 0.4)
    fig.savefig(keluar)
    return fig


if __name__ == "__main__":
    main(*sys.argv[1:4])
