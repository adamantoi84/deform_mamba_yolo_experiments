"""Geometri kotak SWRD v4 (_acak) untuk Section VI: porsi rasio aspek > 5 dan porsi kotak yang menyentuh tepi jendela.

Jendela persegi, jadi rasio aspek dari koordinat YOLO ternormalisasi = rasio aspek piksel (dicek pada sampel citra).
"Menyentuh tepi": sisi kotak berjarak < 1 piksel (skala 640) dari tepi jendela.
Pakai: python3 -I geometri_swrd_v4.py <dir v4 berisi labels/train dan labels/val>
"""
import sys
from collections import defaultdict
from pathlib import Path

akar = Path(sys.argv[1])
nama = ["porosity", "inclusion", "crack", "undercut", "lack_of_fusion", "lack_of_penetration"]
n, panjang, tepi = defaultdict(int), defaultdict(int), defaultdict(int)
for sp in ("train", "val"):
    for f in (akar / "labels" / sp).glob("*.txt"):
        for b in f.read_text().split("\n"):
            if not b.strip():
                continue
            c, x, y, w, h = b.split()
            c, x, y, w, h = int(c), *map(float, (x, y, w, h))
            for k in ((sp, nama[c]), (sp, "SEMUA"), ("total", nama[c]), ("total", "SEMUA")):
                n[k] += 1
                panjang[k] += max(w, h) / min(w, h) > 5
                e = 1 / 640
                tepi[k] += x - w / 2 < e or y - h / 2 < e or x + w / 2 > 1 - e or y + h / 2 > 1 - e
for k in n:
    print(k, "kotak", n[k], "AR>5", panjang[k], f"{panjang[k]/n[k]:.4f}", "tepi", tepi[k], f"{tepi[k]/n[k]:.4f}")
