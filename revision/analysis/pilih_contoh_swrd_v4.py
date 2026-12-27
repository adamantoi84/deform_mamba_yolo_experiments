"""Kandidat contoh SWRD v4 untuk Fig. dataset panel (b). Aturan sama dengan notebook Fase 15: per kelas, citra val yang memuat
kelas itu diurutkan acak dengan seed 2026, lalu dipilih dari delapan pertama. Lembar kontak: kotak kuning = kelas panel, biru = lain.
Pakai: python pilih_contoh_swrd_v4.py <folder v4> <lembar.png> [kelas=rank ...  keluaran.json]"""
import glob, hashlib, json, os, random, sys
from PIL import Image, ImageDraw
root, png = sys.argv[1], sys.argv[2]
KELAS = ["porosity", "inclusion", "crack", "undercut", "lack of fusion", "lack of penetration"]
L = {}
for f in sorted(glob.glob(f"{root}/labels/val/*.txt")):
    b = [l.split() for l in open(f) if l.strip()]
    if b: L[os.path.basename(f)[:-4]] = [(int(a[0]), *map(float, a[1:])) for a in b]
urut = {}
for c in range(6):
    k = [n for n, b in L.items() if any(x[0] == c for x in b)]; random.Random(2026 + c).shuffle(k); urut[c] = k


def info(n, c):
    p = f"{root}/images/val/{n}.png"; im = Image.open(p); W, H = im.size; s = 640 / max(W, H)
    B = [dict(kelas=KELAS[a[0]], x1=(a[1] - a[3] / 2) * W, y1=(a[2] - a[4] / 2) * H, x2=(a[1] + a[3] / 2) * W, y2=(a[2] + a[4] / 2) * H) for a in L[n]]
    g = max((b for b in B if b["kelas"] == KELAS[c]), key=lambda b: (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]))
    w, h = (g["x2"] - g["x1"]) * s, (g["y2"] - g["y1"]) * s
    return im, dict(id=f"SW4-{KELAS[c].replace(' ', '_')}", dataset="SWRD", kelas=KELAS[c], class_id=c, file=n + ".png", W=W, H=H,
                    sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(), pool=len(urut[c]),
                    kotak_zoom=dict(g, w_in=w, h_in=h, ar=max(w, h) / min(w, h)), semua_kotak=B)


S = Image.new("RGB", (8 * 205, 6 * 220)); d = ImageDraw.Draw(S)
for c in range(6):
    for r, n in enumerate(urut[c][:8]):
        im, i = info(n, c); q = 200 / max(im.size); im = im.convert("RGB").resize((round(i["W"] * q), round(i["H"] * q))); e = ImageDraw.Draw(im)
        for b in i["semua_kotak"]:
            e.rectangle([b["x1"] * q, b["y1"] * q, b["x2"] * q, b["y2"] * q], outline="yellow" if b["kelas"] == KELAS[c] else "deepskyblue")
        S.paste(im, (r * 205, c * 220 + 15)); d.text((r * 205, c * 220 + 2), f"{KELAS[c]} {r + 1} s{i['W']}", fill="white")
S.save(png)
if len(sys.argv) > 3:
    out = sys.argv[-1]; pil = []
    for a in sys.argv[3:-1]:
        c, r = map(int, a.split("=")); assert 1 <= r <= 8; pil.append(dict(info(urut[c][r - 1], c)[1], rank_acak=r))
    assert [p["class_id"] for p in pil] == list(range(6))
    json.dump(dict(split="val", seed="2026 + indeks kelas", imgsz=640, dataset="swrd_v4_balance (_acak)", pilihan=pil), open(out, "w"), indent=1)
