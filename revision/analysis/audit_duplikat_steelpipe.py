"""A4 / R1.7: audit duplikat dan kebocoran antar-split untuk split resmi steel-pipe (2.726 train, 682 val). Deskriptif.

1. Duplikat persis: sha256 berkas dan sha256 piksel, antar-split dan di dalam split.
2. Sekuens: nama berkas = <sekuens>-<nomor bingkai>.jpg. Untuk tiap citra val: apakah sekuensnya ada di train, dan jarak
   nomor ke bingkai train terdekat dalam sekuens itu.
3. Isi citra: NCC citra high-pass pada semua geseran dengan tumpang-tindih >= 50%. (a) Semua 682 citra val terhadap bingkai
   train terdekat. (b) Sampel acak 60 citra val (seed 2026) terhadap SEMUA citra train, tanpa memakai nama berkas untuk mencari. Citra dikecilkan ke lebar 160 px (rerata area), dikurangi blur Gauss sigma 6 px; energi
   dihitung hanya di daerah tumpang-tindih. Null: val diputar 180 derajat (arah las tetap diagonal sama, isi tak mungkin duplikat).
4. Sidik geometri label: jumlah dan kelas kotak sama serta ukuran tiap kotak berbeda <= 2 px (ukuran asli) dengan bingkai
   train terdekat dalam sekuens yang sama (posisi boleh bergeser).
Pakai: python audit_duplikat_steelpipe.py <folder yolo> <keluaran.csv>     (butuh torch, opencv; CPU, beberapa menit)
"""
import glob, hashlib, os, re, sys
import cv2, numpy as np, pandas as pd, torch

root, out = sys.argv[1], sys.argv[2]
torch.set_num_threads(os.cpu_count())
W, H, PW, PH = 160, 112, 240, 168


def baca(split):
    rows, X = [], []
    for f in sorted(glob.glob(f"{root}/images/{split}/*.jpg")):
        raw = open(f, "rb").read(); im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        stem = os.path.basename(f)[:-4]; m = re.fullmatch(r"(.+?)-?(\d+)", stem); assert m, stem
        sek, no = stem.rsplit("-", 1) if re.search(r"-\d+$", stem) else (m[1], m[2])
        h, w = im.shape
        lab = sorted((int(a[0]), float(a[3]) * w, float(a[4]) * h) for a in
                     (l.split() for l in open(f"{root}/labels/{split}/{stem}.txt")) if a)
        g = cv2.resize(im, (W, round(h * W / w)), interpolation=cv2.INTER_AREA).astype(np.float32)
        g -= cv2.GaussianBlur(g, (0, 0), 6)
        t = np.zeros((H, W), np.float32); k = min(H, g.shape[0]); t[:k] = g[:k]
        rows.append(dict(stem=stem, sek=sek, no=int(no), b=hashlib.sha256(raw).hexdigest(),
                         p=hashlib.sha256(im.tobytes() + str(im.shape).encode()).hexdigest(), lab=lab)); X.append(t)
    return pd.DataFrame(rows), torch.from_numpy(np.stack(X))


T, XT = baca("train2021"); V, XV = baca("val2021")
assert (len(T), len(V)) == (2726, 682)
for n, k in (("berkas", "b"), ("piksel", "p")):
    print(f"1. duplikat {n}: antar-split {V[k].isin(set(T[k])).sum()} citra val; di dalam train {T[k].duplicated().sum()}, val {V[k].duplicated().sum()}")

d = V[V.b.isin(set(T.b))]; peta = {b: (T.stem[i], T.lab[i]) for i, b in zip(T.index, T.b)}
print("   pasangan persis antar-split:", ", ".join(f"{r.stem} = {peta[r.b][0]}" for r in d.itertuples()))
print(f"   labelnya sama persis: {sum(r.lab == peta[r.b][1] for r in d.itertuples())}/{len(d)}")

by = {s: g for s, g in T.groupby("sek")}
print(f"2. sekuens: train {T.sek.nunique()}, val {V.sek.nunique()}, di keduanya {len(set(T.sek) & set(V.sek))}")
V["jarak"] = [int((by[s].no - n).abs().min()) if s in by else -1 for s, n in zip(V.sek, V.no)]
V["tetangga"] = [by[s].index[(by[s].no - n).abs().argmin()] if s in by else -1 for s, n in zip(V.sek, V.no)]
print(f"   val yang sekuensnya ada di train {(V.jarak >= 0).sum()}/682; bingkai train terdekat berjarak 1: {(V.jarak == 1).sum()}, "
      f"<=2: {V.jarak.between(0, 2).sum()}, <=5: {V.jarak.between(0, 5).sum()}, maks {V.jarak.max()}")

f2 = lambda a: torch.fft.rfft2(a, s=(PH, PW)); one = f2(torch.ones(1, H, W))
FT = f2(XT); ET = torch.fft.irfft2(one.conj() * f2(XT ** 2), s=(PH, PW)).clamp_min(1e-3)      # energi b di daerah tumpang-tindih
ov = torch.fft.irfft2(one.conj() * one, s=(PH, PW))[0].round()
dy = torch.fft.fftfreq(PH, 1 / PH).abs()[:, None]; dx = torch.fft.fftfreq(PW, 1 / PW).abs()[None]
sah = (ov >= .5 * W * H) & (dy <= PH - H) & (dx <= PW - W)                                     # geseran tanpa pembungkusan


def ncc(a, idx=slice(None)):                                                                  # a (H, W) terhadap train[idx]
    Fa = f2(a[None]); Ea = torch.fft.irfft2(f2(a[None] ** 2).conj() * one, s=(PH, PW)).clamp_min(1e-3)
    C = torch.fft.irfft2(Fa.conj() * FT[idx], s=(PH, PW)) / torch.sqrt(Ea * ET[idx])
    return C[:, sah].amax(1).numpy()


uji = ncc(XT[5], slice(0, 50)); assert uji.argmax() == 5 and abs(uji[5] - 1) < 1e-3, uji.max()
q = lambda x: f"median {x.median():.3f} (min {x.min():.3f}, p5 {x.quantile(.05):.3f}, p95 {x.quantile(.95):.3f}, maks {x.max():.3f})"
R = V.assign(ncc_tetangga=[ncc(XV[i], [V.tetangga[i]])[0] for i in range(len(V))])
sekT = T.sek.values; hasil = {}
for i in np.random.default_rng(2026).choice(len(V), 60, replace=False):
    c, n, s = ncc(XV[i]), ncc(XV[i].flip(0, 1)), sekT == V.sek[i]
    hasil[i] = dict(ncc_maks=c.max(), cocok=T.stem[c.argmax()], cocok_seksama=bool(s[c.argmax()]), jarak_cocok=abs(int(T.no[c.argmax()]) - V.no[i]),
                    ncc_seklain=c[~s].max(), ncc_null=n.max())
S = pd.DataFrame.from_dict(hasil, orient="index"); R = R.join(S)
print("3a. NCC terhadap bingkai train terdekat, 682 val:", q(R.ncc_tetangga))
print("3b. sampel 60 val, semua train: maks", q(S.ncc_maks)); print("    sekuens lain:", q(S.ncc_seklain)); print("    null (diputar 180):", q(S.ncc_null))
print(f"    pasangan terbaik di sekuens yang sama: {S.cocok_seksama.sum()}/60 (berjarak <=2 bingkai: {(S.cocok_seksama & (S.jarak_cocok <= 2)).sum()}); "
      f"val dengan NCC tetangga > maks null {S.ncc_null.max():.3f}: {(R.ncc_tetangga > S.ncc_null.max()).sum()}/682")


def sama(a, b): return len(a) == len(b) and all(x[0] == y[0] and abs(x[1] - y[1]) <= 2 and abs(x[2] - y[2]) <= 2 for x, y in zip(a, b))
R["label_sama"] = [sama(l, T.lab[t]) for l, t in zip(R.lab, R.tetangga)]
print(f"4. label bingkai train terdekat berkotak sama (kelas, jumlah, ukuran +-2 px): {R.label_sama.sum()}/682")
R.drop(columns=["b", "p", "lab"]).assign(tetangga=T.stem[R.tetangga].values).round(4).to_csv(out, index=False)
