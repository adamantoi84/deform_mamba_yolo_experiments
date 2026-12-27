"""
Analisis utama SWRD v4 Paper 2 (R1.7): B2 vs P1, resep studi (SGD lr0 0,002, 150 epoch, tanpa cache), seed 1 sampai 7.
Aturan (swrd-v4-paper2-protokol.md): A1 (ukuran utama mAP50-95 val best.pt, berpasangan per seed; mAP50 dilaporkan),
K1 (kolaps a+b+c, terkunci 16/22 Okt 2026, acuan c = B2 v4 s1 sampai 7), S1 (t berpasangan dua sisi + Wilcoxon eksak,
alpha 0,05, ITT dan per-protokol, Fisher untuk jumlah kolaps, tanpa koreksi perbandingan ganda).
K1 dan S1 adalah draf Claude 28 Nov yang belum disetujui penulis; diterapkan apa adanya (aturan kerja no. 5).

Pakai: python analisis_swrdv4_s1.py <folder hasil_v4> [--keluar ringkasan.csv]
  <folder hasil_v4> berisi folder zip p2v4_kirim yang sudah diekstrak: */v4m_<model>_seed<N>_150ep_lr0.002_nocache/
  {summary.json, results.csv} dan */analysis/per_class_results_swrdv4_molab.csv.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from scipy import stats

TAG = "swrdv4acak_150ep_lr0.002_nocache"
ap = argparse.ArgumentParser()
ap.add_argument("hasil"); ap.add_argument("--keluar", default=None)
a = ap.parse_args()


def cari(model, seed, nama):
    f = glob.glob(os.path.join(a.hasil, "*", f"v4m_{model.lower()}_seed{seed}_150ep_lr0.002_nocache", nama))
    assert len(f) == 1, (model, seed, nama, f)
    return f[0]


def load(p):
    r = pd.read_csv(p, skipinitialspace=True); r.columns = [c.strip() for c in r.columns]
    return r.apply(pd.to_numeric, errors="coerce")


def cls140(r):
    ep = r["epoch"]; e = int(ep[ep <= 140].max())
    return float(r.loc[ep == e, "train/cls_loss"].iloc[0])


SEEDS = range(1, 8)
R = {(m, s): load(cari(m, s, "results.csv")) for m in ("B2", "P1") for s in SEEDS}
S = {(m, s): json.load(open(cari(m, s, "summary.json"))) for m in ("B2", "P1") for s in SEEDS}

# ---- K1 (terkunci): (a) loss LATIH box/cls/dfl NaN/inf; (b) cls ep140 >= 1,5x min ep1-140; (c) cls ep140 >= 1,5x rerata B2
ref_c = float(np.mean([cls140(R["B2", s]) for s in SEEDS]))
rows = []
for (m, s), r in R.items():
    tr = r[["train/box_loss", "train/cls_loss", "train/dfl_loss"]].to_numpy()
    nan_latih = bool((~np.isfinite(tr)).any())
    c = cls140(r); rb = c / float(r.loc[r.epoch <= 140, "train/cls_loss"].min()); rc = c / ref_c
    st = "KOLAPS(a)" if nan_latih else ("KOLAPS(b)" if rb >= 1.5 else ("KOLAPS(c)" if rc >= 1.5 else "sehat"))
    vcols = [k for k in r.columns if k.startswith("val/")]
    vn = r[vcols].isna().any(axis=1)
    rows.append(dict(model=m, seed=s, status_K1=st, rasio_b=round(rb, 3), rasio_c=round(rc, 3), cls_ep140=round(c, 4),
                     n_epoch=len(r), epoch_ganda=int(r.epoch.duplicated().sum()),
                     val_loss_nan_epoch=int(vn.sum()), val_loss_nan_mulai=(int(r.epoch[vn].min()) if vn.any() else None),
                     best_epoch=S[m, s]["epoch_terbaik"], mAP50_95=S[m, s]["mAP50_95"], mAP50=S[m, s]["mAP50"],
                     train_mAP50_95=S[m, s]["train_mAP50_95"]))
T = pd.DataFrame(rows).sort_values(["model", "seed"]).reset_index(drop=True)
assert (T.n_epoch == 150).all() and (T.epoch_ganda == 0).all()

# ---- cek silang angka summary.json vs CSV per kelas kumulatif (baris ALL, split val) dari zip terbaru yang lengkap
pcs = sorted(glob.glob(os.path.join(a.hasil, "*", "analysis", "per_class_results_swrdv4_molab.csv")))
P = None
for f in pcs:
    d = pd.read_csv(f); d = d[(d.dataset == TAG) & (d["class"] == "ALL")]
    if P is None or len(d) > len(P): P = d
for r in T.itertuples():
    q = P[(P.model == r.model) & (P.seed == r.seed)]
    assert len(q) == 1, (r.model, r.seed, len(q))
    assert abs(float(q.mAP50_95.iloc[0]) - r.mAP50_95) < 1e-9 and abs(float(q.mAP50.iloc[0]) - r.mAP50) < 1e-9, (r.model, r.seed)

pd.set_option("display.width", 220)
print(f"Acuan K1 (c): rerata cls_loss ep140 B2 v4 s1-7 = {ref_c:.4f} -> ambang {1.5 * ref_c:.4f}")
print(T.to_string(index=False))
print("Cek silang summary.json = per_class_results (ALL, val): cocok untuk ke-14 run")

B = T[T.model == "B2"].set_index("seed"); Q = T[T.model == "P1"].set_index("seed")
kol_b = int((B.status_K1 != "sehat").sum()); kol_p = int((Q.status_K1 != "sehat").sum())


def uji(metrik, seeds, label):
    d = (Q.loc[seeds, metrik] - B.loc[seeds, metrik]).to_numpy()
    n = len(d); md = d.mean(); sd = d.std(ddof=1)
    t = stats.ttest_rel(Q.loc[seeds, metrik], B.loc[seeds, metrik])
    ci = stats.t.interval(0.95, n - 1, loc=md, scale=sd / np.sqrt(n))
    w = stats.wilcoxon(d, alternative="two-sided", method="exact")
    out = dict(analisis=label, metrik=metrik, n=n, B2_rerata=B.loc[seeds, metrik].mean(), B2_sd=B.loc[seeds, metrik].std(ddof=1),
               P1_rerata=Q.loc[seeds, metrik].mean(), P1_sd=Q.loc[seeds, metrik].std(ddof=1), delta_rerata=md, delta_sd=sd,
               ci95_bawah=ci[0], ci95_atas=ci[1], dz=md / sd, t=t.statistic, p_t=t.pvalue, W=w.statistic, p_wilcoxon=w.pvalue,
               n_negatif=int((d < 0).sum()), delta_per_seed=" / ".join(f"{x:+.4f}" for x in d))
    return out


seeds_all = list(SEEDS)
seeds_pp = [s for s in SEEDS if Q.loc[s, "status_K1"] == "sehat"]
hasil = []
for metrik in ("mAP50_95", "mAP50"):
    hasil.append(uji(metrik, seeds_all, "ITT (7 pasangan)"))
    hasil.append(uji(metrik, seeds_pp, f"per-protokol ({len(seeds_pp)} pasangan, P1 kolaps dibuang)"))
H = pd.DataFrame(hasil)
fis = stats.fisher_exact([[kol_p, 7 - kol_p], [kol_b, 7 - kol_b]])
print(f"\nKolaps K1: P1 {kol_p}/7, B2 {kol_b}/7; Fisher eksak dua sisi p = {fis.pvalue:.4f}")
print(f"Per-protokol = ITT: {seeds_pp == seeds_all}")
with pd.option_context("display.float_format", "{:.4f}".format):
    print("\n=== S1 (analisis utama; mAP50-95 ukuran utama, mAP50 dilaporkan) ===")
    print(H.drop(columns=["delta_per_seed"]).to_string(index=False))
    print(H[["analisis", "metrik", "delta_per_seed"]].to_string(index=False))

# ---- Deskriptif PASCA-HASIL (bukan bagian S1; ditambahkan 3 Des 2026 sesudah melihat hasil): tanpa P1 s6,
# satu-satunya run dengan loss val NaN (sejak epoch 72; best.pt epoch 68). Tidak dipakai untuk kesimpulan.
nan_val = [s for s in SEEDS if Q.loc[s, "val_loss_nan_epoch"] > 0]
if nan_val:
    sens = [s for s in SEEDS if s not in nan_val]
    with pd.option_context("display.float_format", "{:.4f}".format):
        print(f"\n=== PASCA-HASIL, deskriptif: tanpa P1 dengan loss val NaN (seed {nan_val}) ===")
        print(pd.DataFrame([uji(m, sens, f"tanpa seed {nan_val}") for m in ("mAP50_95", "mAP50")]).drop(columns=["delta_per_seed"]).to_string(index=False))

if a.keluar:
    H.assign(fisher_p=fis.pvalue, kolaps_P1=kol_p, kolaps_B2=kol_b, acuan_c=ref_c).to_csv(a.keluar, index=False)
    T.to_csv(os.path.splitext(a.keluar)[0] + "_per_run.csv", index=False)
    print(f"\nditulis: {a.keluar} dan {os.path.splitext(a.keluar)[0]}_per_run.csv")
