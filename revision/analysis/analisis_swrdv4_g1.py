"""
D4 (d4-g1-swrdv4-protokol.md): modul deformable scan resmi (G1) di SWRD v4 `_acak`, resep studi, seed 1 sampai 7.
Dibuat 21 Des 2026, SEBELUM hasil G1 v4 pertama; aturan D4 diterapkan apa adanya.
  D4-3 kolaps = K1 v4: (a) loss LATIH box/cls/dfl NaN/inf; (b) cls ep140 >= 1,5x min ep1-140;
       (c) cls ep140 >= 1,5x rerata cls ep140 B2 v4 s1-7 (dihitung ulang dari results.csv B2). Loss val NaN bukan kolaps.
  D4-4 utama: G1 - B2, mAP50-95 val best.pt (summary.json, evaluasi fp32), 7 pasangan; mAP50 dilaporkan.
       Sekunder: G1 - P1. t berpasangan dua sisi + Wilcoxon eksak, alpha 0,05, ITT dan per-protokol, Fisher utk kolaps,
       tanpa koreksi perbandingan ganda.
  D4-5 tafsir G1 - B2 dari CI95 t, ITT: memuat nol / seluruhnya < 0 / seluruhnya > 0 (dicetak, tidak ditafsir di sini).
  D4-7 S2 per kelas deskriptif (G1, B2, P1); S3 eksploratif G1 - B2 di crack, lack_of_fusion, lack_of_penetration
       (AP50-95 utama, AP50 dilaporkan; t + Wilcoxon; p mentah + Holm atas 3 kelas, per metrik dan per uji).
  D4-9 deskriptif: def0_moved_fp32 di epoch terbaik (monitor.csv), ambang aktif D6-6 >= 0,10.

Pakai: python3 -I analisis_swrdv4_g1.py <folder hasil_v4> [--keluar prefix]
  <folder hasil_v4>: zip p2v4_kirim yang sudah diekstrak: */v4m_<model>_seed<N>_150ep_lr0.002_nocache/{summary.json,
  results.csv, monitor.csv} dan */analysis/per_class_results_swrdv4_molab.csv (dipakai salinan dgn baris terbanyak).
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
from scipy import stats

TAG = "swrdv4acak_150ep_lr0.002_nocache"
MODELS = ("B2", "P1", "G1")
SEEDS = list(range(1, 8))
KELAS = ["porosity", "inclusion", "crack", "undercut", "lack_of_fusion", "lack_of_penetration"]
MEMANJANG = ["crack", "lack_of_fusion", "lack_of_penetration"]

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


R = {(m, s): load(cari(m, s, "results.csv")) for m in MODELS for s in SEEDS}
S = {(m, s): json.load(open(cari(m, s, "summary.json"))) for m in MODELS for s in SEEDS}
for (m, s), j in S.items():
    assert j["model"] == m and j["seed"] == s and j["resep"] == "studi" and abs(j["lr0"] - 0.002) < 1e-12, (m, s)
    assert j["epochs"] == 150 and j["cache"] is False, (m, s)
    if m == "G1":
        assert j["yaml_sha256"].startswith("d134ba47") and j["config"] == "DeMamba-YOLO-T-d1-g1.yaml", (m, s)
        u = j["preflight"]["g1_uji"]["uji_resmi"]
        assert u["forward_sama"] and u["backward_sama"], (m, s, u)

# ---- K1 (D4-3)
ref_c = float(np.mean([cls140(R["B2", s]) for s in SEEDS]))
rows = []
for (m, s), r in R.items():
    tr = r[["train/box_loss", "train/cls_loss", "train/dfl_loss"]].to_numpy()
    nan_latih = bool((~np.isfinite(tr)).any())
    c = cls140(r); rb = c / float(r.loc[r.epoch <= 140, "train/cls_loss"].min()); rc = c / ref_c
    st = "KOLAPS(a)" if nan_latih else ("KOLAPS(b)" if rb >= 1.5 else ("KOLAPS(c)" if rc >= 1.5 else "sehat"))
    vn = r[[k for k in r.columns if k.startswith("val/")]].isna().any(axis=1)
    be = S[m, s]["epoch_terbaik"]
    mv = None
    if m != "B2":
        mon = load(cari(m, s, "monitor.csv")).drop_duplicates("epoch", keep="last").set_index("epoch")
        mv = float(mon.loc[be, "def0_moved_fp32"]) if be in mon.index else None
    rows.append(dict(model=m, seed=s, status_K1=st, rasio_b=round(rb, 3), rasio_c=round(rc, 3), cls_ep140=round(c, 4),
                     n_epoch=len(r), epoch_ganda=int(r.epoch.duplicated().sum()), val_loss_nan_epoch=int(vn.sum()),
                     best_epoch=be, def0_moved_best=mv, mAP50_95=S[m, s]["mAP50_95"], mAP50=S[m, s]["mAP50"],
                     train_mAP50_95=S[m, s]["train_mAP50_95"]))
T = pd.DataFrame(rows).sort_values(["model", "seed"]).reset_index(drop=True)
assert (T.n_epoch == 150).all() and (T.epoch_ganda == 0).all()

# ---- per kelas kumulatif (salinan dgn baris terbanyak); cek silang ALL = summary.json
P = None
for f in sorted(glob.glob(os.path.join(a.hasil, "*", "analysis", "per_class_results_swrdv4_molab.csv"))):
    d = pd.read_csv(f); d = d[(d.dataset == TAG) & (d.split == "val")]
    if P is None or len(d) > len(P):
        P = d
for r in T.itertuples():
    q = P[(P.model == r.model) & (P.seed == r.seed) & (P["class"] == "ALL")]
    assert len(q) == 1, (r.model, r.seed, len(q))
    assert abs(float(q.mAP50_95.iloc[0]) - r.mAP50_95) < 1e-9 and abs(float(q.mAP50.iloc[0]) - r.mAP50) < 1e-9, (r.model, r.seed)

pd.set_option("display.width", 250)
print(f"Acuan K1 (c): rerata cls_loss ep140 B2 v4 s1-7 = {ref_c:.4f} -> ambang {1.5 * ref_c:.4f}")
print(T.to_string(index=False))
print("Cek silang summary.json = per_class_results (ALL, val): cocok untuk ke-21 run")
M = {m: T[T.model == m].set_index("seed") for m in MODELS}
kol = {m: int((M[m].status_K1 != "sehat").sum()) for m in MODELS}


def uji(x, y, metrik, seeds, label):
    A_, B_ = M[x].loc[seeds, metrik], M[y].loc[seeds, metrik]
    d = (A_ - B_).to_numpy(); n = len(d); md = d.mean(); sd = d.std(ddof=1)
    t = stats.ttest_rel(A_, B_)
    ci = stats.t.interval(0.95, n - 1, loc=md, scale=sd / np.sqrt(n))
    w = stats.wilcoxon(d, alternative="two-sided", method="exact")
    tafsir = "memuat nol" if ci[0] <= 0 <= ci[1] else ("seluruhnya < 0" if ci[1] < 0 else "seluruhnya > 0")
    return dict(perbandingan=f"{x} - {y}", analisis=label, metrik=metrik, n=n, rerata_1=A_.mean(), sd_1=A_.std(ddof=1),
                rerata_2=B_.mean(), sd_2=B_.std(ddof=1), delta_rerata=md, delta_sd=sd, ci95_bawah=ci[0], ci95_atas=ci[1],
                t=t.statistic, p_t=t.pvalue, W=w.statistic, p_wilcoxon=w.pvalue, n_positif=int((d > 0).sum()),
                ci95_thd_nol=tafsir, delta_per_seed=" / ".join(f"{v:+.4f}" for v in d))


hasil, fisher = [], {}
for x, y, peran in (("G1", "B2", "UTAMA"), ("G1", "P1", "sekunder")):
    pp_ = [s for s in SEEDS if M[x].loc[s, "status_K1"] == "sehat" and M[y].loc[s, "status_K1"] == "sehat"]
    for metrik in ("mAP50_95", "mAP50"):
        hasil.append(dict(uji(x, y, metrik, SEEDS, "ITT (7 pasangan)"), peran=peran))
        if len(pp_) >= 3:
            hasil.append(dict(uji(x, y, metrik, pp_, f"per-protokol ({len(pp_)} pasangan)"), peran=peran))
    fisher[f"{x}-{y}"] = stats.fisher_exact([[kol[x], 7 - kol[x]], [kol[y], 7 - kol[y]]]).pvalue
H = pd.DataFrame(hasil)
print(f"\nKolaps K1: " + ", ".join(f"{m} {kol[m]}/7" for m in MODELS) + "; Fisher " +
      ", ".join(f"{k} p = {v:.4f}" for k, v in fisher.items()))
mv = M["G1"]["def0_moved_best"].astype(float)   # None (epoch terbaik tidak ada di monitor) -> NaN, tidak dihitung aktif
print(f"D4-9 (deskriptif): def0_moved_fp32 epoch terbaik G1 per seed {[round(v, 4) if v is not None else None for v in mv]}; "
      f"aktif (>= 0,10) {int((mv >= 0.10).sum())}/7")
with pd.option_context("display.float_format", "{:.4f}".format):
    print("\n=== D4-4 (mAP50-95 ukuran utama, mAP50 dilaporkan; G1 - B2 utama, G1 - P1 sekunder) ===")
    print(H.drop(columns=["delta_per_seed"]).to_string(index=False))
    print(H[["perbandingan", "analisis", "metrik", "delta_per_seed"]].to_string(index=False))
    u = H[(H.perbandingan == "G1 - B2") & (H.metrik == "mAP50_95") & (H.analisis.str.startswith("ITT"))].iloc[0]
    print(f"\nD4-5: CI95 G1 - B2 (ITT, mAP50-95) [{u.ci95_bawah:+.4f}, {u.ci95_atas:+.4f}] -> {u.ci95_thd_nol}")

# ---- D4-7: S2 deskriptif dan S3 eksploratif (G1 - B2)
for m in MODELS:
    for c in KELAS:
        q = P[(P.model == m) & (P["class"] == c)]
        assert sorted(q.seed) == SEEDS and not q.seed.duplicated().any(), (m, c, list(q.seed))


def ambil(m, c, met):
    return P[(P.model == m) & (P["class"] == c)].set_index("seed").loc[SEEDS, met].to_numpy(float)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); k = len(p); adj = np.empty(k); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (k - i) * p[j])); adj[j] = run
    return adj


D = pd.DataFrame([dict(metrik=met, kelas=c, B2=ambil("B2", c, met).mean(), P1=ambil("P1", c, met).mean(),
                       G1=ambil("G1", c, met).mean(), G1_minus_B2=(ambil("G1", c, met) - ambil("B2", c, met)).mean(),
                       G1_lebih_tinggi_dari_B2=int((ambil("G1", c, met) > ambil("B2", c, met)).sum()))
                  for met in ("mAP50_95", "mAP50") for c in KELAS])
S3 = []
for met in ("mAP50_95", "mAP50"):
    blok = []
    for c in MEMANJANG:
        g, b = ambil("G1", c, met), ambil("B2", c, met); dd = g - b; n = len(dd)
        t = stats.ttest_rel(g, b); w = stats.wilcoxon(dd, alternative="two-sided", method="exact")
        ci = stats.t.interval(0.95, n - 1, loc=dd.mean(), scale=dd.std(ddof=1) / np.sqrt(n))
        blok.append(dict(metrik=met, kelas=c, n=n, delta_rerata=dd.mean(), delta_sd=dd.std(ddof=1), ci95_bawah=ci[0],
                         ci95_atas=ci[1], p_t=t.pvalue, p_wilcoxon=w.pvalue, G1_lebih_tinggi=int((dd > 0).sum())))
    for r, x, y in zip(blok, holm([r["p_t"] for r in blok]), holm([r["p_wilcoxon"] for r in blok])):
        r["p_t_holm"] = x; r["p_wilcoxon_holm"] = y
    S3 += blok
S3 = pd.DataFrame(S3)
with pd.option_context("display.float_format", "{:.4f}".format):
    print("\n=== D4-7 S2: AP per kelas, rerata 7 seed (deskriptif) ===")
    print(D.to_string(index=False))
    print("\n=== D4-7 S3: EKSPLORATIF, G1 - B2, kelas memanjang (Holm atas 3 kelas) ===")
    print(S3.to_string(index=False))

if a.keluar:
    H.assign(acuan_c=ref_c, **{f"fisher_{k}": v for k, v in fisher.items()}).to_csv(a.keluar + "_uji.csv", index=False)
    T.to_csv(a.keluar + "_per_run.csv", index=False)
    D.to_csv(a.keluar + "_s2.csv", index=False); S3.to_csv(a.keluar + "_s3.csv", index=False)
    print(f"\nditulis: {a.keluar}_uji.csv, _per_run.csv, _s2.csv, _s3.csv")
