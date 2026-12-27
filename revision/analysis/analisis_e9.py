"""E9 (R1.4, R2.5): pencarian lr0 setara B2 vs P1 di steel-pipe (molab grid-fix), seed 1-7.

Aturan E9-1 sampai E9-8 disetujui Beny 3 Des 2026 17:04 WIB, sebelum run E9 pertama
(`e9-pencarian-lr-protokol.md`). Skrip ini menerapkannya apa adanya:
  E9-4  lr0 terbaik per model = rerata val mAP50-95 best.pt tertinggi atas 7 seed, run kolaps ikut (ITT);
        seri dalam 4 desimal -> lr0 lebih kecil. Delta = P1(lr0 terbaiknya) - B2(lr0 terbaiknya), berpasangan
        per seed; t berpasangan dua sisi + Wilcoxon bertanda eksak, alfa 0,05; ITT dan per-protokol
        (pasangan dgn run kolaps di salah satu sisi dibuang); Fisher eksak jumlah kolaps; mAP50 juga.
  E9-5  (i) per lr0: Delta P1 - B2, uji sama; (ii) efek lr0 di dalam model: rerata +- sd, kolaps, deskriptif;
        (iii) val epoch 150 (tanpa pemilihan checkpoint), deskriptif.
  E9-6  tanpa koreksi perbandingan ganda.
Ukuran = val mAP50-95 `best.pt` dari summary.json (evaluasi akhir best.pt), apa adanya (ITT), termasuk dua run
P1 lr0 0,01 yang best.pt-nya tertimpa bobot NaN (0,0000; maksimum sebenarnya dicatat deskriptif di log).
Status kolaps = `status_latih` di summary.json (K1 a+b+c terkunci).

Pakai: python3 -I analisis_e9.py <dir_molab_lr0.002> <dir_e9>
  dir_molab_lr0.002 : berisi b2s1..b2s7, p1s1..p1s7 (zip set molab), masing2 <run>/summary.json, results.csv
  dir_e9            : berisi gfm_<m>_seed<N>_150ep_lr<lr0>/<sama>/summary.json, results.csv
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

MOLAB, E9 = Path(sys.argv[1]), Path(sys.argv[2])
LRS = (0.002, 0.005, 0.01)
MODELS = ("B2", "P1")
SEEDS = range(1, 8)


def run_dir(model, seed, lr):
    name = f"gfm_{model.lower()}_seed{seed}_150ep_lr{lr}"
    base = MOLAB / f"{model.lower()}s{seed}" if lr == 0.002 else E9 / name
    return base / name


def load(model, seed, lr):
    d = run_dir(model, seed, lr)
    s = json.load(open(d / "summary.json"))
    assert s["status"] == "selesai" and s["seed"] == seed and s["model"] == model, d
    assert abs(float(s["lr0"]) - lr) < 1e-12 and s["optimizer"] == "SGD" and s["epochs"] == 150, d
    assert s["ulang"] == 1 and s["run_mode"] == ("utama" if lr == 0.002 else "e9"), d
    assert s["status_latih"] in ("sehat", "KOLAPS"), (d, s["status_latih"])
    r = pd.read_csv(d / "results.csv"); r.columns = [c.strip() for c in r.columns]
    assert len(r) == 150 and r["epoch"].iloc[-1] == 150, d
    return dict(model=model, seed=seed, lr0=lr, run=d.name, kolaps=s["status_latih"] == "KOLAPS",
                mAP50_95=float(s["mAP50_95"]), mAP50=float(s["mAP50"]), best_epoch=s["epoch_terbaik"],
                ep150_mAP50_95=float(pd.to_numeric(r["metrics/mAP50-95(B)"], errors="coerce").iloc[-1]),
                ep150_mAP50=float(pd.to_numeric(r["metrics/mAP50(B)"], errors="coerce").iloc[-1]))


df = pd.DataFrame([load(m, s, lr) for m in MODELS for lr in LRS for s in SEEDS])
assert len(df) == 42
out = Path("analisis_e9_runs.csv"); df.to_csv(out, index=False)
print(f"42 run dimuat ({out}); semua selesai 150 epoch, SGD, seed 1-7.\n")


def ambil(model, lr, kol="mAP50_95"):
    x = df[(df.model == model) & (df.lr0 == lr)].set_index("seed").sort_index()
    return x[kol], x["kolaps"]


UJI = []   # baris tabel uji untuk analisis_e9_uji.csv (dashboard)


def uji(lr_b2, lr_p1, judul):
    print(f"--- {judul}: P1 lr0 {lr_p1} - B2 lr0 {lr_b2} ---")
    _, kb = ambil("B2", lr_b2); _, kp = ambil("P1", lr_p1)
    nb, npp = int(kb.sum()), int(kp.sum())
    f = stats.fisher_exact([[npp, 7 - npp], [nb, 7 - nb]])[1]
    print(f"kolaps P1 {npp}/7 (seed {list(kp[kp].index)}), B2 {nb}/7 (seed {list(kb[kb].index)}); Fisher eksak dua sisi p = {f:.4f}")
    hasil = {}
    for metr in ("mAP50_95", "mAP50"):
        a, _ = ambil("B2", lr_b2, metr); b, _ = ambil("P1", lr_p1, metr)
        for label, ss in (("ITT", list(SEEDS)), ("per-protokol", [s for s in SEEDS if not kb[s] and not kp[s]])):
            n = len(ss)
            if n < 2:
                print(f"  {metr} {label}: n={n}, uji tidak dapat dihitung"); hasil[(metr, label)] = None
                UJI.append(dict(perbandingan=judul, lr0_b2=lr_b2, lr0_p1=lr_p1, metrik=metr, analisis=label, n=n,
                                kolaps_p1=npp, kolaps_b2=nb, p_fisher=round(f, 4)))
                continue
            aa, bb = a[ss].to_numpy(), b[ss].to_numpy(); d = bb - aa
            t = stats.ttest_rel(bb, aa)
            w = stats.wilcoxon(d, alternative="two-sided", method="exact")
            se = d.std(ddof=1) / np.sqrt(n)
            lo, hi = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=se)
            print(f"  {metr} {label}: n={n}  B2 {aa.mean():.4f} ± {aa.std(ddof=1):.4f}  P1 {bb.mean():.4f} ± {bb.std(ddof=1):.4f}")
            print(f"     Δ per seed {dict(zip(ss, np.round(d, 4).tolist()))}")
            print(f"     Δ rerata {d.mean():+.4f} ± {d.std(ddof=1):.4f}, CI95 [{lo:+.4f}, {hi:+.4f}]  "
                  f"t({n-1})={t.statistic:.3f} p={t.pvalue:.4f}  Wilcoxon eksak p={w.pvalue:.4f}  positif {int((d > 0).sum())}/{n}")
            hasil[(metr, label)] = dict(n=n, d=d.mean(), lo=lo, hi=hi, p_t=t.pvalue, p_w=w.pvalue)
            UJI.append(dict(perbandingan=judul, lr0_b2=lr_b2, lr0_p1=lr_p1, metrik=metr, analisis=label, n=n,
                            rerata_b2=round(aa.mean(), 6), rerata_p1=round(bb.mean(), 6), delta=round(d.mean(), 6),
                            sd_delta=round(d.std(ddof=1), 6), ci_lo=round(lo, 6), ci_hi=round(hi, 6),
                            p_t=round(t.pvalue, 4), p_wilcoxon=round(w.pvalue, 4), positif=int((d > 0).sum()),
                            kolaps_p1=npp, kolaps_b2=nb, p_fisher=round(f, 4)))
    print()
    return hasil


# E9-5 (ii): efek lr0 di dalam model (deskriptif)
print("=== E9-5 (ii): val mAP50-95 best.pt per model x lr0 (ITT, deskriptif) ===")
rata = {}
for m in MODELS:
    for lr in LRS:
        x, k = ambil(m, lr)
        rata[(m, lr)] = x.mean()
        print(f"{m} lr0 {lr:<5}: rerata {x.mean():.4f} ± {x.std(ddof=1):.4f}  kolaps {int(k.sum())}/7  "
              f"mAP50 {ambil(m, lr, 'mAP50')[0].mean():.4f}  per seed {np.round(x.to_numpy(), 4).tolist()}")
        if k.any() and not k.all():
            print(f"{'':>15} rerata run sehat saja {x[~k].mean():.4f} (n={int((~k).sum())}, deskriptif)")
print()

# E9-4: lr0 terbaik
print("=== E9-4: lr0 terbaik per model (rerata 7 seed ITT; seri 4 desimal -> lr0 lebih kecil) ===")
terbaik = {}
for m in MODELS:
    top = max(round(rata[(m, lr)], 4) for lr in LRS)
    terbaik[m] = min(lr for lr in LRS if round(rata[(m, lr)], 4) == top)
    print(f"{m}: lr0 terbaik {terbaik[m]} (rerata {rata[(m, terbaik[m])]:.4f}); "
          + ", ".join(f"{lr}: {rata[(m, lr)]:.4f}" for lr in LRS))
print()
h4 = uji(terbaik["B2"], terbaik["P1"], "E9-4 terbaik lawan terbaik")

print("=== E9-5 (i): per lr0 ===")
for lr in LRS:
    uji(lr, lr, f"lr0 {lr}")
uji_df = pd.DataFrame(UJI)
uji_df.insert(0, "baris", uji_df.perbandingan + "|" + uji_df.metrik + "|" + uji_df.analisis)
assert uji_df.baris.is_unique
uji_df.to_csv("analisis_e9_uji.csv", index=False)
print("tabel uji ditulis ke analisis_e9_uji.csv\n")

print("=== E9-5 (iii): val epoch 150 (tanpa pemilihan checkpoint; deskriptif) ===")
for m in MODELS:
    for lr in LRS:
        x = df[(df.model == m) & (df.lr0 == lr)].sort_values("seed")
        e = x["ep150_mAP50_95"]
        print(f"{m} lr0 {lr:<5}: ep150 mAP50-95 rerata {np.nanmean(e):.4f} (NaN {int(e.isna().sum())})  "
              f"best.pt {x['mAP50_95'].mean():.4f}  per seed ep150 {np.round(e.to_numpy(), 4).tolist()}")
print()

print("=== E9-7: tafsir yang ditetapkan sebelum hasil (mAP50-95, E9-4 ITT) ===")
r = h4[("mAP50_95", "ITT")]
if r["lo"] > 0 and r["p_t"] < 0.05:
    print("Δ positif bermakna: kesimpulan bergantung pada resep; abstrak dan kesimpulan direvisi (E9-7 butir 2).")
else:
    print(f"Δ tidak positif bermakna (CI95 [{r['lo']:+.4f}, {r['hi']:+.4f}]): dalam rentang lr0 0,002 sampai 0,01 hasil "
          "utama tidak bergantung pada pilihan lr0 resep studi; klaim dibatasi pada rentang ini dan SGD jadwal linear (E9-7 butir 1).")
print("Tanpa koreksi perbandingan ganda (E9-6). Perbedaan antar lr0 dalam satu model tidak ditafsirkan di luar grid ini.")
