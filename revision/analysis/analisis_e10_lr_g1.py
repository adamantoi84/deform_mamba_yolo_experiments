"""E10 (R1.4, R2.5): modul DefMamba resmi (G1) vs B2 lintas lr0 SGD di steel-pipe (molab grid-fix), seed 1-7.

Menerapkan aturan `e10-lr-g1-protokol.md` apa adanya:
  E10-4 lr0 terbaik per model = rerata val mAP50-95 best.pt tertinggi atas 7 seed, run kolaps ikut (ITT);
        seri dalam 4 desimal -> lr0 lebih kecil. Delta = G1(lr0 terbaiknya) - B2(lr0 terbaiknya), berpasangan
        per seed; t berpasangan dua sisi, CI95, Wilcoxon bertanda eksak; ITT dan per-protokol; Fisher; mAP50 juga.
  E10-5 (i) per lr0: G1 - B2, uji sama; (ii) efek lr0 di dalam model, deskriptif; (iii) epoch 150, deskriptif;
        (iv) G1 terbaik - P1 terbaik, deskriptif tanpa uji; (v) blok 0 G1 di epoch terbaik (monitor.csv), deskriptif.
  E10-6 tanpa koreksi perbandingan ganda.  E10-7 tafsir ditetapkan sebelum hasil.
Bila ada run yang belum lengkap, skrip berhenti dan hanya mencetak daftar run yang kurang (E10-8).

Pakai: python3 -I analisis_e10_lr_g1.py <dir1> [<dir2> ...]
  Tiap run dicari di seluruh dir: folder gfm_<model>_seed<N>_150ep_lr<lr0>/ berisi summary.json, results.csv, args.yaml.
  --hanya-lr0.01 : HANYA bila set dihentikan sesudah lr0 0,01 lengkap (E10-8); hanya per lr0 0,002 dan 0,01.
Keluaran: analisis_e10_runs.csv, analisis_e10_uji.csv (folder kerja).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HANYA = "--hanya-lr0.01" in sys.argv
DIRS = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
assert DIRS and all(d.is_dir() for d in DIRS), __doc__
SEMUA_LR = (0.002, 0.005, 0.01)
LRS = (0.002, 0.01) if HANYA else SEMUA_LR
MODELS = ("B2", "P1", "G1")
SEEDS = list(range(1, 8))
BOLEH_BEDA = {"lr0", "name", "save_dir", "project", "model", "resume"}   # model/resume: hanya bila dilanjutkan dari last.pt

ketemu = {}
for d in DIRS:
    for p in sorted(d.rglob("summary.json")):
        ketemu.setdefault(p.parent.name, []).append(p.parent)


def nama(m, s, lr):
    return f"gfm_{m.lower()}_seed{s}_150ep_lr{lr}"


def args_yaml(p):
    return dict(b.split(": ", 1) for b in (p / "args.yaml").read_text().splitlines() if ": " in b)


def lengkap(d):
    s = json.load(open(d / "summary.json"))
    return s["status"] == "selesai" and s.get("mAP50_95") is not None


kurang = []
for m in MODELS:
    for lr in LRS:
        for s in SEEDS:
            n = nama(m, s, lr)
            ds = ketemu.get(n, [])
            if len(ds) > 1:
                isi = {(x / "summary.json").read_bytes() for x in ds}
                assert len(isi) == 1, f"{n} ditemukan di beberapa folder dengan isi berbeda: {ds}"
            if not ds or not lengkap(ds[0]):
                kurang.append(n)
if kurang:
    print(f"BELUM LENGKAP ({len(kurang)} run kurang atau belum selesai); tidak ada uji yang dihitung (E10-8):")
    print("\n".join("  " + k for k in kurang))
    sys.exit(2)


def load(m, s, lr):
    d = ketemu[nama(m, s, lr)][0]
    j = json.load(open(d / "summary.json"))
    assert j["run"] == d.name and j["seed"] == s and j["model"] == m and j["ulang"] == 1, d
    assert abs(float(j["lr0"]) - lr) < 1e-12 and j["optimizer"] == "SGD" and j["epochs"] == 150, d
    mode = "e9" if lr != 0.002 else ("d1" if m == "G1" else "utama")
    assert j["run_mode"] == mode, (d, j["run_mode"], mode)
    assert j["status_latih"] in ("sehat", "KOLAPS"), (d, j["status_latih"])
    r = pd.read_csv(d / "results.csv")
    r.columns = [c.strip() for c in r.columns]
    r = r.apply(pd.to_numeric, errors="coerce")
    assert len(r) == 150 and r["epoch"].iloc[-1] == 150, d
    if lr != 0.002:                                    # E10-1: args.yaml = run lr0 0,002 seed yang sama kecuali lr0/nama
        a, b = args_yaml(d), args_yaml(ketemu[nama(m, s, 0.002)][0])
        beda = {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)}
        assert beda <= BOLEH_BEDA, (d.name, {k: (a.get(k), b.get(k)) for k in beda - BOLEH_BEDA})
        if "model" in beda or "resume" in beda:
            assert "last.pt" in a.get("model", "") + b.get("model", ""), (d.name, a.get("model"), b.get("model"))
    blok0 = np.nan
    if m == "G1" and (d / "monitor.csv").exists():
        q = pd.read_csv(d / "monitor.csv")
        q.columns = [c.strip() for c in q.columns]
        q = q.drop_duplicates("epoch", keep="last").set_index("epoch")
        if "def0_moved_fp32" in q and j["epoch_terbaik"] in q.index:
            blok0 = float(q.loc[j["epoch_terbaik"], "def0_moved_fp32"])
    return dict(model=m, seed=s, lr0=lr, run=d.name, kolaps=j["status_latih"] == "KOLAPS",
                mAP50_95=float(j["mAP50_95"]), mAP50=float(j["mAP50"]), best_epoch=j["epoch_terbaik"],
                ep150_mAP50_95=float(r["metrics/mAP50-95(B)"].iloc[-1]), ep150_mAP50=float(r["metrics/mAP50(B)"].iloc[-1]),
                def0_moved_fp32=blok0)


df = pd.DataFrame([load(m, s, lr) for m in MODELS for lr in LRS for s in SEEDS])
df.to_csv("analisis_e10_runs.csv", index=False)
print(f"{len(df)} run dimuat (analisis_e10_runs.csv); semua 150 epoch, SGD, seed 1-7; args.yaml dicek.\n")
UJI = []


def ambil(m, lr, kol="mAP50_95"):
    x = df[(df.model == m) & (df.lr0 == lr)].set_index("seed").sort_index()
    return x[kol], x["kolaps"]


def uji(lr_b2, lr_g1, judul):
    print(f"--- {judul}: G1 lr0 {lr_g1} - B2 lr0 {lr_b2} ---")
    kb, kg = ambil("B2", lr_b2)[1], ambil("G1", lr_g1)[1]
    nb, ng = int(kb.sum()), int(kg.sum())
    f = stats.fisher_exact([[ng, 7 - ng], [nb, 7 - nb]])[1]
    print(f"kolaps G1 {ng}/7 (seed {list(kg[kg].index)}), B2 {nb}/7 (seed {list(kb[kb].index)}); Fisher eksak dua sisi p = {f:.4f}")
    hasil = {}
    for metr in ("mAP50_95", "mAP50"):
        a, b = ambil("B2", lr_b2, metr)[0], ambil("G1", lr_g1, metr)[0]
        for label, ss in (("ITT", SEEDS), ("per-protokol", [s for s in SEEDS if not kb[s] and not kg[s]])):
            n = len(ss)
            baris = dict(perbandingan=judul, lr0_b2=lr_b2, lr0_g1=lr_g1, metrik=metr, analisis=label, n=n,
                         kolaps_g1=ng, kolaps_b2=nb, p_fisher=round(f, 4))
            UJI.append(baris)
            if n < 2:
                print(f"  {metr} {label}: n={n}, uji tidak dapat dihitung")
                continue
            aa, bb = a[ss].to_numpy(), b[ss].to_numpy()
            d = bb - aa
            t = stats.ttest_rel(bb, aa)
            w = stats.wilcoxon(d, alternative="two-sided", method="exact")
            lo, hi = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(n))
            print(f"  {metr} {label}: n={n}  B2 {aa.mean():.4f} ± {aa.std(ddof=1):.4f}  G1 {bb.mean():.4f} ± {bb.std(ddof=1):.4f}")
            print(f"     Δ per seed {dict(zip(ss, np.round(d, 4).tolist()))}")
            print(f"     Δ rerata {d.mean():+.4f} ± {d.std(ddof=1):.4f}, CI95 [{lo:+.4f}, {hi:+.4f}]  "
                  f"t({n - 1})={t.statistic:.3f} p={t.pvalue:.4f}  Wilcoxon eksak p={w.pvalue:.4f}  positif {int((d > 0).sum())}/{n}")
            hasil[(metr, label)] = (lo, hi)
            baris.update(rerata_b2=aa.mean(), rerata_g1=bb.mean(), delta=d.mean(), sd_delta=d.std(ddof=1), ci_lo=lo, ci_hi=hi,
                         p_t=t.pvalue, p_wilcoxon=w.pvalue, positif=int((d > 0).sum()))
    print()
    return hasil


print("=== E10-5 (ii): val best.pt per model x lr0 (ITT, deskriptif) ===")
rata = {}
for m in MODELS:
    for lr in LRS:
        x, k = ambil(m, lr)
        rata[m, lr] = x.mean()
        y = ambil(m, lr, "mAP50")[0]
        print(f"{m} lr0 {lr:<5}: mAP50-95 {x.mean():.4f} ± {x.std(ddof=1):.4f}  mAP50 {y.mean():.4f} ± {y.std(ddof=1):.4f}  "
              f"kolaps {int(k.sum())}/7  per seed {np.round(x.to_numpy(), 4).tolist()}")
        if k.any() and not k.all():
            print(f"{'':>15} rerata run sehat saja {x[~k].mean():.4f} (n={int((~k).sum())}, deskriptif)")
print()

utama = None
if HANYA:
    print("Set dihentikan sesudah lr0 0,01: analisis utama E10-4 TIDAK dihitung (E10-8).\n")
else:
    print("=== E10-4: lr0 terbaik per model (rerata 7 seed ITT; seri 4 desimal -> lr0 lebih kecil) ===")
    terbaik = {}
    for m in MODELS:
        top = max(round(rata[m, lr], 4) for lr in LRS)
        terbaik[m] = min(lr for lr in LRS if round(rata[m, lr], 4) == top)
        tepi = " (tepi atas grid: titik terbaik bisa di luar grid)" if terbaik[m] == max(LRS) else ""
        print(f"{m}: lr0 terbaik {terbaik[m]} (rerata {rata[m, terbaik[m]]:.4f}){tepi}")
    print()
    utama = uji(terbaik["B2"], terbaik["G1"], "E10-4 terbaik lawan terbaik")

print("=== E10-5 (i): per lr0 ===")
for lr in LRS:
    uji(lr, lr, f"lr0 {lr}")

print("=== E10-5 (iii): val epoch 150 (deskriptif; run kolaps bisa memuat angka berulang Ultralytics) ===")
for m in MODELS:
    for lr in LRS:
        e, e5 = ambil(m, lr, "ep150_mAP50_95")[0], ambil(m, lr, "ep150_mAP50")[0]
        print(f"{m} lr0 {lr:<5}: mAP50-95 {e.mean():.4f}  mAP50 {e5.mean():.4f}  (NaN {int(e.isna().sum())})")
print()

if not HANYA:
    print("=== E10-5 (iv): G1 terbaik - P1 terbaik (deskriptif, tanpa uji; kapasitas berbeda) ===")
    for metr in ("mAP50_95", "mAP50"):
        d = ambil("G1", terbaik["G1"], metr)[0] - ambil("P1", terbaik["P1"], metr)[0]
        print(f"{metr}: G1 lr0 {terbaik['G1']} - P1 lr0 {terbaik['P1']}: rerata {d.mean():+.4f}, positif {int((d > 0).sum())}/7")
    print()

print("=== E10-5 (v): blok 0 G1, bagian token yang berpindah di epoch terbaik (def0_moved_fp32; aktif >= 0,10) ===")
for lr in LRS:
    x = ambil("G1", lr, "def0_moved_fp32")[0]
    print(f"G1 lr0 {lr:<5}: aktif {int((x >= 0.10).sum())}/7, tanpa data {int(x.isna().sum())}  per seed {np.round(x.to_numpy(), 4).tolist()}")
print()
pd.DataFrame(UJI).to_csv("analisis_e10_uji.csv", index=False)

if utama:
    lo, hi = utama["mAP50_95", "ITT"]
    print("=== E10-7: tafsir yang ditetapkan sebelum hasil (E10-4, mAP50-95, ITT) ===")
    print("Butir 1: CI95 seluruhnya positif; kesimpulan bergantung pada resep, abstrak dan kesimpulan direvisi." if lo > 0 else
          "Butir 3: CI95 seluruhnya negatif; G1 lebih rendah dari B2 bila tiap model memakai lr0 terbaiknya." if hi < 0 else
          "Butir 2: CI95 memuat nol; kenaikan akurasi tidak terdeteksi bila tiap model memakai lr0 terbaiknya dalam grid ini.")
print("Tanpa koreksi perbandingan ganda (E10-6).")
