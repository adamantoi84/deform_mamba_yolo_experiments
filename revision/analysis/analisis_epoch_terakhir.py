"""Hasil epoch terakhir (epoch 150, tanpa seleksi checkpoint di val), untuk R2.1 dan R2.4.

ANALISIS PASCA-HASIL: usul D4(a) ditulis di dokumen respons sejak awal revisi, tetapi disetujui Beny 22 Des 2026, sesudah
hasil checkpoint terbaik diketahui. Uji dan aturan kolaps sama dengan Table 1; tidak ada pilihan lain yang dibuat di sini.

Data  : results.csv dan summary.json tiap run (zip p2gf_kirim dan p2v4_kirim yang sudah diekstrak).
        Steel-pipe molab: B2, P1, G1, seed 1-7, ulang 1. SWRD v4: B2, P1, G1, seed 1-7. G1 di SWRD v4 (D4) ditambahkan 25 Des 2026, sesudah 7/7 lengkap; uji sama.
Nilai : metrics/mAP50-95(B) dan metrics/mAP50(B) pada baris epoch 150, yaitu evaluasi EMA setengah presisi saat latih.
        Pembanding "terbaik (log)" = nilai pada epoch_terbaik dari log yang sama, supaya presisi evaluasinya sama.
Uji   : seperti analisis_tabel1_revisi.py (t berpasangan, CI95, Wilcoxon eksak); semua run (ITT) dan seed yang kedua modelnya sehat.
Pakai : python3 -I analisis_epoch_terakhir.py <folder_run> [keluaran.csv]
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats

akar = sys.argv[1]
KOL = {"mAP50_95": "metrics/mAP50-95(B)", "mAP50": "metrics/mAP50(B)"}
baris = {}
for f in glob.glob(os.path.join(akar, "**", "summary.json"), recursive=True):
    run = os.path.basename(os.path.dirname(f))
    steel = run.startswith("gfm_") and run.endswith("_150ep_lr0.002")
    v4 = run.startswith("v4m_") and run.endswith("_150ep_lr0.002_nocache")
    if not (steel or v4):
        continue
    j = json.load(open(f))
    m = j["model"]
    if m not in ("B2", "P1", "G1") or (j.get("ulang") or 1) != 1:
        continue
    assert j["epoch_tercatat"] == 150, run
    r = pd.read_csv(os.path.join(os.path.dirname(f), "results.csv"), skipinitialspace=True)
    r.columns = [c.strip() for c in r.columns]
    r = r.apply(pd.to_numeric, errors="coerce").drop_duplicates("epoch", keep="last").set_index("epoch")
    assert r.index.max() == 150 and len(r) == 150, run
    b = dict(data="steel-pipe" if steel else "SWRD v4", model=m, seed=j["seed"], run=run,
             kolaps=j["status_latih"] == "KOLAPS", status=j["status_latih"], epoch_terbaik=j["epoch_terbaik"],
             cls140=float(r.loc[140, "train/cls_loss"]))
    for u, k in KOL.items():
        b[u + "_akhir"] = float(r.loc[150, k])
        b[u + "_terbaik_log"] = float(r.loc[j["epoch_terbaik"], k])
        b[u + "_terbaik_fp32"] = float(j[u])
    assert run not in baris
    baris[run] = b
T = pd.DataFrame(baris.values()).sort_values(["data", "model", "seed"])
assert T.groupby(["data", "model"]).size().to_dict() == {("steel-pipe", "B2"): 7, ("steel-pipe", "P1"): 7,
    ("steel-pipe", "G1"): 7, ("SWRD v4", "B2"): 7, ("SWRD v4", "P1"): 7, ("SWRD v4", "G1"): 7}, T.groupby(["data", "model"]).size()
v = T.data == "SWRD v4"     # status di summary v4 dibuat sebelum acuan (c) ada: kriteria (c) dihitung ulang dari 7 run B2
acuan = T[v & (T.model == "B2")].cls140.mean(); print(f"acuan (c) SWRD v4 {acuan:.4f}")
T.loc[v, "kolaps"] |= T[v].cls140 >= 1.5 * acuan
assert not T.filter(like="mAP").isna().any().any(), "ada mAP kosong"


def uji(a, b):
    d = np.asarray(a) - np.asarray(b); n = len(d); h = stats.t.ppf(.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    return (f"{d.mean():+.4f} [{d.mean() - h:+.4f}; {d.mean() + h:+.4f}] t p {stats.ttest_rel(a, b).pvalue:.4f} "
            f"W p {stats.wilcoxon(a, b, method='exact').pvalue:.4f} positif {(d > 0).sum()}/{n}")


for ds in ("steel-pipe", "SWRD v4"):
    D = T[T.data == ds]; model = ["B2", "P1", "G1"]
    for u in KOL:
        print(f"\n=== {ds}, {u}")
        for jenis in ("_akhir", "_terbaik_log", "_terbaik_fp32"):
            P = D.pivot(index="seed", columns="model", values=u + jenis); K = D.pivot(index="seed", columns="model", values="kolaps")
            print(jenis[1:].ljust(13), "; ".join(f"{m} {P[m].mean():.4f} ± {P[m].std():.4f} (sehat {P[m][~K[m]].mean():.4f} ± "
                  f"{P[m][~K[m]].std():.4f}, n {(~K[m]).sum()})" for m in model))
            for a, b in (("G1", "B2"), ("P1", "B2"), ("G1", "P1")):
                s = ~K[a] & ~K[b]
                print(f"   {a} - {b} semua: {uji(P[a], P[b])}" + ("" if s.all() else f"\n           sehat: {uji(P[a][s], P[b][s])}"))
        e = D.assign(s=D[u + "_terbaik_log"] - D[u + "_akhir"])
        print("terbaik(log) - akhir per model:", {m: f"{g.s.mean():.4f} (maks {g.s.max():.4f})" for m, g in e.groupby("model")})
print("\nepoch terbaik:", {k: sorted(g.epoch_terbaik) for k, g in T.groupby(["data", "model"])})
print("kolaps:", T[T.kolaps].run.tolist())
print(T[T.kolaps].filter(regex="run|mAP50_95").to_string())
if len(sys.argv) > 2:
    T.round(6).to_csv(sys.argv[2], index=False); print("ditulis", sys.argv[2])
