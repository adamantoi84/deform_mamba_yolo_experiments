"""D1 (R1.1, R1.2): analisis utama D6-4 untuk varian E1 sampai E6 vs B2 dan P1 set molab, steel-pipe, seed 1-7.

Aturan D6-1 sampai D6-8 disetujui Beny 3 Des 2026 18:29 WIB, sebelum kode dan run (`d1-kontrol-ablasi-protokol.md`).
Skrip ini menerapkan D6-4 apa adanya:
  ukuran utama val mAP50-95 `best.pt` (summary.json), mAP50 dilaporkan; t berpasangan dua sisi dan Wilcoxon bertanda
  eksak, alfa 0,05; ITT (semua 7 pasangan, run kolaps dengan best.pt-nya) dan per-protokol (pasangan dengan run kolaps
  di salah satu sisi dibuang); Fisher eksak untuk jumlah kolaps; tanpa koreksi perbandingan ganda.
  Perbandingan D6-4 (Delta = varian - pembanding, berpasangan per seed):
    R1.1: E1-B2, E1-P1, E2-B2, E3-B2; E2-P1 dan E3-P1 deskriptif (tanpa uji).
    R1.2: E5-P1, E6-P1, E5-E1, E6-E1, E4-P1, E4-B2.
  P1 = P1 molab seed 1-7 yang sudah ada (2 kolaps), tidak dijalankan ulang.
Sebuah perbandingan dihitung hanya bila kedua sisi lengkap 7 seed; selebihnya dicetak "menunggu".
E4: paket yang dibekukan menurut D6-5 (pilot pertama yang selesai tanpa kolaps) diisi di E4_PAKET ("E4a", "E4b",
atau "E4c") setelah pilot diketahui; sebelum itu E4 dilewati.
Status kolaps = `status_latih` di summary.json (D6-3, kriteria a+b+c terkunci).

D2 (`d2-keluaran-offset-resmi-protokol.md`, aturan disetujui Beny 17 Des 2026 09:56 WIB, sebelum run F1 pertama):
  F1 = P1 dengan lapisan keluaran jaringan offset tanpa bias, init bawaan PyTorch. D2-5 = D6-4 apa adanya untuk
  F1-P1 dan F1-B2 (uji), F1-E4 deskriptif (resep berbeda). Kelas mekanisme D2-4 dihitung di analisis_d1_jalur.py.
  D2-7: dihitung hanya bila F1 lengkap 7 seed (sama dengan aturan "menunggu" di atas).

D3 (`d3-modul-defmamba-resmi-protokol.md`): G1 = modul deformable scan DefMamba resmi (ssm_ratio 2,0). D3-5: G1-B2 dan G1-P1
  (uji D6-4), G1-F1 dan G1-E4 deskriptif. D3-6 butir 2 memakai jalur aktif D6-6 per seed (def0_moved_fp32 monitor.csv di
  epoch terbaik >= 0,10), dibaca dari folder run di samping summary.json. Kelas mekanisme D3-4 di analisis_d1_jalur.py.

Pakai: python3 -I analisis_d1.py <dir_molab_lr0.002> <dir_d1>
  dir_molab_lr0.002 : berisi b2s1..b2s7, p1s1..p1s7 (zip set molab), masing2 <run>/summary.json
  dir_d1            : berisi gfm_<varian>_seed<N>_*/<sama>/summary.json (zip mode d1)
Keluaran: analisis_d1_uji.csv (tabel uji untuk dashboard) dan ringkasan di layar.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

MOLAB, D1 = Path(sys.argv[1]), Path(sys.argv[2])
SEEDS = list(range(1, 8))
E4_PAKET = "E4a"   # D6-5: pilot pertama E4a seed 1 selesai tanpa kolaps (9 Des 2026), paket dibekukan

PERBANDINGAN = [  # (varian, pembanding, kelompok, uji?)
    ("E1", "B2", "R1.1", True), ("E1", "P1", "R1.1", True), ("E2", "B2", "R1.1", True), ("E3", "B2", "R1.1", True),
    ("E2", "P1", "R1.1", False), ("E3", "P1", "R1.1", False),
    ("E5", "P1", "R1.2", True), ("E6", "P1", "R1.2", True), ("E5", "E1", "R1.2", True), ("E6", "E1", "R1.2", True),
    ("E4", "P1", "R1.2", True), ("E4", "B2", "R1.2", True),
    ("F1", "P1", "D2", True), ("F1", "B2", "D2", True), ("F1", "E4", "D2", False),   # D2-5
    ("G1", "B2", "D3", True), ("G1", "P1", "D3", True), ("G1", "F1", "D3", False), ("G1", "E4", "D3", False),   # D3-5
]


def muat_molab(model):
    out = {}
    for s in SEEDS:
        d = MOLAB / f"{model.lower()}s{s}" / f"gfm_{model.lower()}_seed{s}_150ep_lr0.002"
        j = json.load(open(d / "summary.json"))
        assert j["status"] == "selesai" and j["model"] == model and j["seed"] == s and j["ulang"] == 1, d
        assert j["run_mode"] == "utama" and j["optimizer"] == "SGD" and abs(j["lr0"] - 0.002) < 1e-12, d
        out[s] = j
    return out


def muat_d1():
    out = {}
    for sj in sorted(D1.glob("*/*/summary.json")):
        j = json.load(open(sj))
        if j.get("status") != "selesai" or j.get("run_mode") != "d1":
            continue
        key = (j["model"], j["seed"])
        assert key not in out, f"run ganda {key}"
        assert j["epochs"] == 150 and j["epoch_tercatat"] == 150 and j["ulang"] == 1, sj
        if j["model"].startswith("E4"):
            assert j["optimizer"] == "AdamW" and abs(j["lr0"] - 0.000833) < 1e-12, sj
        else:
            assert j["optimizer"] == "SGD" and abs(j["lr0"] - 0.002) < 1e-12, sj
        j["_dir"] = str(sj.parent)
        out[key] = j
    return out


def jalur_aktif(j):
    """D6-6: def0_moved_fp32 monitor.csv pada epoch terbaik >= 0,10 (None bila monitor/epoch tidak ada)."""
    p = Path(j.get("_dir", "")) / "monitor.csv"
    if not p.exists():
        return None
    mon = pd.read_csv(p)
    r = mon[mon.epoch == j.get("epoch_terbaik")]
    if r.empty or "def0_moved_fp32" not in r:
        return None
    return float(r.iloc[-1]["def0_moved_fp32"]) >= 0.10


data = {"B2": muat_molab("B2"), "P1": muat_molab("P1")}
d1 = muat_d1()
for (m, s), j in d1.items():
    data.setdefault(m, {})[s] = j
if E4_PAKET:
    data["E4"] = data.get(E4_PAKET, {})

print("=== Run per model (val mAP50-95 best.pt, ITT) ===")
for m in ["B2", "P1", "E1", "E2", "E3", "E4a", "E4b", "E4c", "E5", "E6", "F1", "G1"]:
    r = data.get(m, {})
    if not r:
        continue
    v = np.array([r[s]["mAP50_95"] for s in sorted(r)])
    k = [s for s in sorted(r) if r[s]["status_latih"] == "KOLAPS"]
    sd = f"{v.std(ddof=1):.4f}" if len(v) > 1 else "–"
    print(f"{m:4} n={len(r)} seed {sorted(r)}  rerata {v.mean():.4f} ± {sd}  kolaps {len(k)} {k}")
print()

UJI = []
for var, ref, kel, ada_uji in PERBANDINGAN:
    a, b = data.get(var, {}), data.get(ref, {})
    judul = f"{var} - {ref}"
    if set(a) != set(SEEDS) or set(b) != set(SEEDS):
        print(f"--- {judul} ({kel}): menunggu ({var} {len(a)}/7, {ref} {len(b)}/7)")
        continue
    ka = {s: a[s]["status_latih"] == "KOLAPS" for s in SEEDS}
    kb = {s: b[s]["status_latih"] == "KOLAPS" for s in SEEDS}
    na, nb = sum(ka.values()), sum(kb.values())
    f = stats.fisher_exact([[na, 7 - na], [nb, 7 - nb]])[1]
    print(f"--- {judul} ({kel}{'' if ada_uji else ', deskriptif'}): kolaps {var} {na}/7, {ref} {nb}/7; Fisher p = {f:.4f}")
    for metr in ("mAP50_95", "mAP50"):
        for label, ss in (("ITT", SEEDS), ("per-protokol", [s for s in SEEDS if not ka[s] and not kb[s]])):
            n = len(ss)
            baris = dict(baris=f"{judul}|{metr}|{label}", perbandingan=judul, varian=var, pembanding=ref, kelompok=kel,
                         uji=ada_uji, metrik=metr, analisis=label, n=n, kolaps_varian=na, kolaps_pembanding=nb,
                         p_fisher=round(f, 4))
            if n < 2:
                print(f"  {metr} {label}: n={n}, tidak dapat dihitung"); UJI.append(baris); continue
            x = np.array([a[s][metr] for s in ss]); y = np.array([b[s][metr] for s in ss]); d = x - y
            baris.update(rerata_varian=round(x.mean(), 6), rerata_pembanding=round(y.mean(), 6), delta=round(d.mean(), 6),
                         sd_delta=round(d.std(ddof=1), 6), positif=int((d > 0).sum()))
            txt = (f"  {metr} {label}: n={n}  {var} {x.mean():.4f}  {ref} {y.mean():.4f}  Δ {d.mean():+.4f} ± {d.std(ddof=1):.4f}"
                   f"  positif {int((d > 0).sum())}/{n}  per seed {dict(zip(ss, np.round(d, 4).tolist()))}")
            if ada_uji:
                t = stats.ttest_rel(x, y)
                w = stats.wilcoxon(d, alternative="two-sided", method="exact")
                lo, hi = stats.t.interval(0.95, n - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(n))
                baris.update(ci_lo=round(lo, 6), ci_hi=round(hi, 6), p_t=round(t.pvalue, 4), p_wilcoxon=round(w.pvalue, 4))
                txt += f"\n     CI95 [{lo:+.4f}, {hi:+.4f}]  t({n-1})={t.statistic:.3f} p={t.pvalue:.4f}  Wilcoxon eksak p={w.pvalue:.4f}"
            print(txt)
            UJI.append(baris)
    print()

if UJI:
    pd.DataFrame(UJI).to_csv("analisis_d1_uji.csv", index=False)
    print(f"tabel uji ditulis ke analisis_d1_uji.csv ({len(UJI)} baris)\n")

print("=== D6-7: tafsir yang ditetapkan sebelum hasil (mAP50-95, ITT) ===")
u = {r["baris"]: r for r in UJI}
r = u.get("E1 - P1|mAP50_95|ITT")
if r and "ci_lo" in r:
    if r["ci_lo"] <= 0 <= r["ci_hi"]:
        print("E1 vs P1 tidak berbeda (CI95 memuat nol): adaptivitas jalur ketiga tidak terdeteksi menambah atau mengurangi; "
              "selisih B2 vs P1 (bila ada) dikaitkan dengan perubahan jalur/kapasitas, bukan adaptivitas.")
    else:
        print(f"E1 vs P1 berbeda (CI95 [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] tidak memuat nol); D6-7 tidak menetapkan tafsir "
              "khusus untuk kasus ini: dilaporkan apa adanya.")
for v in ("E2", "E3"):
    r = u.get(f"{v} - B2|mAP50_95|ITT")
    if r and "ci_lo" in r:
        naik = r["ci_lo"] > 0 and r["p_t"] < 0.05
        print(f"{v} vs B2: {'lebih tinggi bermakna; jalur adaptif membantu bila jalur vertikal dipertahankan (abstrak direvisi)' if naik else 'tidak lebih tinggi bermakna'} "
              f"(Δ {r['delta']:+.4f}, CI95 [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]).")
print("Tanpa koreksi perbandingan ganda (D6-4). Kesimpulan dibatasi pada implementasi ini dan resep yang diuji (D6-7).")

print()
print("=== D2-6: tafsir akurasi yang ditetapkan sebelum hasil (mAP50-95, ITT; kelas D2-4 dari analisis_d1_jalur.py) ===")
r = u.get("F1 - B2|mAP50_95|ITT")
if r and "ci_lo" in r:
    ci = f"Δ {r['delta']:+.4f}, CI95 [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}], t p {r['p_t']:.4f}, Wilcoxon p {r['p_wilcoxon']:.4f}"
    if r["ci_lo"] > 0:
        print(f"F1 vs B2: CI95 tidak memuat nol dan positif ({ci}): butir 4, hasil null Paper 2 bergantung pada lapisan keluaran; "
              "ditulis apa adanya, abstrak dan kesimpulan direvisi.")
    elif r["ci_hi"] < 0:
        print(f"F1 vs B2: CI95 tidak memuat nol dan negatif ({ci}): butir 7, ditulis apa adanya.")
    else:
        print(f"F1 vs B2: CI95 memuat nol ({ci}): butir 5 berlaku hanya bila kelas D2-4 = A (lihat analisis_d1_jalur.py).")
else:
    print("F1 vs B2: menunggu (F1 belum 7/7).")
r = u.get("F1 - P1|mAP50_95|ITT")
if r and "ci_lo" in r:
    ci = f"Δ {r['delta']:+.4f}, CI95 [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}], t p {r['p_t']:.4f}, Wilcoxon p {r['p_wilcoxon']:.4f}"
    if r["ci_lo"] > 0 or r["ci_hi"] < 0:
        print(f"F1 vs P1: CI95 tidak memuat nol ({ci}): butir 6, selisih dikaitkan dengan lapisan keluaran (satu-satunya perbedaan).")
    else:
        print(f"F1 vs P1: CI95 memuat nol ({ci}): D2-6 tidak menetapkan tafsir khusus; dilaporkan apa adanya.")
else:
    print("F1 vs P1: menunggu (F1 belum 7/7).")
print("D2-6 butir 8: hasil apa adanya; dibatasi pada implementasi ini, resep SGD lr0 0,002, steel-pipe; F1 bukan DefMamba resmi.")

print()
print("=== D3-6: tafsir yang ditetapkan sebelum hasil (mAP50-95, ITT; kelas D3-4 dari analisis_d1_jalur.py) ===")
g1 = data.get("G1", {})
if set(g1) == set(SEEDS):
    ja = {s: jalur_aktif(g1[s]) for s in SEEDS}
    n_aktif = sum(1 for v in ja.values() if v)
    tak = [s for s, v in ja.items() if v is None]
    status = ("dengan jalur urutan aktif" if n_aktif >= 5 else ("jalur urutan juga tidak aktif pada modul resmi" if n_aktif <= 2
              else "per seed (3 atau 4 dari 7 aktif)"))
    print(f"Jalur aktif D6-6 G1: {n_aktif}/7 seed {[s for s, v in ja.items() if v]}" + (f"; monitor tidak terbaca: {tak}" if tak else ""))
else:
    n_aktif, status = None, None
r = u.get("G1 - B2|mAP50_95|ITT")
if r and "ci_lo" in r:
    ci = f"Δ {r['delta']:+.4f}, CI95 [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}], t p {r['p_t']:.4f}, Wilcoxon p {r['p_wilcoxon']:.4f}"
    if r["ci_lo"] > 0:
        print(f"G1 vs B2: CI95 tidak memuat nol dan positif ({ci}): butir 1, hasil null Paper 2 bergantung pada implementasi; "
              "ditulis apa adanya, abstrak dan kesimpulan direvisi.")
    elif r["ci_hi"] < 0:
        print(f"G1 vs B2: CI95 tidak memuat nol dan negatif ({ci}): butir 3, ditulis apa adanya.")
    else:
        print(f"G1 vs B2: CI95 memuat nol ({ci}): butir 2, modul resmi pun tidak terdeteksi menaikkan akurasi di Mamba-YOLO pada "
              f"resep ini; perbedaan implementasi (A8) tidak menjelaskan hasil null; status jalur: {status}.")
else:
    print("G1 vs B2: menunggu (G1 belum 7/7).")
r = u.get("G1 - P1|mAP50_95|ITT")
if r and "ci_lo" in r:
    ci = f"Δ {r['delta']:+.4f}, CI95 [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}], t p {r['p_t']:.4f}, Wilcoxon p {r['p_wilcoxon']:.4f}"
    if r["ci_lo"] > 0 or r["ci_hi"] < 0:
        print(f"G1 vs P1: CI95 tidak memuat nol ({ci}): butir 4, selisih dikaitkan dengan perbedaan modul secara bersama dan "
              "kapasitas (r G1 2,0 vs P1 1,4), bukan satu perbedaan tertentu.")
    else:
        print(f"G1 vs P1: CI95 memuat nol ({ci}): D3-6 tidak menetapkan tafsir khusus; dilaporkan apa adanya.")
else:
    print("G1 vs P1: menunggu (G1 belum 7/7).")
print("D3-6 butir 6: hasil apa adanya; dibatasi pada Mamba-YOLO-T, resep SGD lr0 0,002, steel-pipe; G1 = modul deformable scan resmi "
      "di dalam Mamba-YOLO, bukan DefMamba.")
