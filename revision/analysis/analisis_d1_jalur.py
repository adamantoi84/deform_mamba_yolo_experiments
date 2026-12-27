"""Analisis jalur deformable D1 (pasca-hasil, DESKRIPTIF; bukan uji D6-4).

Masukan: isi p2gf_kirim_jalur_d1.zip (mode RUN_MODE "jalur" notebook molab), opsional folder hasil run D1/P1
(berisi <run>/<run>/monitor.csv) untuk cek silang citra 0 terhadap pemantau latih.

Pakai:
    python3 -I analisis_d1_jalur.py <zip_atau_folder_jalur> <folder_keluaran> [folder_hasil_run ...]

Keluaran (folder_keluaran):
    jalur_per_run_blok.csv   rerata atas citra val per (run, blok)
    jalur_per_model_blok.csv rerata ± sd antar-seed per (model, blok), hanya run dgn best.pt
    jalur_per_run.csv        ringkasan per run: rerata atas blok + status latih
    cek_silang_monitor.csv   citra 0: moved32 jalur vs def{j}_moved_fp32 monitor.csv di epoch terbaik
    jalur_d2_kelas.csv       D2-4 per seed (semua model): jenuh, jenuh seragam, jenuh tak seragam di blok 0

D2-4 (`d2-keluaran-offset-resmi-protokol.md`, disetujui Beny 17 Des 2026 09:56 WIB, sebelum run F1 pertama), pada
best.pt, blok 0, rerata semua citra val: jenuh = t_absmean >= 0,99; jenuh seragam = jenuh dan moved32 < 0,10 (dasar
kelas); jenuh tak seragam = jenuh dan moved32 >= 0,10 (pola tersendiri). k = jumlah seed F1 jenuh seragam:
A k <= 2, B k >= 5, C k = 3 atau 4. Run tanpa best.pt tidak dihitung (jumlahnya disebut); ambang tetap dari 7.
Kelas hanya dinyatakan untuk F1 dan hanya bila F1 lengkap 7 seed di masukan (D2-7); model lain dicetak sebagai pembanding.
D3-4 (`d3-modul-defmamba-resmi-protokol.md`): definisi dan ambang yg sama utk G1 (modul DefMamba resmi), kelas dgn tafsir D3-6
butir 5; plus jalur_g1_rpe.csv: rasio rerata |bias rpe| / rerata |fitur hasil sampling| per blok (deskriptif, tanpa ambang).

Catatan tafsir:
  - "moved32" = proporsi token yg posisinya di urutan scan berbeda dari raster (definisi D6-6, tapi semua citra).
  - Perpindahan dinyatakan juga dalam BARIS (disp / W): 1 baris = W token raster. Perpindahan < 1 baris = urutan lokal
    di dalam baris/antar baris tetangga, bukan pemindaian ulang jauh.
  - best.pt Ultralytics = EMA disimpan fp16; monitor.csv memakai EMA fp32 epoch itu. Cek silang citra 0 karena itu
    PERKIRAAN (beda kecil boleh; beda besar = salah run/citra).
"""
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

KOL_METRIK = ["moved32", "moved16", "beda16v32", "disp_rerata", "disp_median", "disp_p95", "disp_maks", "disp_maks16",
              "frac_lintas_baris", "t_absmean", "t_absmaks", "spat_px_norm_rerata", "spat_px_norm_maks"]
URUT_MODEL = ["P1", "E1", "E2", "E3", "E4a", "E5", "E6", "F1", "G1"]
AMBANG_JENUH, AMBANG_MOVED = 0.99, 0.10   # D2-4


def baca(sumber):
    p = Path(sumber)
    if p.is_file():
        z = zipfile.ZipFile(p)
        runs = pd.read_csv(z.open("jalur_d1/jalur_d1_runs.csv"))
        info = json.loads(z.read("jalur_d1/jalur_d1_info.json"))
        per = [pd.read_csv(z.open(n)) for n in z.namelist() if n.startswith("jalur_d1/per_citra/") and n.endswith(".csv")]
    else:
        root = p / "jalur_d1" if (p / "jalur_d1").is_dir() else p
        runs = pd.read_csv(root / "jalur_d1_runs.csv")
        info = json.loads((root / "jalur_d1_info.json").read_text())
        per = [pd.read_csv(f) for f in sorted((root / "per_citra").glob("*.csv"))]
    per = [d for d in per if len(d)]
    tok = pd.concat(per, ignore_index=True) if per else pd.DataFrame(columns=["run", "model", "seed", "citra", "blok"] + KOL_METRIK)
    return runs, info, tok


def cek_konsistensi(runs, info, tok):
    msg = []
    ada = runs[runs.ada.astype(bool)]
    assert int(runs.cek_argsort_gagal.sum()) == 0, "cek argsort ulang gagal > 0: replikasi offset efektif != forward"
    assert tok.cek_argsort.eq(1).all() if len(tok) else True
    for _, r in ada.iterrows():
        d = tok[tok.run == r.run]
        if r.n_blok == 0:
            assert len(d) == 0
            msg.append(f"{r.run}: 0 blok deformable (CSV kosong)")
            continue
        assert len(d) == r.n_citra * r.n_blok, (r.run, len(d), r.n_citra, r.n_blok)
        assert d.citra.nunique() == r.n_citra == info["n_citra_dipakai"], r.run
        assert sorted(d.blok.unique()) == list(range(r.n_blok)), r.run
        assert (d.groupby("citra").H.apply(tuple).nunique() <= d.citra.nunique())
    for c in ("moved32", "frac_lintas_baris"):
        assert tok[c].between(0, 1).all(), c
    assert (tok.disp_maks <= tok.N - 1).all() and (tok.disp_rerata <= tok.disp_maks + 1e-9).all()
    return msg


def ringkas(tok, runs):
    t = tok.copy()
    for c in ("disp_rerata", "disp_median", "disp_p95", "disp_maks"):
        t[c.replace("disp", "baris")] = t[c] / t.W
    metr = KOL_METRIK + ["baris_rerata", "baris_median", "baris_p95", "baris_maks"]
    metr = [c for c in metr if c in t]
    t[metr] = t[metr].apply(pd.to_numeric, errors="coerce")
    prb = t.groupby(["model", "seed", "run", "blok"], as_index=False).agg(
        H=("H", "median"), W=("W", "median"), n_citra=("citra", "nunique"),
        **{c: (c, "mean") for c in metr},
        moved32_min=("moved32", "min"), moved32_maks=("moved32", "max"),
        frac_citra_aktif=("moved32", lambda v: float((v >= 0.10).mean())))   # ambang D6-6 per citra
    st = runs[["run", "status_latih", "epoch_terbaik", "mAP50_95"]]
    prb = prb.merge(st, on="run", how="left")
    pmb = prb.groupby(["model", "blok"], as_index=False).agg(
        n_seed=("seed", "nunique"),
        **{f"{c}_rerata": (c, "mean") for c in ("moved32", "baris_rerata", "baris_p95", "baris_maks", "frac_lintas_baris",
                                                "t_absmean", "spat_px_norm_rerata", "spat_px_norm_maks", "frac_citra_aktif")},
        moved32_sd=("moved32", "std"), baris_rerata_sd=("baris_rerata", "std"))
    pr = prb.groupby(["model", "seed", "run"], as_index=False).agg(
        n_blok=("blok", "nunique"), moved32_rerata_blok=("moved32", "mean"), moved32_blok0=("moved32", "first"),
        baris_rerata_blok=("baris_rerata", "mean"), baris_maks_blok=("baris_maks", "max"),
        frac_lintas_baris_rerata=("frac_lintas_baris", "mean"), t_absmean_rerata=("t_absmean", "mean"),
        spat_px_norm_maks=("spat_px_norm_maks", "max"))
    pr = pr.merge(st, on="run", how="left")
    ko = {m: i for i, m in enumerate(URUT_MODEL)}
    for d in (prb, pmb, pr):
        d.sort_values(by=[c for c in ("model", "seed", "blok") if c in d], key=lambda s: s.map(ko) if s.name == "model" else s,
                      inplace=True)
    return prb, pmb, pr


def cek_silang(tok, runs, folders):
    rows = []
    for _, r in runs[runs.ada.astype(bool) & (runs.n_blok > 0)].iterrows():
        mon = None
        for f in folders:
            for cand in (Path(f) / r.run / r.run / "monitor.csv", Path(f) / r.run / "monitor.csv"):
                if cand.exists():
                    mon = pd.read_csv(cand)
                    break
            if mon is not None:
                break
        if mon is None or pd.isna(r.epoch_terbaik) or "def0_moved_fp32" not in mon:
            continue
        ep = int(r.epoch_terbaik)
        m = mon[mon.epoch == ep]
        if m.empty:
            continue
        m = m.iloc[-1]
        d0 = tok[(tok.run == r.run) & (tok.citra == 0)]
        for _, b in d0.iterrows():
            c = f"def{int(b.blok)}_moved_fp32"
            if c in m and pd.notna(m[c]):
                rows.append(dict(run=r.run, model=r.model, seed=r.seed, epoch=ep, blok=int(b.blok), jalur_moved32=b.moved32,
                                 monitor_moved32=float(m[c]), selisih=b.moved32 - float(m[c])))
    return pd.DataFrame(rows)


def kelas_d2(prb, runs, model="F1"):
    """D2-4 / D3-4 per seed (blok 0) dan kelas model (F1 atau G1). Mengembalikan (tabel per seed, teks kelas)."""
    b0 = prb[prb.blok == 0][["model", "seed", "run", "t_absmean", "moved32", "status_latih"]].copy()
    # dibulatkan 9 desimal sebelum dibandingkan: rerata atas citra dari nilai tepat di ambang (mis. 0,99) bisa jadi
    # 0,98999999... karena galat floating point; ambang D2-4 ">= 0,99" dan "< 0,10" berlaku pada nilai yang dilaporkan
    t, mv = b0.t_absmean.round(9), b0.moved32.round(9)
    b0["jenuh"] = t >= AMBANG_JENUH
    b0["jenuh_seragam"] = b0.jenuh & (mv < AMBANG_MOVED)
    b0["jenuh_tak_seragam"] = b0.jenuh & (mv >= AMBANG_MOVED)
    tag = {"F1": "D2-4", "G1": "D3-4"}[model]
    f = b0[b0.model == model]
    rf = runs[runs.model == model]
    if rf.empty:
        return b0, f"{tag}: tidak ada run {model} di masukan."
    tanpa = rf[~rf.ada.astype(bool)].seed.tolist()
    if sorted(rf.seed.tolist()) != list(range(1, 8)):
        return b0, f"{tag}: {model} belum 7 seed di masukan ({sorted(rf.seed.tolist())}); kelas belum dinyatakan ({tag[:2]}-7)."
    k, kt, n = int(f.jenuh_seragam.sum()), int(f.jenuh_tak_seragam.sum()), len(f)
    kel = "A" if k <= 2 else ("B" if k >= 5 else "C")
    if model == "F1":
        arti = {"A": "kejenuhan seragam khas lapisan keluaran kita (tafsir D2-6 butir 1)",
                "B": "kejenuhan seragam tidak khas lapisan keluaran kita (tafsir D2-6 butir 2)",
                "C": "tidak tegas; dilaporkan per seed tanpa klaim (tafsir D2-6 butir 3)"}[kel]
    else:
        arti = {"A": "kejenuhan seragam Δp di blok 0 tidak terjadi pada modul resmi, jadi kejenuhan P1 terkait implementasi kita "
                     "(tafsir D3-6 butir 5)",
                "B": "kejenuhan seragam terjadi juga pada modul resmi (tafsir D3-6 butir 5)",
                "C": "tidak tegas; per seed tanpa klaim (tafsir D3-6 butir 5)"}[kel]
    txt = (f"{tag} {model}: jenuh seragam k = {k} dari {n} run dengan best.pt (ambang tetap dari 7); jenuh tak seragam {kt}; "
           f"tanpa best.pt {len(tanpa)} {tanpa}. KELAS {kel}: {arti}.")
    if model == "F1" and kel == "A" and kt >= 5:
        txt += " Pola tersendiri (butir 1): >= 5 seed jenuh tak seragam."
    if tanpa:
        txt = (f"PERINGATAN: {len(tanpa)} run {model} tanpa best.pt {tanpa}. Kelas di bawah sah hanya bila ketujuh run sudah selesai "
               f"dilatih dan run itu memang berakhir tanpa best.pt ({tag[:2]}-7); bila belum, jalankan ulang mode jalur setelah 7/7.\n" + txt)
    return b0, txt


def rpe_g1(tok):
    """D3-4 deskriptif: per (seed, blok) rerata atas citra |bias rpe|, |fitur hasil sampling|, dan rasionya (dari kolom mode jalur)."""
    if "rpe_rasio" not in tok or tok[tok.model == "G1"].empty:
        return pd.DataFrame()
    g = tok[tok.model == "G1"].copy()
    for c in ("rpe_abs", "xs_abs", "rpe_rasio"):
        g[c] = pd.to_numeric(g[c], errors="coerce")
    assert g[["rpe_abs", "xs_abs", "rpe_rasio"]].notna().all().all(), "G1: kolom rpe kosong di mode jalur"
    return g.groupby(["seed", "blok"], as_index=False).agg(H=("H", "median"), W=("W", "median"), rpe_abs=("rpe_abs", "mean"),
                                                          xs_abs=("xs_abs", "mean"), rpe_rasio=("rpe_rasio", "mean"))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    runs, info, tok = baca(sys.argv[1])
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    pesan = cek_konsistensi(runs, info, tok)
    print(f"Info: {info.get('n_citra_dipakai')} citra val dari {info.get('n_citra_val')}, imgsz {info.get('imgsz')}, "
          f"{info.get('perangkat')} {info.get('gpu')}")
    print(f"Run: {int(runs.ada.sum())}/{len(runs)} ada best.pt; cek argsort ulang gagal total {int(runs.cek_argsort_gagal.sum())}")
    tidak = runs[~runs.ada.astype(bool)].run.tolist()
    if tidak:
        print("Tanpa best.pt:", ", ".join(tidak))
    for s in pesan:
        print(s)
    if not len(tok):
        print("Tidak ada baris blok deformable.")
        return
    prb, pmb, pr = ringkas(tok, runs)
    prb.to_csv(out / "jalur_per_run_blok.csv", index=False)
    pmb.to_csv(out / "jalur_per_model_blok.csv", index=False)
    pr.to_csv(out / "jalur_per_run.csv", index=False)
    pd.set_option("display.width", 220)
    print("\nPer model (rerata antar-seed dari rerata semua citra), blok 0 dan rerata blok:")
    b0 = pmb[pmb.blok == 0][["model", "n_seed", "moved32_rerata", "moved32_sd", "frac_citra_aktif_rerata", "baris_rerata_rerata",
                            "baris_p95_rerata", "baris_maks_rerata", "frac_lintas_baris_rerata", "t_absmean_rerata",
                            "spat_px_norm_maks_rerata"]]
    print(b0.round(4).to_string(index=False))
    print("\nPer run (rerata atas blok):")
    print(pr.round(4).to_string(index=False))
    kd, teks = kelas_d2(prb, runs, "F1")
    _, teks_g1 = kelas_d2(prb, runs, "G1")
    kd.to_csv(out / "jalur_d2_kelas.csv", index=False)
    print("\nD2-4 per seed (blok 0, rerata semua citra val; ambang jenuh 0,99, moved32 0,10):")
    print(kd.groupby("model").agg(n=("seed", "size"), jenuh=("jenuh", "sum"), jenuh_seragam=("jenuh_seragam", "sum"),
                                  jenuh_tak_seragam=("jenuh_tak_seragam", "sum"), t_absmean_min=("t_absmean", "min"),
                                  moved32_maks=("moved32", "max")).round(4).to_string())
    print(teks)
    print(teks_g1)
    rg = rpe_g1(tok)
    if len(rg):
        rg.to_csv(out / "jalur_g1_rpe.csv", index=False)
        print("\nD3-4 G1 rpe (deskriptif): rasio rerata |bias rpe| / |fitur hasil sampling| per blok, rerata antar-seed:")
        print(rg.groupby("blok").agg(n_seed=("seed", "nunique"), H=("H", "median"), rpe_rasio=("rpe_rasio", "mean"),
                                     rpe_rasio_sd=("rpe_rasio", "std")).round(4).to_string())
    cs = cek_silang(tok, runs, sys.argv[3:])
    if len(cs):
        cs.to_csv(out / "cek_silang_monitor.csv", index=False)
        print(f"\nCek silang citra 0 vs monitor.csv (epoch terbaik): {len(cs)} pasang, |selisih| maks {cs.selisih.abs().max():.4f}, "
              f"median {cs.selisih.abs().median():.4f}")
        print(cs.groupby("model").selisih.agg(lambda v: float(np.abs(v).max())).rename("selisih_abs_maks").round(4).to_string())


if __name__ == "__main__":
    main()
