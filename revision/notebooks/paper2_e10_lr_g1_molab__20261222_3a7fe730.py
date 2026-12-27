import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="medium",
    app_title="Paper 2 Fase 13 grid-fix molab",
    auto_download=["html"],
)


@app.cell
def imports():
    import marimo as mo
    import os
    import sys
    import time
    import json
    import shutil
    import zipfile
    import base64
    import importlib
    from pathlib import Path

    return Path, base64, importlib, json, mo, os, shutil, sys, time, zipfile


@app.cell(hide_code=True)
def judul(mo):
    mo.md(r"""
    # Paper 2, Fase 13 di **molab**: run ulang grid-fix steel-pipe (resubmission IEEE Access)

    Versi marimo dari `Paper_2_fase_13_rerun_gridfix_steelpipe.ipynb` (Colab A100), untuk GPU RTX PRO 6000 di molab.
    **Satu run = atur `MODEL`, `SEED`, `RUN_MODE` di sel 1b, lalu Run all.** Latih jalan sendiri setelah pre-flight.
    Set molab: **7 seed per model** (B2, P1, kelima varian penempatan; aturan S7 di bagian 0).

    | `MODEL` | YAML (dibuat dari Mamba-YOLO-T, = konfigurasi rilis GitHub Paper 2) | params (nc 8) | blok DeformSS2D |
    |---|---|---|---|
    | `B2` | `Mamba-YOLO-T.yaml` (SS2D baseline; **jangkar platform molab**) | 5,986,912 | 0 |
    | `P1` | `DeMamba-YOLO-T.yaml` (penuh, capacity-matched) | 5,930,869 | 10 |
    | `P1-NoProj` | `DeMamba-YOLO-T-noproj.yaml` (tanpa batasan kapasitas, Table 5) | 6,329,230 | 10 |
    | `BackboneOnly` | `DeMamba-YOLO-T-backbone-only.yaml` | 5,952,204 | 6 |
    | `NeckOnly` | `DeMamba-YOLO-T-neck-only.yaml` | 5,965,577 | 4 |
    | `BB-Late` | `DeMamba-YOLO-T-bb-late.yaml` (stage 5, 7) | 5,964,057 | 4 |
    | `BB-Early` | `DeMamba-YOLO-T-bb-early.yaml` (stage 1, 3) | 5,975,059 | 2 |
    | `BB-Late-Alt` | `DeMamba-YOLO-T-bb-late-alt.yaml` (D-S-D) | 5,972,944 | 3 |

    **Tujuan.** Table 3 naskah (varian penempatan) masih memakai kode PRA-perbaikan (sha `cfed78de…`). Notebook ini melatih ulang
    dengan `deform_ss2d.py` **GRID-FIX** (sha `675445871a2e4d55…`, = P1 penuh, SWRD v1, P1-NoProj). Karena semua run Paper 2
    (termasuk B2) dilatih di A100, **B2 seed 1-7 dilatih juga di molab** sebagai jangkar: varian dibandingkan dgn B2 di GPU yang sama,
    dan B2 molab vs B2 A100 (seed 1-5) mengukur efek platform.

    **Identik dgn run Colab (diperiksa):** resep studi (SGD lr0 0.002, cos_lr False, 150 epoch, patience 0, batch 8, imgsz 640, AMP,
    `cache=True`, dari nol, mode deterministik, TF32 mati), torch 2.11.0+cu128, Ultralytics 8.2.29 bawaan Mamba-YOLO commit `51f7be9`,
    patch Fase 13 (1.1-1.4, 2.1, NP-1..NP-4, 3.1-3.3, 4.1, 4.2, 5.1, 6.1), YAML (sha256 dicek = rilis GitHub), jumlah params persis,
    **8 worker dataloader**. Jumlah worker dan `cache=True` menentukan aliran augmentasi: dgn cache RAM, buffer mosaic Ultralytics
    8.2.29 tetap berisi 63 citra terakhir yang di-cache (tanpa cache, buffer bergulir), dan pemeriksaan RAM Ultralytics membatalkan
    cache diam-diam bila RAM kurang. Sebelum epoch 1 dicek jumlah worker yang benar-benar dipakai (harus 8) dan cache RAM terpasang
    penuh; bila tidak, latih berhenti tanpa checkpoint.

    **Beda dgn Colab (dicatat di `summary.json`):** GPU (RTX PRO 6000 sm_120 vs A100), kernel `selective_scan` dibangun utk GPU ini,
    sumber data (rilis GitHub penulis vs salinan Kaggle; tripwire sama + sidik isi sha256 dicatat), CPU (8 worker berjalan di CPU
    efektif molab; bila `os.cpu_count()` < 8, patch 7.1 mencegah Ultralytics memotong jumlah worker; angka tidak berubah, hanya
    kecepatan), pemantau per epoch (`monitor.csv`: hanya membaca, tidak mengubah latih).

    **Google Drive (disarankan):** hasil dicerminkan ke **My Drive/demamba-yolowd/molab_paper2/**; run yang terputus dilanjutkan
    otomatis di sesi berikutnya (login, Run all dgn MODEL/SEED/RUN_MODE sama). Sesi molab maks. 12 jam; sesi menganggur > 90 menit
    dimatikan; berkas yang tidak tersalin ke Drive atau diunduh hilang saat sesi berakhir.
    """)
    return


@app.cell(hide_code=True)
def ket_aturan(mo):
    mo.md(r"""
    ## 0. Aturan (ditetapkan SEBELUM run pertama)

    **Dikunci (Fase 13, 21-22 Okt 2026), berlaku apa adanya:**

    1. **Kolaps** = kriteria final (a)+(b)+(c): (a) loss latih pernah NaN/inf; (b) `train/cls_loss` epoch 140 ≥ 1.5× minimumnya di
       epoch 1-140; (c) `train/cls_loss` epoch 140 ≥ 1.5× rerata cls_loss epoch 140 B2 steel-pipe s1-5 (**0.5452**, A100 → ambang 0.8178).
    2. **Run kolaps TIDAK diulang** dan tetap dilaporkan.
    3. **Run terputus** bukan run baru: Run all lagi dgn MODEL/SEED/RUN_MODE sama → dilanjutkan dari `last.pt`.
    4. **Probe resep** (`probe_adamw`, `probe_lr0.01`; P1 seed 1): "divergen" = kolaps menurut no. 1; probe tidak diulang.
    5. Semua hasil dipakai **apa adanya**, termasuk bila mengubah narasi.

    **Usulan baru (22 Nov 2026), BELUM disetujui penulis; diterapkan apa adanya dan dicatat:**

    - U1. Status kolaps tetap memakai acuan (c) A100 0.5452 (aturan terkunci). Rasio terhadap rerata B2 molab s1-7 dicatat
      sebagai informasi (`rasio_c_molab`) bila ketujuh run B2 molab sudah ada; tidak mengubah status.
    - U2. Pembanding utama varian molab = B2 molab, berpasangan per seed (Δ = varian − B2, positif = varian lebih baik, sesuai
      revisi tanda Δ untuk R1). Analisis statistik dibuat sebagai berkas `.py` terpisah, bukan di notebook ini.
    - U3. Bila kelima varian penempatan diulang, Table 3 diganti penuh dgn angka grid-fix molab; angka kode lama dipindah ke S4.
    - U4. `ULANG` 2 dan 3 (B2 & P1 seed 1, = R1.5 reviewer) dilaporkan semuanya dan tidak menggantikan run mana pun.

    **Disetujui penulis 22 Nov 2026 (12:45 WIB), sebelum ada satu pun hasil molab:**

    - S7. Set molab memakai **7 seed (1-7) per model** (B2, P1, kelima varian penempatan). Ditetapkan sebelum hasil, jadi bukan
      penambahan seed setelah melihat hasil. Set tidak dipotong kembali ke 5 bila waktu tidak cukup; run yang belum selesai
      dilaporkan sebagai belum selesai. Table 1 (A100, 5 seed) tidak berubah. P1-NoProj tidak diulang.
    """)
    return


@app.cell(hide_code=True)
def ket_konfigurasi(mo):
    mo.md(r"""
    ## 1. Konfigurasi: versi, resep, folder hasil

    Versi dipin = run Colab Fase 13. Hasil ditulis ke `p2gf_output/` di folder notebook (atau `/tmp/p2gf_output`): `output/<run>`,
    `analysis`, `kirim`, `kernel`. `TIME_BUDGET_H = 11`: latih berhenti rapi setelah epoch tersimpan sebelum batas sesi 12 jam.
    """)
    return


@app.cell
def konfigurasi(Path, mo, os, time):
    T0 = time.time()
    MAMBA_YOLO_GIT = "https://github.com/HZAI-ZJNU/Mamba-YOLO.git"
    MAMBA_YOLO_COMMIT = "51f7be9bd5ab907b6f7d2c91bb71ca5a4be063aa"           # = run Fase 13 (dicatat Sel 4a)
    TORCH_PIN, TV_PIN = "2.11.0+cu128", "0.26.0+cu128"                         # = run Fase 13
    TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
    CUDA_TOOLCHAIN = "12.8"                                                    # nvcc utk kernel = CUDA torch
    DATA_URL = ("https://github.com/huangyebiaoke/steel-pipe-weld-defect-detection/releases/download/1.0/"
                "steel-tube-dataset-all.zip")                                  # rilis 1.0 penulis (Yang et al. 2021)
    DATA_ZIP_BYTES = 810_549_416
    WORKERS = 8                                     # = run Colab (bawaan Ultralytics); aliran augmentasi bergantung jumlah worker
    EPOCHS = 150                                    # resep terkunci
    B2_CLS140_A100 = 0.5452                         # acuan kriteria (c), dikunci 22 Okt 2026 (B2 s1-5 steel-pipe, A100)
    TIME_BUDGET_H = 11.0                            # molab mematikan sesi pada 12 jam -> berhenti rapi lebih dulu
    # sha256 YAML model = berkas code/configs rilis GitHub Paper 2 (adamantoi84/deform_mamba_yolo_experiments, SHA256SUMS)
    YAML_SHA_RILIS = {
        "Mamba-YOLO-T.yaml": "c8d26b4270ee2130d0cf0debef7f511bc6260e5d397983d4c69cabe54aedf44e",
        "DeMamba-YOLO-T.yaml": "9c73c5fb30d5e9f227b3eba058be812a1ef9b5ae5b5ff1fe01145ea546db9cec",
        "DeMamba-YOLO-T-noproj.yaml": "3c8790fd9aa11ef8bc22ab6f2ae73ee649111f1651643b52a4f9cbdb7eb56dc6",
        "DeMamba-YOLO-T-backbone-only.yaml": "425d73864199d9c86d148cf6a4eac7cedc38583d05bc7eea339874f917f30564",
        "DeMamba-YOLO-T-neck-only.yaml": "708d3bb5777b013e825c3fe109e388185ca0f8227b48d6b42f601ba43390fbcb",
        "DeMamba-YOLO-T-bb-late.yaml": "c41900c70aa1205af286c8bf152bc9c44c76bce42824ed5d05a1bc18d0760843",
        "DeMamba-YOLO-T-bb-early.yaml": "00165e07877ce35bbf3d8515622e752eb0138c08dac3c211c546b6b51cd0980d",
        "DeMamba-YOLO-T-bb-late-alt.yaml": "5c7cb16a8951c09661a5da9f7af4df8ad637841c77a1ec000c7fef9de028ee7c",
    }

    NB_DIR = Path(mo.notebook_dir() or Path.cwd())
    RESULT_ROOT = NB_DIR / "p2gf_output"
    try:                                            # folder notebook bisa saja hanya-baca -> /tmp
        RESULT_ROOT.mkdir(parents=True, exist_ok=True)
        (RESULT_ROOT / ".uji_tulis").write_text("ok")
        (RESULT_ROOT / ".uji_tulis").unlink()
    except OSError:
        RESULT_ROOT = Path("/tmp/p2gf_output")
    OUT, ANALYS, KIRIM = RESULT_ROOT / "output", RESULT_ROOT / "analysis", RESULT_ROOT / "kirim"
    WORK, DATA_DIR = Path("/tmp/p2gf_work"), Path("/tmp/dsfm_data")   # zip steel-pipe sama dgn notebook DSF (tidak diunduh 2x)
    REPO = WORK / "Mamba-YOLO"
    for _d in (OUT, ANALYS, KIRIM, WORK, DATA_DIR):
        _d.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_VERBOSE"] = "False"            # sebelum ultralytics diimpor: tanpa progress bar per batch
    return (
        ANALYS,
        B2_CLS140_A100,
        CUDA_TOOLCHAIN,
        DATA_DIR,
        DATA_URL,
        DATA_ZIP_BYTES,
        EPOCHS,
        KIRIM,
        MAMBA_YOLO_COMMIT,
        MAMBA_YOLO_GIT,
        NB_DIR,
        OUT,
        REPO,
        RESULT_ROOT,
        T0,
        TIME_BUDGET_H,
        TORCH_INDEX,
        TORCH_PIN,
        TV_PIN,
        WORK,
        WORKERS,
        YAML_SHA_RILIS,
    )


@app.cell(hide_code=True)
def ket_pilih(mo):
    mo.md(r"""
    ## 1b. Pilih run (ubah di sini, lalu jalankan sel itu atau Run all)

    | variabel | isi |
    |---|---|
    | `MODEL` | `"B2"`, `"P1"`, `"P1-NoProj"`, `"BackboneOnly"`, `"NeckOnly"`, `"BB-Late"`, `"BB-Early"`, `"BB-Late-Alt"` · D1 (hanya `RUN_MODE = "d1"`): `"E1"`, `"E2"`, `"E3"`, `"E4a"`, `"E4b"`, `"E4c"`, `"E5"`, `"E6"`, `"F1"` (D2: P1 dgn keluaran offset tanpa bias, init bawaan spt DefMamba resmi), `"G1"` (D3: modul deformable scan DefMamba resmi lengkap) |
    | `SEED` | 1 sampai 7 (set molab = 7 seed per model, dikunci 22 Nov 2026; probe: hanya 1) |
    | `RUN_MODE` | `"utama"` (resep studi) · `"e9"` (E9, R1.4: B2/P1; E10: G1; seed 1 sampai 7, SGD lr0 = `E9_LR0`, selain lr0 identik resep studi) · `"probe_adamw"` (P1 seed 1, `optimizer="auto"` = AdamW lr 0.000833) · `"probe_lr0.01"` (P1 seed 1, SGD lr0 0.01) · `"d1"` (D1, R1.1/R1.2: E1 sampai E6, aturan D6; D2: F1; D3: G1) |
    | `E9_LR0` | hanya dipakai bila `RUN_MODE = "e9"`: `0.005` atau `0.01` (grid E9 disetujui 3 Des 2026; lr0 0.002 = set molab yang sudah ada) |
    | `ULANG` | `1` = run biasa · `2` / `3` = ulangan seed yang sama (hanya `B2`/`P1` seed 1, `utama`; R1.5: non-determinisme vs inisialisasi) |
    | `CACHE_RAM` | `True` (bawaan, = Colab) · `False` HANYA bila pre-flight menyatakan RAM tidak cukup; aliran augmentasi lalu berbeda dari Colab, nama run + `_nocache` |
    | `RUN_MODE = "jalur"` | **tanpa latih**: analisis jalur deformable (pasca-hasil, deskriptif) dari `best.pt` di Drive untuk `JALUR_MODELS` × seed 1..7, semua citra val (`JALUR_CITRA = None`). `MODEL`/`SEED`/`ULANG` diabaikan. Keluaran zip `p2gf_kirim_jalur_d1.zip` (sel 13) |

    Nama run: `gfm_<model>_seed<N>_150ep_lr<lr0>` (`gfm_` = grid-fix molab; tidak bertabrakan dgn folder Colab `gf_…`). E9: CSV terpisah
    `per_class_results_gridfix_molab_e9.csv`, label dataset `steelpipe_gfm_e9_lr<lr0>`; aturan di `e9-pencarian-lr-protokol.md` (G1: `e10-lr-g1-protokol.md`).
    D1: CSV `per_class_results_gridfix_molab_d1.csv`, label `steelpipe_gfm_d1`; aturan di `d1-kontrol-ablasi-protokol.md`.
    E1 kunci kedua offset · E2 K=4 vertikal (r 1,4) · E3 K=5 aditif (r 1,7, tanpa proj) · E5 offset spasial dikunci · E6 urutan dikunci,
    spasial ±2 px · E4a/E4b/E4c = pilot stabilizer 1/2/3 (AdamW lr 0.000833 spt probe; lr offset ×0,1 / ×0,01 / ×0,01 + clamp 0,5).
    Nama run D1: `gfm_<model>_seed<N>_150ep_lr0.002` (E4: `..._150ep_adamw0.000833`).
    **Jangan ubah dan jalankan sel ini selama latih berjalan.**
    """)
    return


@app.cell
def pilih_run(OUT, mo, pp):
    # ======================= PILIH RUN (ubah di sini, lalu jalankan sel ini) =======================
    MODEL = "G1"           # "B2" | "P1" | "P1-NoProj" | "BackboneOnly" | "NeckOnly" | "BB-Late" | "BB-Early" | "BB-Late-Alt"
    #                        D1 (RUN_MODE "d1"): "E1" | "E2" | "E3" | "E4a" | "E4b" | "E4c" | "E5" | "E6" | "F1" (D2) | "G1" (D3)
    #                        E10 (RUN_MODE "e9"): "G1" dgn E9_LR0 = 0.01 (seed 1..7 dulu), lalu 0.005
    SEED = 1               # 1..7 (set molab 7 seed, dikunci 22 Nov 2026; probe: 1)
    RUN_MODE = "e9"        # "utama" | "e9" | "probe_adamw" | "probe_lr0.01" | "d1" | "jalur"
    E9_LR0 = 0.01          # hanya RUN_MODE "e9": 0.005 | 0.01 (E9, R1.4; E10: G1)
    ULANG = 1              # 1 = run biasa | 2, 3 = ulangan seed sama (B2/P1 seed 1, utama)
    CACHE_RAM = True       # True = Colab | False hanya bila pre-flight menyatakan RAM tidak cukup (nama run + "_nocache")
    # -- hanya RUN_MODE "jalur" (analisis jalur deformable dari best.pt, tanpa latih; MODEL/SEED/ULANG diabaikan) --
    JALUR_MODELS = ["E1", "P1", "E2", "E3", "E4a", "E5", "E6", "F1", "G1"]   # seed 1..7 tiap model; run tanpa best.pt dilewati & dicatat
    JALUR_CITRA = None     # None = semua citra val; angka N = hanya N citra pertama (uji cepat)
    # ===============================================================================================
    if RUN_MODE == "jalur":                            # pre-flight memakai konfigurasi P1 (regresi params); tidak ada latih
        MODEL, SEED, ULANG = "P1", 1, 1
        assert set(JALUR_MODELS) <= {"P1", "E1", "E2", "E3", "E4a", "E5", "E6", "F1", "G1"} and JALUR_MODELS, f"JALUR_MODELS {JALUR_MODELS!r}"
        assert JALUR_CITRA is None or (isinstance(JALUR_CITRA, int) and JALUR_CITRA > 0), f"JALUR_CITRA {JALUR_CITRA!r}"
    assert MODEL in pp.MODEL_CONFIG, f"MODEL {MODEL!r} tidak dikenal: {list(pp.MODEL_CONFIG)}"
    assert SEED in (1, 2, 3, 4, 5, 6, 7), f"SEED {SEED!r} harus 1..7"
    assert RUN_MODE in ("utama", "e9", "probe_adamw", "probe_lr0.01", "d1", "jalur"), f"RUN_MODE {RUN_MODE!r}"
    _d1 = bool(pp.MODEL_CONFIG[MODEL].get("d1"))
    assert _d1 == (RUN_MODE == "d1") or (MODEL == "G1" and RUN_MODE == "e9"), f"MODEL {MODEL} hanya dgn RUN_MODE 'd1' (E1-E6, F1, G1; G1 juga 'e9') dan sebaliknya (dapat {RUN_MODE!r})"
    EXTRA_ARGS = {}                                    # argumen model.train() tambahan (hanya E4: resep AdamW = probe, D6-5)
    assert ULANG in (1, 2, 3), f"ULANG {ULANG!r} harus 1, 2, atau 3"
    assert CACHE_RAM in (True, False)
    if RUN_MODE in ("utama", "jalur"):
        OPTIMIZER, LR0 = "SGD", 0.002                  # resep terkunci (Section IV-C); jalur: tidak dipakai (tanpa latih)
    elif RUN_MODE == "e9":
        assert E9_LR0 in (0.005, 0.01), f"E9_LR0 {E9_LR0!r} harus 0.005 atau 0.01 (lr0 0.002 = RUN_MODE utama)"
        assert MODEL in ("B2", "P1", "G1") and ULANG == 1, "E9 hanya B2/P1 (aturan E9-2) dan G1 (E10), ULANG 1"
        OPTIMIZER, LR0 = "SGD", E9_LR0                 # E9-1: hanya lr0 berbeda dari resep studi
    elif RUN_MODE == "d1" and MODEL.startswith("E4"):
        assert ULANG == 1
        # D6-5: = pilihan 'auto' Ultralytics 8.2.29 di probe (AdamW, lr round(0.002*5/(4+8), 6), beta1 0.9, warmup_bias_lr 0),
        # ditulis eksplisit (aturan no. 9); weight_decay & lainnya = resep studi
        OPTIMIZER, LR0 = "AdamW", 0.000833
        EXTRA_ARGS = dict(momentum=0.9, warmup_bias_lr=0.0)
    elif RUN_MODE == "d1":
        assert ULANG == 1
        OPTIMIZER, LR0 = "SGD", 0.002                  # D6-1: resep studi persis
    elif RUN_MODE == "probe_adamw":
        OPTIMIZER, LR0 = "auto", 0.002                 # Ultralytics: AdamW lr 0.000833 (lr0 diabaikan) = run probe Fase 13
    else:
        OPTIMIZER, LR0 = "SGD", 0.01                   # lr SGD bawaan Ultralytics; selain itu identik resep studi
    if RUN_MODE.startswith("probe"):
        assert MODEL == "P1" and SEED == 1 and ULANG == 1, "Probe resep HANYA P1 seed 1 (aturan no. 4)"
    if ULANG != 1:
        assert RUN_MODE == "utama" and MODEL in ("B2", "P1") and SEED == 1, "ULANG 2/3 hanya B2/P1 seed 1, utama"
    _suf = ("" if ULANG == 1 else f"_ulang{ULANG}") + ("" if CACHE_RAM else "_nocache")
    if RUN_MODE == "jalur":
        RUN_NAME, CSV_TAG = "jalur_d1", "steelpipe_gfm_jalur"
    elif RUN_MODE == "d1":
        RUN_NAME = f"gfm_{MODEL.lower()}_seed{SEED}_150ep_" + (f"adamw{LR0}" if OPTIMIZER == "AdamW" else f"lr{LR0}") + _suf
        CSV_TAG = "steelpipe_gfm_d1"
    elif RUN_MODE in ("utama", "e9"):
        RUN_NAME = f"gfm_{MODEL.lower()}_seed{SEED}_150ep_lr{LR0}{_suf}"
        CSV_TAG = "steelpipe_gfm" if RUN_MODE == "utama" else f"steelpipe_gfm_e9_lr{LR0}"
    elif RUN_MODE == "probe_adamw":
        RUN_NAME, CSV_TAG = f"gfm_probe_adamw_p1_seed{SEED}_150ep{_suf}", "steelpipe_gfm_probe_adamw"
    else:
        RUN_NAME, CSV_TAG = f"gfm_probe_p1_seed{SEED}_150ep_lr{LR0}{_suf}", "steelpipe_gfm_probe_lr0.01"
    if not CACHE_RAM:
        CSV_TAG += "_nocache"
    assert RUN_NAME.startswith("gfm_") or RUN_MODE == "jalur"
    CONFIG_YAML = pp.MODEL_CONFIG[MODEL]["yaml"]
    EXPECTED_PARAMS, EXPECTED_NDEF = pp.MODEL_CONFIG[MODEL]["params"], pp.MODEL_CONFIG[MODEL]["ndef"]
    B2_REF_TAG = CSV_TAG if RUN_MODE == "e9" else "steelpipe_gfm" + ("" if CACHE_RAM else "_nocache")  # pembanding B2 seed sama
    OUT_CSV_NAME = {"utama": "per_class_results_gridfix_molab.csv", "e9": "per_class_results_gridfix_molab_e9.csv",
                    "d1": "per_class_results_gridfix_molab_d1.csv"}.get(
        RUN_MODE, "per_class_results_gridfix_molab_probe.csv")
    STATUS_CSV_NAME = "status_latih_gridfix_molab.csv"
    RUN_DIR = OUT / RUN_NAME
    _ket = {"utama": "resep studi SGD lr0 0.002", "e9": f"{'E10' if MODEL == 'G1' else 'E9'} (R1.4): SGD lr0 {LR0}, selain lr0 = resep studi",
            "probe_adamw": "PROBE optimizer=auto (AdamW lr 0.000833)",
            "probe_lr0.01": "PROBE SGD lr0 0.01",
            "d1": f"D1 {MODEL} ({pp.D1_SPEC[MODEL] if _d1 else ''}): {OPTIMIZER} lr0 {LR0}" + (f" {EXTRA_ARGS}" if EXTRA_ARGS else ""),
            "jalur": f"ANALISIS JALUR (tanpa latih): best.pt {JALUR_MODELS} seed 1..7, citra val {JALUR_CITRA or 'semua'}"}[RUN_MODE]
    mo.md(f"Run terpilih: **{RUN_NAME}** · {MODEL} ({CONFIG_YAML}, {EXPECTED_PARAMS:,} params, {EXPECTED_NDEF} DeformSS2D) · "
          f"seed {SEED} · {_ket} · cache RAM {CACHE_RAM}" + (f" · ulangan ke-{ULANG}" if ULANG != 1 else "")
          + (" · **P1 penuh di molab: hanya bila Table 3 seluruhnya dipindah ke molab (keputusan D10)**" if MODEL == "P1" and RUN_MODE == "utama" and ULANG == 1 else ""))
    return (
        B2_REF_TAG,
        CACHE_RAM,
        CONFIG_YAML,
        CSV_TAG,
        EXPECTED_NDEF,
        EXPECTED_PARAMS,
        EXTRA_ARGS,
        JALUR_CITRA,
        JALUR_MODELS,
        LR0,
        MODEL,
        OPTIMIZER,
        OUT_CSV_NAME,
        RUN_DIR,
        RUN_MODE,
        RUN_NAME,
        SEED,
        STATUS_CSV_NAME,
        ULANG,
    )


@app.cell(hide_code=True)
def ket_modul(mo):
    mo.md(r"""
    ## 2. Modul bantu & lingkungan sesi

    `molab_utils.py` dan `run_utils.py` = salinan apa adanya dari notebook DSF-Mamba molab (lingkungan, kernel, Drive, pemantau,
    kriteria kolaps a+b+c, uji perilaku grid-fix). `paper2_patch.py` = port Sel 2 dan Sel 4b Fase 13 (tripwire, patch, YAML).
    `deform_ss2d.py` grid-fix ditanam di notebook (base64; sha256 dicek sebelum dipakai).
    """)
    return


@app.cell
def modul_bantu(WORK, importlib, sys):
    _SRC = {
        "molab_utils.py": r'''"""Pembantu lingkungan molab (marimo cloud, GPU RTX PRO 6000) untuk notebook DSF-Mamba P1.

    Isi: laporan lingkungan, instalasi paket (pip ATAU uv), pin torch, kernel selective_scan (bangun dgn nvcc sistem,
    pasang wheel unggahan, atau stub utk arsitektur tanpa SS2D), unduh data steel-pipe dari rilis GitHub penulis,
    unduh Mamba-YOLO pada commit terkunci. Tidak mengimpor torch di tingkat modul (torch bisa saja baru dipasang).
    """
    import glob
    import importlib
    import importlib.metadata
    import os
    import platform
    import re
    import shutil
    import subprocess
    import sys
    import textwrap
    import urllib.request
    import zipfile
    from pathlib import Path


    _ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


    def run(cmd, check=True, **kw):
        """subprocess dgn keluaran ditangkap (tanpa kode warna ANSI); bila gagal, tampilkan baris error + 25 baris terakhir."""
        env = dict(kw.pop("env", None) or os.environ)
        env["PYTHON_COLORS"] = "0"                       # traceback python 3.13 tanpa warna (Jupyter bisa men-set FORCE_COLOR)
        env.setdefault("NO_COLOR", "1")
        r = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", env=env, **kw)
        r.stdout, r.stderr = _ANSI.sub("", r.stdout or ""), _ANSI.sub("", r.stderr or "")
        if check and r.returncode != 0:
            lines = (r.stdout + "\n" + r.stderr).strip().splitlines()
            errs = [ln for ln in lines if re.search(r"error|fatal|FAILED|No such file", ln, re.I) and "error_prefix" not in ln][:15]
            tail = "\n".join((["--- baris error ---"] + errs if errs else []) + ["--- akhir keluaran ---"] + lines[-25:])
            raise RuntimeError(f"perintah gagal ({r.returncode}): {' '.join(map(str, cmd))}\n{tail}")
        return r


    def dist_version(name):
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            return None


    def pip_cmd():
        """Perintah 'install' utk interpreter kernel ini: pip bila ada; bila tidak (venv uv), `uv pip --python`."""
        if run([sys.executable, "-m", "pip", "--version"], check=False).returncode == 0:
            return [sys.executable, "-m", "pip", "install"]
        uv = shutil.which("uv")
        if uv:
            return [uv, "pip", "install", "--python", sys.executable]
        run([sys.executable, "-m", "ensurepip", "--upgrade"])
        return [sys.executable, "-m", "pip", "install"]


    def pip_install(args, quiet=True):
        cmd = pip_cmd() + (["-q"] if quiet else []) + list(args)
        env = dict(os.environ, PIP_NO_CACHE_DIR="1", UV_NO_CACHE="1")   # torch+nvidia ~3 GB: jangan disimpan 2x di cache
        try:
            run(cmd, env=env)
        except RuntimeError as e:
            if "externally" not in str(e).lower():                     # PEP 668: python sistem yg dikelola distro
                raise
            run(cmd + ["--break-system-packages"], env=env)
        importlib.invalidate_caches()


    def import_ok(stmt):
        """Uji impor di proses TERPISAH (impor gagal tidak meninggalkan modul rusak di kernel)."""
        r = run([sys.executable, "-c", stmt], check=False)
        return r.returncode == 0, ((r.stderr or "").strip().splitlines() or [""])[-1]


    # ----------------------------------------------------------------------------- laporan lingkungan
    def nvcc_info():
        """nvcc sistem pertama (urutan nvcc_all) atau None."""
        a = nvcc_all()
        return a[0] if a else None


    def nvcc_all():
        """Semua nvcc sistem (CUDA_HOME/CUDA_PATH, /usr/local/cuda*, PATH), tanpa duplikat -> list dict(path, home, version)."""
        cands = [Path(os.environ[e]) / "bin" / "nvcc" for e in ("CUDA_HOME", "CUDA_PATH") if os.environ.get(e)]
        cands += [Path(p) / "bin" / "nvcc" for p in sorted(glob.glob("/usr/local/cuda*"), reverse=True)]
        if shutil.which("nvcc"):
            cands.append(Path(shutil.which("nvcc")).resolve())
        seen, out = set(), []
        for c in cands:
            if not c.exists() or c.resolve() in seen:
                continue
            seen.add(c.resolve())
            m = re.search(r"release (\d+)\.(\d+)", run([str(c), "--version"], check=False).stdout or "")
            if m:
                out.append(dict(path=str(c), home=str(c.parent.parent), version=f"{m.group(1)}.{m.group(2)}"))
        return out


    def pick_nvcc(cands, want):
        """nvcc sistem yg boleh dipakai: mayor = mayor CUDA torch dan versi >= want (mis. '12.8'); yg terbaru."""
        w = tuple(int(x) for x in want.split("."))
        ok = [c for c in cands if tuple(int(x) for x in c["version"].split(".")) >= w and c["version"].split(".")[0] == want.split(".")[0]]
        return max(ok, key=lambda c: tuple(int(x) for x in c["version"].split("."))) if ok else None


    def gpu_info():
        if not shutil.which("nvidia-smi"):
            return None
        r = run(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version,memory.total", "--format=csv,noheader"], check=False)
        if r.returncode != 0 or not r.stdout.strip():
            return None
        name, cap, drv, mem = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
        return dict(name=name, compute_cap=cap, driver=drv, memory=mem)


    def cpu_count_eff():
        """CPU yg benar-benar boleh dipakai: min(afinitas, kuota cgroup). os.cpu_count() di kontainer bisa = CPU host."""
        n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        try:
            q, per = open("/sys/fs/cgroup/cpu.max").read().split()[:2]          # cgroup v2: "400000 100000" / "max 100000"
            if q != "max":
                n = min(n, max(1, int(int(q) / int(per))))
        except Exception:
            try:                                                                  # cgroup v1
                q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
                per = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
                if q > 0:
                    n = min(n, max(1, q // per))
            except Exception:
                pass
        return n


    def gcc_major():
        gxx = shutil.which("g++") or shutil.which("c++")
        if not gxx:
            return None
        m = re.match(r"(\d+)", run([gxx, "-dumpversion"], check=False).stdout.strip())
        return int(m.group(1)) if m else None


    def python_h():
        """Header Python.h (dibutuhkan utk membangun ekstensi C++); None bila paket python-dev tidak ada."""
        import sysconfig
        p = Path(sysconfig.get_paths()["include"]) / "Python.h"
        return str(p) if p.exists() else None


    def env_report(paths=()):
        gcc = shutil.which("g++") or shutil.which("c++")
        rep = dict(
            python=sys.version.split()[0], platform=platform.platform(), executable=sys.executable,
            pip=run([sys.executable, "-m", "pip", "--version"], check=False).returncode == 0, uv=shutil.which("uv"),
            torch_terpasang=dist_version("torch"), torchvision_terpasang=dist_version("torchvision"),
            torch_sudah_diimpor="torch" in sys.modules, numpy=dist_version("numpy"), marimo=dist_version("marimo"),
            gpu=gpu_info(), nvcc=nvcc_info(), cxx=(run([gcc, "--version"], check=False).stdout.splitlines() or [""])[0] if gcc else None,
            python_h=python_h(), git=shutil.which("git"), cpu=os.cpu_count(), cpu_efektif=cpu_count_eff(),
            ram_gb=round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30, 1) if hasattr(os, "sysconf") else None,
        )
        for p in paths:
            p = Path(p)
            p.mkdir(parents=True, exist_ok=True)
            rep[f"disk_bebas_gb[{p}]"] = round(shutil.disk_usage(p).free / 2 ** 30, 1)
        return rep


    # ----------------------------------------------------------------------------- torch
    def ensure_torch(pin, tv_pin, index_url):
        """Pasang torch/torchvision versi terkunci bila berbeda. Harus dipanggil SEBELUM torch diimpor."""
        if dist_version("torch") == pin and dist_version("torchvision") == tv_pin:
            return "sudah sesuai"
        if "torch" in sys.modules:
            raise RuntimeError(f"torch {dist_version('torch')} sudah ter-impor di kernel ini, padahal harus {pin}. "
                               "Restart kernel (menu notebook -> Restart kernel), lalu jalankan ulang.")
        print(f"memasang torch {pin} + torchvision {tv_pin} dari {index_url} (±3 GB, beberapa menit)...", flush=True)
        pip_install([f"torch=={pin}", f"torchvision=={tv_pin}", "--index-url", index_url])
        got = (dist_version("torch"), dist_version("torchvision"))
        assert got == (pin, tv_pin), f"pemasangan torch gagal: {got} != {(pin, tv_pin)}"
        return "dipasang"


    # ----------------------------------------------------------------------------- unduhan
    def _ssl_ctx_certifi():
        import ssl
        try:
            import certifi
        except ImportError:
            return None
        return ssl.create_default_context(cafile=certifi.where())


    def download(url, dst, expected_size=None, log=print, chunk=1 << 22, tries=3, timeout=120):
        import ssl
        import time
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists() and expected_size and dst.stat().st_size == expected_size:
            log(f"sudah ada: {dst.name} ({expected_size / 2 ** 20:.0f} MiB)")
            return dst
        tmp = dst.with_suffix(dst.suffix + ".part")
        ctx = None
        for k in range(1, tries + 1):
            try:
                with urllib.request.urlopen(url, timeout=timeout, context=ctx) as r, open(tmp, "wb") as f:
                    total = int(r.headers.get("Content-Length") or 0)
                    got, step = 0, max(total // 10, 1)
                    nxt = step
                    while True:
                        b = r.read(chunk)
                        if not b:
                            break
                        f.write(b)
                        got += len(b)
                        if total and got >= nxt:
                            log(f"  unduh {dst.name}: {100 * got / total:.0f}%")
                            nxt += step
                if total and got != total:
                    raise ConnectionError(f"unduhan terpotong: {got}/{total} byte")
                break
            except Exception as e:
                ssl_err = isinstance(e, ssl.SSLError) or isinstance(getattr(e, "reason", None), ssl.SSLError)
                if ssl_err and ctx is None and _ssl_ctx_certifi() is not None:
                    ctx = _ssl_ctx_certifi()                 # CA sistem tak ada/usang -> pakai bundel certifi
                    log(f"  {dst.name}: galat SSL ({e}); ulang dgn sertifikat certifi")
                elif k == tries:
                    raise
                else:
                    log(f"  {dst.name}: percobaan {k}/{tries} gagal ({type(e).__name__}: {str(e)[:120]}); ulang 10 dtk lagi")
                    time.sleep(10)
        if expected_size is not None:
            assert tmp.stat().st_size == expected_size, f"{dst.name}: ukuran {tmp.stat().st_size} != {expected_size}"
        tmp.replace(dst)
        return dst


    def sha256_file(path):
        import hashlib
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 22), b""):
                h.update(b)
        return h.hexdigest()


    def extract_prefix(zip_path, prefix, dst):
        """Ekstrak hanya anggota zip ber-awalan `prefix` (mis. 'steel-tube-dataset-all/yolo/')."""
        n = 0
        with zipfile.ZipFile(zip_path) as z:
            for m in z.infolist():
                if m.filename.startswith(prefix):
                    z.extract(m, dst)
                    n += 1
        assert n > 0, f"tidak ada anggota '{prefix}' di {zip_path}"
        return n


    def steel_tripwire(base, expected=(("train2021", 2726), ("val2021", 682)), total_obj=6783, val_obj=1381):
        """Tripwire isi dataset steel-pipe (= sel DATA Fase 13): jumlah citra per split, label valid, jumlah objek."""
        ext = {".jpg", ".jpeg", ".png", ".bmp"}
        tot, val, lines = 0, 0, []
        for sp, n in expected:
            imgs = [p for p in glob.glob(f"{base}/images/{sp}/*") if os.path.splitext(p)[1].lower() in ext]
            stems = {os.path.splitext(os.path.basename(p))[0] for p in imgs}
            labs = [p for p in glob.glob(f"{base}/labels/{sp}/*.txt") if os.path.splitext(os.path.basename(p))[0] in stems]
            assert len(imgs) == n, f"{sp}: {len(imgs)} citra, harus {n}"
            k = 0
            for p in labs:
                for ln in open(p).read().splitlines():
                    if ln.strip():
                        r = ln.split()
                        assert len(r) == 5 and 0 <= int(r[0]) < 8, f"label rusak: {p}"
                        k += 1
            tot += k
            val += k if sp == "val2021" else 0
            lines.append(f"{sp}: {len(imgs)} citra, {len(labs)} berkas label, {k} objek")
        assert (tot, val) == (total_obj, val_obj), f"objek {tot}/{val}, harus {total_obj}/{val_obj}"
        for c in glob.glob(f"{base}/labels/*.cache"):
            os.remove(c)
        return lines


    def fetch_repo(url_git, commit, dst, log=print):
        """Mamba-YOLO pada commit terkunci: git (bila ada) atau arsip zip GitHub. Mengembalikan commit terverifikasi."""
        dst = Path(dst)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            shutil.rmtree(dst)
        if shutil.which("git"):
            genv = dict(os.environ, GIT_TERMINAL_PROMPT="0")        # jangan pernah menunggu prompt kredensial
            try:
                run(["git", "clone", "-q", "--depth", "1", url_git, str(dst)], env=genv)
                head = run(["git", "-C", str(dst), "rev-parse", "HEAD"]).stdout.strip()
                if head != commit:
                    run(["git", "-C", str(dst), "fetch", "-q", "--depth", "1", "origin", commit], env=genv)
                    run(["git", "-C", str(dst), "checkout", "-q", commit])
                    head = run(["git", "-C", str(dst), "rev-parse", "HEAD"]).stdout.strip()
                assert head == commit, f"HEAD {head} != {commit}"
                return head, "git"
            except Exception as e:  # git gagal (jaringan/proxy) -> coba arsip zip
                _m = str(e).split("--- baris error ---\n", 1)
                _l = (_m[1] if len(_m) > 1 else _m[0]).strip().splitlines()
                log(f"git gagal ({(_l[0] if _l else type(e).__name__)[:200]}); coba arsip zip GitHub")
                if dst.exists():
                    shutil.rmtree(dst)
        z = download(url_git.removesuffix(".git") + f"/archive/{commit}.zip", dst.parent / f"mamba-yolo-{commit[:12]}.zip", log=log)
        tmp = dst.parent / f"_x_{commit[:12]}"
        if tmp.exists():
            shutil.rmtree(tmp)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(tmp)
        top = [p for p in tmp.iterdir() if p.is_dir()]
        assert len(top) == 1 and top[0].name.endswith(commit), f"isi arsip tak terduga: {top}"
        shutil.move(str(top[0]), str(dst))
        shutil.rmtree(tmp)
        return commit, "zip"


    # ----------------------------------------------------------------------------- kernel selective_scan
    def patch_ss_setup(setup_py, arch):
        """setup.py selective_scan: bangun HANYA modul 'core' (satu-satunya yg dipakai Mamba-YOLO) utk arsitektur GPU ini."""
        t = Path(setup_py).read_text()
        old_modes = 'MODES = ["core", "ndstate", "oflex"]\n'
        assert t.count(old_modes) == 1, "MODES di setup.py tak ditemukan"
        t = t.replace(old_modes, 'MODES = ["core"]  # molab: hanya core\n')
        gl = re.findall(r'.*cc_flag\.extend\(\["-gencode", "arch=compute_\d+,code=sm_\d+"\]\)\n', t)
        assert len(gl) == 3, f"baris gencode tak terduga: {gl}"
        t = t.replace(gl[0], f'    cc_flag.extend(["-gencode", "arch=compute_{arch},code=sm_{arch}"])  # molab: arsitektur GPU ini\n')
        for g in gl[1:]:
            t = t.replace(g, "")
        assert t.count("    if gencode_sm90:\n") == 1, "blok gencode_sm90 tak ditemukan"
        t = t.replace("    if gencode_sm90:\n", "")   # blok if yg kini kosong (baris sm_90 sudah dihapus)
        Path(setup_py).write_text(t)
        compile(t, str(setup_py), "exec")
        return t


    def pip_nvidia_includes(cuda_major=None):
        """Folder header pustaka CUDA dari paket pip nvidia-* (terpasang bersama torch): cusparse.h, cublas_v2.h, dst.
        Dibutuhkan header ATen/CUDA torch; toolchain yg hanya berisi nvcc tidak menyediakannya.
        cuda_major: buang folder 'nvidia/cuNN/include' dgn NN != cuda_major (sisa paket torch CUDA lain -> header bentrok)."""
        import importlib.util
        spec = importlib.util.find_spec("nvidia")
        dirs = []
        for base in (list(spec.submodule_search_locations) if spec and spec.submodule_search_locations else []):
            for d in sorted(glob.glob(os.path.join(base, "*", "include"))):
                m = re.fullmatch(r"cu(\d+)", Path(d).parent.name)
                if cuda_major is not None and m and int(m.group(1)) != int(cuda_major):
                    continue
                dirs.append(d)
        return dirs


    def build_ss_wheel(repo, work, nvcc, cap, log=print, extra_env=None):
        """Bangun wheel selective_scan_cuda_core dgn nvcc (sistem atau conda NVIDIA). Mengembalikan path wheel."""
        arch = f"{cap[0]}{cap[1]}"
        gmaj = gcc_major()
        if gmaj is None:
            raise RuntimeError("g++ tidak ada di image ini -> kernel tidak bisa dibangun di sini. " + WHEEL_HINT)
        if python_h() is None:
            raise RuntimeError("Python.h (header python-dev) tidak ada -> ekstensi tidak bisa dibangun di sini. " + WHEEL_HINT)
        src = Path(work) / "ss_build"
        if src.exists():
            shutil.rmtree(src)
        shutil.copytree(Path(repo) / "selective_scan", src)
        patch_ss_setup(src / "setup.py", arch)
        for mod, pkg in (("ninja", "ninja"), ("packaging", "packaging"), ("setuptools", "setuptools"), ("wheel", "wheel")):
            if not import_ok(f"import {mod}")[0]:
                pip_install([pkg])
        if not import_ok("from wheel.bdist_wheel import bdist_wheel")[0]:   # setup.py lama mengimpor modul ini
            pip_install(["wheel<0.46"])
        nv = tuple(int(x) for x in nvcc["version"].split(".")[:2])
        cpath = os.pathsep.join(pip_nvidia_includes(nv[0]) + ([os.environ["CPATH"]] if os.environ.get("CPATH") else []))
        env = dict(os.environ, CUDA_HOME=nvcc["home"], TORCH_CUDA_ARCH_LIST=f"{cap[0]}.{cap[1]}", CPATH=cpath,
                   MAX_JOBS=str(cpu_count_eff()), PATH=str(Path(nvcc["path"]).parent) + os.pathsep + os.environ.get("PATH", ""))
        gmax = 14 if nv >= (12, 8) else 13 if nv >= (12, 4) else 12      # batas host compiler resmi nvcc 12.x
        # Tabel batas g++ di PyTorch lama lebih ketat dari nvcc (torch 2.11: CUDA 12.8 -> g++ < 14, padahal nvcc 12.8
        # resmi menerima g++ 14; torch baru sudah < 15). Cek torch dilewati; batas sebenarnya tetap diperiksa nvcc sendiri
        # (crt/host_config.h), dan -allow-unsupported-compiler hanya dipakai di atas batas nvcc (di bawah).
        env["TORCH_DONT_CHECK_COMPILER_ABI"] = "1"
        log(f"g++ {gmaj}, nvcc {nvcc['version']}: cek batas g++ PyTorch dilewati (batas sebenarnya dicek nvcc)")
        if nv[0] == 12 and gmaj > gmax:                                     # g++ lebih baru dari yg didukung nvcc
            env["NVCC_APPEND_FLAGS"] = (env.get("NVCC_APPEND_FLAGS", "") + " -allow-unsupported-compiler").strip()
            log(f"g++ {gmaj} > {gmax} (batas nvcc {nvcc['version']}) -> -allow-unsupported-compiler")
        env.update(extra_env or {})   # hanya utk uji offline
        out = Path(work) / "ss_wheel"
        if out.exists():
            shutil.rmtree(out)
        log(f"build selective_scan (core, sm_{arch}, nvcc {nvcc['version']})... beberapa menit")
        run([sys.executable, "setup.py", "-q", "bdist_wheel", "-d", str(out)], cwd=src, env=env)
        whl = sorted(out.glob("selective_scan-*.whl"))
        assert len(whl) == 1, whl
        return whl[0]


    WHEEL_HINT = (f"Unggah molab_kernel_cadangan_sm120.zip apa adanya (atau wheel cp{sys.version_info.major}{sys.version_info.minor} "
                  "di dalamnya) ke folder notebook lewat pengunggah/sidebar berkas, lalu jalankan ulang sel kernel.")


    def find_kernel_wheels(dirs, py_tag, work):
        """Wheel selective_scan utk python `py_tag` (mis. 'cp312') di `dirs` (+1 tingkat subfolder): berkas .whl lepas
        atau di dalam molab_kernel_cadangan*.zip. Nama yg diubah browser ('... (1).whl') dinormalkan (pip menolaknya)."""
        work = Path(work)
        pat = re.compile(r"(selective_scan-[0-9.]+-(cp\d+)-(cp\d+)-linux_x86_64)")
        found = []
        for d in dirs:
            d = Path(d)
            if not d.is_dir():
                continue
            for z in list(d.glob("molab_kernel_cadangan*.zip")) + list(d.glob("*/molab_kernel_cadangan*.zip")):
                try:
                    with zipfile.ZipFile(z) as zf:
                        for n in zf.namelist():
                            m = pat.fullmatch(Path(n).name.removesuffix(".whl"))
                            if m and m.group(2) == py_tag:
                                (work / "dari_zip").mkdir(parents=True, exist_ok=True)
                                out = work / "dari_zip" / Path(n).name
                                out.write_bytes(zf.read(n))
                                found.append(out)
                except zipfile.BadZipFile:
                    continue
            found += list(d.glob("selective_scan-*.whl")) + list(d.glob("*/selective_scan-*.whl"))
        res, seen = [], set()
        for w in found:
            m = pat.match(w.name)
            if not m or m.group(2) != py_tag:
                continue
            if w.name != m.group(1) + ".whl":            # mis. 'selective_scan-...-linux_x86_64 (1).whl'
                (work / "nama_normal").mkdir(parents=True, exist_ok=True)
                w2 = work / "nama_normal" / (m.group(1) + ".whl")
                shutil.copy(w, w2)
                w = w2
            key = sha256_file(w)                         # wheel yg sama (lepas & di dalam zip) dicoba sekali saja
            if key not in seen:
                seen.add(key)
                res.append(w)
        return res


    SS_TEST = textwrap.dedent(r"""
        import sys, torch, selective_scan_cuda_core as ss
        torch.manual_seed(0)
        b, d, n, L = 2, 8, 4, 96
        dev = "cuda"
        u = torch.randn(b, d, L, device=dev); delta = torch.rand(b, d, L, device=dev) * 0.5
        A = -torch.rand(d, n, device=dev) - 0.1; B = torch.randn(b, 1, n, L, device=dev); C = torch.randn(b, 1, n, L, device=dev)
        D = torch.randn(d, device=dev); db = torch.rand(d, device=dev) * 0.1
        out = ss.fwd(u, delta, A, B, C, D, db, True, 1)[0]
        dl = torch.nn.functional.softplus(delta + db[:, None])
        x = torch.zeros(b, d, n, device=dev); ys = []
        for t in range(L):
            x = torch.exp(dl[:, :, t, None] * A) * x + dl[:, :, t, None] * B[:, 0, :, t][:, None] * u[:, :, t, None]
            ys.append((x * C[:, 0, :, t][:, None]).sum(-1))
        ref = torch.stack(ys, -1) + u * D[:, None]
        err = float(((out - ref).abs() / (ref.abs() + 1e-2)).max())
        g = ss.bwd(u, delta, A, B, C, D, db, torch.ones_like(out), ss.fwd(u, delta, A, B, C, D, db, True, 1)[1], True, 1)
        ok = err < 1e-3 and all(bool(torch.isfinite(t).all()) for t in g[:7])
        print(f"galat_relatif_maks={err:.2e} bwd_finite={ok}")
        sys.exit(0 if ok else 1)
    """)


    def kernel_selftest():
        """Uji fungsional kernel di GPU (proses terpisah): fwd vs referensi PyTorch (fp32), bwd finite."""
        r = run([sys.executable, "-c", SS_TEST], check=False)
        return r.returncode == 0, (r.stdout.strip() or ((r.stderr or "").strip().splitlines() or [""])[-1])


    STUB = (
        "# STUB selective_scan_cuda_core (BUKAN kernel). Hanya agar Mamba-YOLO bisa diimpor utk arsitektur TANPA SS2D\n"
        "# (dsf, dsf_dil). Bila terpanggil, berarti arsitektur membutuhkan kernel asli -> berhenti.\n"
        "IS_STUB = True\n\n\n"
        "def fwd(*a, **k):\n"
        "    raise RuntimeError('selective_scan STUB dipanggil: arsitektur ini membutuhkan kernel selective_scan asli')\n\n\n"
        "bwd = fwd\n"
    )


    def install_stub(dirpath):
        d = Path(dirpath)
        d.mkdir(parents=True, exist_ok=True)
        (d / "selective_scan_cuda_core.py").write_text(STUB)
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        return d / "selective_scan_cuda_core.py"


    # ----------------------------------------------------------------------------- toolchain nvcc dari kanal conda NVIDIA
    # Dipakai HANYA bila image tidak punya nvcc yg cocok. Paket resmi NVIDIA (conda.anaconda.org/nvidia), versi & sha256
    # dikunci (closure dependensi dihitung dari repodata kanal 30 Okt 2026; libgcc/libstdc++/sysroot = milik sistem).
    CONDA_CUDA_PINS = {
     "12.8": {
      "cuda-cccl": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-cccl-12.8.90-0.conda",
       "sha256": "0b2d403a67b3f6059d5ae9e2deafbe2de8567dbab4a5b15262c8f6cd7f3c7724",
       "size": 17222
      },
      "cuda-cccl_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-cccl_linux-64-12.8.90-0.conda",
       "sha256": "cbde774232656eafafe8fc28419b8b71948f5bab46bcc9c351482624c4c99c83",
       "size": 1060399
      },
      "cuda-crt-dev_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-crt-dev_linux-64-12.8.93-0.conda",
       "sha256": "f19a2c2282ff8407af89c79420a1204c54b80884fde8d54135920357abd7572a",
       "size": 84148
      },
      "cuda-crt-tools": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-crt-tools-12.8.93-0.conda",
       "sha256": "7b2189252fdb1892cf6ebd14058bf292ec843b261a2d45aa1d8d36d3600a94b4",
       "size": 19216
      },
      "cuda-cudart": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-cudart-12.8.90-0.conda",
       "sha256": "879f0dbda4464c0f9b4158e8bd6e521833ac95be3df9d432e988b10bbb0f54f8",
       "size": 17666
      },
      "cuda-cudart-dev": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-cudart-dev-12.8.90-0.conda",
       "sha256": "9fa2b5cd8ccc8431638988936dd920741c38f46fd69956ade54ab91db30c3654",
       "size": 17741
      },
      "cuda-cudart-dev_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-cudart-dev_linux-64-12.8.90-0.conda",
       "sha256": "5c0ff9456d2d0c39041ac7e1e4408508d61413517ba3162c953113b573da9d8e",
       "size": 381830
      },
      "cuda-cudart-static": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-cudart-static-12.8.90-0.conda",
       "sha256": "8e93a18c81e510d62289178d3344af3865bcbe37b694c7890a1919217fd31a2e",
       "size": 17369
      },
      "cuda-cudart-static_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-cudart-static_linux-64-12.8.90-0.conda",
       "sha256": "ac6513f0b9790695c715865b2cbc5ddfc670e98c16a8a2e5f46899da24811143",
       "size": 980032
      },
      "cuda-cudart_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-cudart_linux-64-12.8.90-0.conda",
       "sha256": "e4bbba74a1a3dc6d2eed22e99eec02c11bd954b19152329618a7486b779b0e6e",
       "size": 188018
      },
      "cuda-driver-dev_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-driver-dev_linux-64-12.8.90-0.conda",
       "sha256": "639177902c15b8e75e8c48fe0ff0a4bb29648b1752a3819711d25a7de9d0078e",
       "size": 31649
      },
      "cuda-nvcc-dev_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-nvcc-dev_linux-64-12.8.93-0.conda",
       "sha256": "e0ad50b1841ad3969aa19a9358aba6a72b85c00f6f5e4abd43d911e23ae9f7df",
       "size": 13247399
      },
      "cuda-nvcc-impl": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-nvcc-impl-12.8.93-0.conda",
       "sha256": "b0fb0b9f13e08253aa0055f59b252acf14d491ef4fad0137ff1844c0756b4770",
       "size": 18824
      },
      "cuda-nvcc-tools": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-nvcc-tools-12.8.93-0.conda",
       "sha256": "06de41a38e95df52dfa1cfa331b1db12ff72b217b09f00daef3e7562842307de",
       "size": 25679347
      },
      "cuda-nvcc_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-nvcc_linux-64-12.8.93-0.conda",
       "sha256": "dad809630c9a74f0d0ca956c7b40300b89ef393dbf6b06a7c70281d8c28c4992",
       "size": 20074
      },
      "cuda-nvvm-dev_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-nvvm-dev_linux-64-12.8.93-0.conda",
       "sha256": "3b353611e0b895f697142097cd0aa14e1d6aa135ce81676d5e201adfb532287f",
       "size": 17304
      },
      "cuda-nvvm-impl": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-nvvm-impl-12.8.93-0.conda",
       "sha256": "f000a6f3153b5e25546b576353ac9564caa5c7c63373491103f088bab0f4f794",
       "size": 21773749
      },
      "cuda-nvvm-tools": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-nvvm-tools-12.8.93-0.conda",
       "sha256": "08965ff982a2b7d986a06c69223a21f5a3b115c059c382455e87a824084ea08f",
       "size": 24653477
      },
      "cuda-version": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-version-12.8-h5d125a7_4.conda",
       "sha256": "5c3fc8c1dd42d6546ba3a3f2765fd4b0752b63a6833c9530ee1ea8b8b9188351",
       "size": 22299
      }
     },
     "13.0": {
      "cuda-cccl": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-cccl-13.0.85-h6a26bb4_1.conda",
       "sha256": "ffeee9adc5655825b8a7851acc6bade054b322f50e6ab460faa66fb1de6ca58c",
       "size": 18311
      },
      "cuda-cccl_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-cccl_linux-64-13.0.85-1.conda",
       "sha256": "693bee3487a484e1d6cb3f7f994d5433df7a698e94116272dc04da25cc542a26",
       "size": 1151590
      },
      "cuda-crt-dev_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-crt-dev_linux-64-13.0.88-0.conda",
       "sha256": "83fc861daf59475c31e69ffd7ee58f9c4049099a01cdd6bde59bd9edc992a97e",
       "size": 86152
      },
      "cuda-crt-tools": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-crt-tools-13.0.88-0.conda",
       "sha256": "4cc402d170d9519470df95a5a593cdce4eea82f55586a90ee521ad5b752a2300",
       "size": 20243
      },
      "cuda-cudart": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-cudart-13.0.96-ha533d76_1.conda",
       "sha256": "139c939d14fa7db1c84b88e199f2ea4be1e3cac2ff1aaa786e8c8e575848a750",
       "size": 18865
      },
      "cuda-cudart-dev": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-cudart-dev-13.0.96-h3b4bcfc_1.conda",
       "sha256": "cfa6a91e5ec9a761e440dad558c70762fe157375455ed4c9f261b87876b55c91",
       "size": 18838
      },
      "cuda-cudart-dev_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-cudart-dev_linux-64-13.0.96-hbe36340_1.conda",
       "sha256": "1d55c7decfec0b60b1c7121f13c7bef7973bd62af7c0e6d16e492e9c5986dc84",
       "size": 379132
      },
      "cuda-cudart-static": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-cudart-static-13.0.96-h3b4bcfc_1.conda",
       "sha256": "18feb9e3bd54fe8ac55b829b8f13e21c8e4c1c9b9961bb0d1f5e9b3df4c6f529",
       "size": 18366
      },
      "cuda-cudart-static_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-cudart-static_linux-64-13.0.96-hbe36340_1.conda",
       "sha256": "a799d615b382262ca42742d181742b5116ba4bb4fd449a855a4ba37ae83c0bcb",
       "size": 1070826
      },
      "cuda-cudart_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-cudart_linux-64-13.0.96-h73695a4_1.conda",
       "sha256": "6b92589cd90f08956df56e8a14237412e59e05368e31770f4aacb2df5f8d5d3f",
       "size": 179667
      },
      "cuda-driver-dev_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-driver-dev_linux-64-13.0.96-hbe36340_1.conda",
       "sha256": "63fde5fa64a218f92e57d88aecc80069f4f6b3a5a7e438a4ab64be466ba5cd21",
       "size": 33221
      },
      "cuda-nvcc-dev_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-nvcc-dev_linux-64-13.0.88-0.conda",
       "sha256": "b040b6bd5060a4a4b4fb47f60a16838ba55bceb50efb0193ffd92e95581048ac",
       "size": 19197
      },
      "cuda-nvcc-impl": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-nvcc-impl-13.0.88-hbe36340_0.conda",
       "sha256": "1f8e8d3fc4ce98a6d882cedcb2345e4e9abcf96988ff6d0822d622baa7334fa0",
       "size": 19650
      },
      "cuda-nvcc-tools": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-nvcc-tools-13.0.88-h3b4bcfc_0.conda",
       "sha256": "627dd65f6699336acb3bfdc9ff44dfb0d2e43ed7f2601a00da23fdd495998f91",
       "size": 29054509
      },
      "cuda-nvcc_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-nvcc_linux-64-13.0.88-he6262bf_0.conda",
       "sha256": "62ac58810ae67641fb54b0d4f40f7957470cede4b846181657a39aab9bea7364",
       "size": 20437
      },
      "cuda-nvvm-dev_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-nvvm-dev_linux-64-13.0.88-0.conda",
       "sha256": "12e60b492da45abed7bbef783d9c35153eb92b71045e8cb479598af95ad2022e",
       "size": 18285
      },
      "cuda-nvvm-impl": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-nvvm-impl-13.0.88-h3b4bcfc_0.conda",
       "sha256": "18a68b641e3dcc21383348f813e3bd518d9bbdea8e465cfef4529f6090131e4e",
       "size": 21666629
      },
      "cuda-nvvm-tools": {
       "url": "https://conda.anaconda.org/nvidia/linux-64/cuda-nvvm-tools-13.0.88-h3b4bcfc_0.conda",
       "sha256": "01c29b779afb01bb1fef6d679ddd9e978a48bd91fbe8b467ab0a4eb7a1449dfd",
       "size": 24556461
      },
      "cuda-version": {
       "url": "https://conda.anaconda.org/nvidia/noarch/cuda-version-13.0-hc7b4dd1_4.conda",
       "sha256": "0dcea03ad35b43ef8345c41466699eb2e3da6c74868cbcd9ba1baac06aac0934",
       "size": 22136
      },
      "libnvptxcompiler-dev_linux-64": {
       "url": "https://conda.anaconda.org/nvidia/noarch/libnvptxcompiler-dev_linux-64-13.0.88-0.conda",
       "sha256": "c48ad05fbcfa574935ad1956237b053af50d6fab10b90cde8a5ba91fec2f9542",
       "size": 15068972
      }
     }
    }


    _G241_MAKRO = ("#if !defined(_DSFM_GLIBC241_NOEXCEPT)\n#if defined(__cplusplus)\n#define _DSFM_GLIBC241_NOEXCEPT noexcept(true)\n"
                   "#else\n#define _DSFM_GLIBC241_NOEXCEPT\n#endif\n#endif\n")
    _G241 = {   # berkas -> pola yg diberi noexcept: deklarasi device, deklarasi host (__func__), definisi host (.hpp)
        "math_functions.h": [f"{f};" for f in ("sinpi(double x)", "sinpif(float x)", "cospi(double x)", "cospif(float x)")]
                            + [f"__func__({f});" for f in ("double sinpi(double a)", "double cospi(double a)",
                                                           "float sinpif(float a)", "float cospif(float a)")],
        "math_functions.hpp": [f"__func__({f})\n" for f in ("double sinpi(double a)", "double cospi(double a)",
                                                            "float sinpif(const float a)", "float cospif(const float a)")],
    }


    def patch_cuda_glibc241(prefix, log=print):
        """CUDA 12.8 (juga 12.9) + glibc >= 2.41: glibc kini mendeklarasikan sinpi/cospi/sinpif/cospif dgn noexcept(true)
        (C++), header crt CUDA tanpa -> 'exception specification is incompatible'. Tambal header toolchain MILIK NOTEBOOK
        (bukan header sistem) di ketiga tempat (deklarasi device, deklarasi & definisi host) agar konsisten; noexcept hanya
        di mode C++. Semua-atau-tidak: bila satu pola tidak ditemukan tepat sekali, tidak ada yg diubah. Idempoten."""
        crt = sorted({h.parent for h in Path(prefix).glob("**/crt/math_functions.h") if not h.is_symlink()})
        n = 0
        for d in crt:
            src = {f: (d / f).read_text() for f in _G241 if (d / f).exists()}
            if len(src) != len(_G241) or any("_DSFM_GLIBC241_NOEXCEPT" in s for s in src.values()):
                continue
            guard = "#define __MATH_FUNCTIONS_H__\n"
            if src["math_functions.h"].count(guard) != 1 or any(src[f].count(p) != 1 for f, ps in _G241.items() for p in ps):
                log(f"header CUDA di {d} tidak sesuai pola glibc 2.41 -> tidak ditambal")
                continue
            for f, ps in _G241.items():
                s = src[f]
                for pat in ps:
                    end = ";" if pat.endswith(";") else "\n"
                    core = pat[:-1]
                    if core.startswith("__func__("):            # __func__(<decl>) -> __func__(<decl> NOEXCEPT)
                        s = s.replace(pat, core[:-1] + " _DSFM_GLIBC241_NOEXCEPT)" + end)
                    else:
                        s = s.replace(pat, core + " _DSFM_GLIBC241_NOEXCEPT" + end)
                s = s.replace(guard, guard + _G241_MAKRO, 1) if f == "math_functions.h" else _G241_MAKRO + s
                (d / f).write_text(s)
            n += 1
        if n:
            log(f"header CUDA ditambal utk glibc >= 2.41 (sinpi/cospi/sinpif/cospif noexcept): {n} toolchain")
        return n


    def conda_cuda_toolchain(cuda_ver, prefix, cache, log=print):
        """Unduh + ekstrak toolchain nvcc `cuda_ver` (mis. '12.8') ke `prefix`; buat include/ & lib64/ utk torch cpp_extension."""
        import hashlib
        import io
        import tarfile
        if not import_ok("import zstandard")[0]:
            pip_install(["zstandard"])
        import zstandard
        pins = CONDA_CUDA_PINS[cuda_ver]
        prefix, cache = Path(prefix), Path(cache)
        cache.mkdir(parents=True, exist_ok=True)
        if prefix.exists():
            shutil.rmtree(prefix)
        prefix.mkdir(parents=True)
        for name, p in sorted(pins.items()):
            f = cache / p["url"].rsplit("/", 1)[1]
            if f.exists() and sha256_file(f) != p["sha256"]:
                f.unlink()                                   # cache rusak (ukuran bisa saja sama)
            if not f.exists():
                download(p["url"], f, expected_size=p["size"], log=lambda *a: None)
            assert sha256_file(f) == p["sha256"], f"sha256 {f.name} tidak cocok"
            with zipfile.ZipFile(f) as z:
                for m in z.namelist():
                    if m.startswith("pkg-") and m.endswith(".tar.zst"):
                        with tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(z.read(m))), mode="r|") as tf:
                            if hasattr(tarfile, "tar_filter"):   # py >= 3.12 / 3.11.4 / 3.10.12
                                tf.extractall(prefix, filter="tar")
                            else:
                                tf.extractall(prefix)
        tgt = prefix / "targets" / "x86_64-linux"
        for link, dst in (("include", tgt / "include"), ("lib64", tgt / "lib")):
            if not (prefix / link).exists() and dst.exists():
                (prefix / link).symlink_to(dst, target_is_directory=True)
        patch_cuda_glibc241(prefix, log=log)            # glibc >= 2.41 (mis. Debian 13 di molab) vs header CUDA 12.8
        nv = prefix / "bin" / "nvcc"
        assert nv.exists(), "nvcc tidak ada setelah ekstraksi"
        m = re.search(r"release (\d+)\.(\d+)", run([str(nv), "--version"]).stdout)
        info = dict(path=str(nv), home=str(prefix), version=f"{m.group(1)}.{m.group(2)}", sumber="conda-nvidia")
        assert info["version"] == cuda_ver, info
        log(f"toolchain nvcc {info['version']} dari kanal conda NVIDIA siap di {prefix} ({len(pins)} paket)")
        return info


    # ----------------------------------------------------------------------------- Google Drive (cermin hasil, molab)
    DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"


    def _md5(path, chunk=8 * 2**20):
        import hashlib
        h = hashlib.md5()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(chunk), b""):
                h.update(b)
        return h.hexdigest()


    class DriveMirror:
        """Cermin folder hasil ke Google Drive lewat Drive API v3 (`files` = resource googleapiclient dari koneksi molab).
        Sengaja TIDAK memakai jalur tulis fsspec (gdrive_fsspec 0.4.1): menulis ke path yg sudah ada membuat berkas kedua
        bernama sama, dan dgn use_listings_cache=False langkah akhir unggahan melempar KeyError. Di sini:
        - put(): berkas yg sudah ada ditimpa lewat files.update (atomik: versi lama utuh sampai unggahan selesai),
          duplikat lama dihapus, isi sama (md5) dilewati, md5 hasil unggahan dicek.
        - get_tree()/get_file(): unduh ke berkas sementara lalu rename (tidak meninggalkan berkas setengah jadi)."""

        def __init__(self, files, root, retries=5, chunk_mb=32):
            self.files, self.retries, self.chunk = files, retries, chunk_mb * 2**20
            self.root = root.strip("/")
            self._ids = {}

        @staticmethod
        def _esc(s):
            return s.replace("\\", "\\\\").replace("'", "\\'")

        def _children(self, parent_id, name=None, folder=None):
            q = f"'{parent_id}' in parents and trashed = false"
            if name is not None:
                q += f" and name = '{self._esc(name)}'"
            if folder is not None:
                q += f" and mimeType {'=' if folder else '!='} '{DRIVE_FOLDER_MIME}'"
            out, tok = [], None
            while True:
                r = self.files.list(q=q, spaces="drive", pageToken=tok, pageSize=1000, orderBy="modifiedTime desc",
                                    fields="nextPageToken, files(id, name, mimeType, size, md5Checksum, modifiedTime)",
                                    supportsAllDrives=True, includeItemsFromAllDrives=True).execute(num_retries=self.retries)
                out += r.get("files", [])
                tok = r.get("nextPageToken")
                if not tok:
                    return out

        def _dir_id(self, rel, create):
            """ID folder <root>/<rel>; None bila belum ada dan create=False. Bila ada folder kembar, yg terbaru dipakai."""
            full = "/".join(p for p in (self.root, rel.strip("/")) if p)
            pid, cur = "root", ""
            for part in full.split("/") if full else []:
                cur = f"{cur}/{part}" if cur else part
                if cur not in self._ids:
                    got = self._children(pid, part, folder=True)
                    if got:
                        self._ids[cur] = got[0]["id"]
                    elif create:
                        self._ids[cur] = self.files.create(
                            body={"name": part, "mimeType": DRIVE_FOLDER_MIME, "parents": [pid]}, fields="id",
                            supportsAllDrives=True).execute(num_retries=self.retries)["id"]
                    else:
                        return None
                pid = self._ids[cur]
            return pid

        def exists(self, rel_path):
            d, _, n = rel_path.strip("/").rpartition("/")
            pid = self._dir_id(d, create=False)
            return pid is not None and bool(self._children(pid, n, folder=False))

        def put(self, local, rel_dir, name=None):
            """Unggah `local` ke <root>/<rel_dir>/<name>. Mengembalikan 'baru' | 'ditimpa' | 'sama' (isi identik, dilewati)."""
            from googleapiclient.http import MediaFileUpload
            local = Path(local)
            name = name or local.name
            pid = self._dir_id(rel_dir, create=True)
            same = self._children(pid, name, folder=False)
            md5 = _md5(local)
            if same and same[0].get("md5Checksum") == md5:
                hasil = "sama"
            else:
                media = MediaFileUpload(str(local), mimetype="application/octet-stream", resumable=True, chunksize=self.chunk)
                if same:
                    r = self.files.update(fileId=same[0]["id"], media_body=media, fields="id, md5Checksum",
                                          supportsAllDrives=True).execute(num_retries=self.retries)
                    hasil = "ditimpa"
                else:
                    r = self.files.create(body={"name": name, "parents": [pid]}, media_body=media, fields="id, md5Checksum",
                                          supportsAllDrives=True).execute(num_retries=self.retries)
                    hasil = "baru"
                if r.get("md5Checksum") not in (None, md5):
                    raise IOError(f"Drive: md5 {name} setelah unggah ({r.get('md5Checksum')}) != lokal ({md5})")
            for extra in same[1:]:                          # nama kembar lama (mis. ditulis alat lain) -> buang
                self.files.delete(fileId=extra["id"], supportsAllDrives=True).execute(num_retries=self.retries)
            return hasil

        def _download(self, f, dst):
            dst = Path(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".unduh")
            tmp.write_bytes(self.files.get_media(fileId=f["id"], supportsAllDrives=True).execute(num_retries=self.retries))
            if f.get("md5Checksum") and _md5(tmp) != f["md5Checksum"]:
                tmp.unlink()
                raise IOError(f"Drive: md5 unduhan {f['name']} tidak cocok")
            tmp.replace(dst)

        def get_file(self, rel_path, local):
            """Unduh satu berkas; False bila tidak ada di Drive."""
            d, _, n = rel_path.strip("/").rpartition("/")
            pid = self._dir_id(d, create=False)
            got = self._children(pid, n, folder=False) if pid is not None else []
            if not got:
                return False
            self._download(got[0], local)
            return True

        def get_tree(self, rel_dir, local_dir):
            """Unduh seluruh isi <root>/<rel_dir> (rekursif) ke `local_dir`; daftar path relatif yg diunduh ([] bila tidak ada)."""
            pid = self._dir_id(rel_dir, create=False)
            out = []

            def walk(fid, sub):
                seen = set()
                for f in self._children(fid):               # terbaru dulu -> nama kembar: yg terbaru dipakai
                    if f["name"] in seen:
                        continue
                    seen.add(f["name"])
                    rel = f"{sub}/{f['name']}" if sub else f["name"]
                    if f["mimeType"] == DRIVE_FOLDER_MIME:
                        walk(f["id"], rel)
                    else:
                        self._download(f, Path(local_dir) / rel)
                        out.append(rel)

            if pid is not None:
                walk(pid, "")
            return sorted(out)


    def _drive_probe(timeout):
        """Uji koneksi Drive di PROSES TERPISAH dgn batas waktu: token yg hilang/tak bisa di-refresh memicu alur login
        interaktif (menunggu browser) yg akan menggantungkan sel bila dijalankan di kernel ini."""
        code = ("from gdrive_fsspec import GoogleDriveFileSystem as G\n"
                "fs = G(token='cache', use_listings_cache=False, skip_instance_cache=True)\n"
                "fs.files.list(q=\"'root' in parents and trashed = false\", pageSize=1, fields='files(id)').execute()\n"
                "print('DRIVE_OK')\n")
        try:
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout,
                               stdin=subprocess.DEVNULL, encoding="utf-8", errors="replace")
        except subprocess.TimeoutExpired:
            return False, f"uji koneksi melebihi {timeout} dtk (login belum selesai / token perlu login ulang)"
        if r.returncode == 0 and "DRIVE_OK" in r.stdout:
            return True, "OK"
        return False, (r.stderr.strip().splitlines() or ["?"])[-1][:300]


    def drive_pkgs():
        """Pastikan gdrive_fsspec & pydata_google_auth terpasang (pip bila belum). -> (ok, alasan)."""
        if not import_ok("import gdrive_fsspec, pydata_google_auth")[0]:
            try:
                pip_install(["gdrive_fsspec", "pydata_google_auth"])
            except Exception as e:
                return False, f"paket gdrive_fsspec tidak bisa dipasang: {str(e)[:200]}"
        importlib.invalidate_caches()
        return True, "OK"


    def drive_connect(log=print):
        """(Tidak dipakai notebook sejak 3 Nov: sel Drive kini login lewat salin-tempel kode.) Pakai token OAuth yg sudah
        di-cache pydata_google_auth tanpa memulai login sendiri. -> (resource `files` | None, alasan)."""
        ok, why = drive_pkgs()
        if not ok:
            return None, why
        try:
            import pydata_google_auth
            cache = Path(pydata_google_auth.cache.READ_WRITE._path)
        except Exception as e:
            return None, f"pydata_google_auth tidak bisa dipakai: {e}"
        ok, why = _drive_probe(90 if cache.exists() else 20)
        if not ok:
            return None, ("belum login Google Drive" if not cache.exists() else "token Google Drive tidak bisa dipakai") + f" ({why})"
        from gdrive_fsspec import GoogleDriveFileSystem
        return GoogleDriveFileSystem(token="cache", use_listings_cache=False, skip_instance_cache=True).files, "OK"


    def drive_run_sync(mirror, run_dir, rel_dir, every_min=15, log=print):
        """Callback on_fit_epoch_end: salin args.yaml, results.csv, monitor.csv, weights/best.pt, weights/last.pt ke
        <root>/<rel_dir> paling sering tiap `every_min` menit (last.pt terakhir = penanda run bisa dilanjutkan).
        Galat Drive TIDAK menghentikan latih: dicatat lalu dicoba lagi di sinkron berikutnya. `.sync(force=True)` utk akhir."""
        import time as _t
        run_dir = Path(run_dir)
        st = {"t": None, "sig": {}, "galat": [], "n": 0}
        order = ("args.yaml", "results.csv", "monitor.csv", "weights/best.pt", "weights/last.pt")

        def sync(force=False):
            if not force and st["t"] is not None and _t.time() - st["t"] < every_min * 60:
                return None
            t0, mb = _t.time(), 0.0
            try:
                for rel in order:
                    p = run_dir / rel
                    if not p.exists():
                        continue
                    sig = (p.stat().st_size, p.stat().st_mtime_ns)
                    if st["sig"].get(rel) == sig:
                        continue
                    d = "/".join(x for x in (rel_dir.strip("/"), rel.rpartition("/")[0]) if x)
                    if mirror.put(p, d) != "sama":
                        mb += sig[0] / 2**20
                    st["sig"][rel] = sig
            except Exception as e:
                st["galat"].append(f"{type(e).__name__}: {str(e)[:200]}")
                log(f"PERINGATAN Drive: sinkron gagal ({st['galat'][-1]}); dicoba lagi nanti, latih jalan terus")
                return False
            st["t"], st["n"] = _t.time(), st["n"] + 1
            if mb:
                log(f"Drive: {rel_dir} tersinkron ({mb:.0f} MB, {_t.time() - t0:.0f} dtk)")
            return True

        def on_fit_epoch_end(trainer):
            sync()

        on_fit_epoch_end.sync, on_fit_epoch_end.state = sync, st
        return on_fit_epoch_end
    ''',
        "run_utils.py": r'''"""Pemantau per-epoch, batas waktu sesi, dan pemeriksaan pasca-latih (DSF-Mamba Fase P1).

    Perubahan dari pilot_utils (P0):
    - probe offset dijalankan DUA kali: EMA fp32 dan salinan EMA .half() (= jalur validasi Ultralytics;
      jalur training autocast juga mengurutkan di fp16 pada deform_ss2d v1) -> moved_frac fp16 & fp32 + porsi
      token yg posisinya berbeda antar-presisi; plus saturasi tanh(Δp) per blok.
    - aman utk arsitektur tanpa DSF (Mamba-YOLO).
    - TimeStop: menghentikan run SETELAH save_model() bila sisa waktu sesi tak cukup utk 1 epoch lagi
      -> last.pt utuh & resumable di sesi berikutnya (mekanisme sama dgn PilotStop yg lolos smoke test P0).
    """
    import copy
    import csv
    import math
    import time
    from pathlib import Path

    import torch


    class TimeStop(Exception):
        pass


    class DTMTidakAktif(Exception):
        """Pengaman saringan DTM (ditetapkan sebelum hasil, 6 Nov 2026) dan DAS (aturan sama, 9 Nov 2026): pada epoch
        DTM_GUARD[0] rerata |offset| SEMUA titik adaptive patch / SEMUA blok DAS < DTM_GUARD[1] px -> mekanisme tidak aktif,
        run dihentikan SETELAH save_model() (last.pt utuh)."""


    DTM_GUARD = (20, 0.01)      # (epoch pemeriksaan, ambang px)


    def _deform_scans(model):
        try:
            from ultralytics.nn.modules.deform_ss2d import DeformableScan
        except ImportError:
            return []
        return [m for m in model.modules() if isinstance(m, DeformableScan)]


    def _probe(model, img):
        """Jalankan model sekali; kembalikan per blok deformable: (indices, z_path) dari forward nyata."""
        idx, z = [], []
        hooks = []
        for s in _deform_scans(model):  # hook HANYA membaca & mengembalikan None
            hooks.append(s.conv_offset.register_forward_hook(lambda m, i, o: z.append(o[:, 2].detach().float())))
            hooks.append(s.register_forward_hook(lambda m, i, o: idx.append(o[1].detach())))
        try:
            with torch.no_grad():
                p = next(model.parameters())
                model(img.to(p.device, p.dtype))
        finally:
            for h in hooks:
                h.remove()
        return idx, z


    def _dssm_mods(model):
        return [m for m in model.modules() if type(m).__name__ == "DeformSample9"]


    def _probe_dssm(model, img):
        """Statistik agregasi deformable (dsf_dssm/dsf_dcn) pd 1 citra val: |offset| rerata (piksel), b anchor pusat,
        dan sum |b anchor lain| (0 = masih identitas spt init). Hook hanya membaca masukan blok."""
        xs, hooks = [], []
        for m in _dssm_mods(model):
            hooks.append(m.register_forward_hook(lambda mod, i, o: xs.append(i[0].detach().float())))
        try:
            with torch.no_grad():
                p = next(model.parameters())
                model(img.to(p.device, p.dtype))
        finally:
            for h in hooks:
                h.remove()
        out = []
        for m, x in zip(_dssm_mods(model), xs):
            with torch.no_grad():
                z = torch.nn.functional.conv2d(x, m.pred.weight.float(), m.pred.bias.float())
                o, b = z[:, :2 * m.K], z[:, 2 * m.K:]
                if getattr(m, "offset_dikunci", False):    # dsf_dfm0: offset yg dipakai forward = 0 (kanal offset prediktor diabaikan)
                    o = torch.zeros_like(o)
                c = m.K // 2
                out.append((float(o.abs().mean()), float(b[:, c].mean()),
                            float(torch.cat([b[:, :c], b[:, c + 1:]], 1).abs().sum(1).mean())))
        return out


    def _dtm_mods(model):
        return [m for m in model.modules() if type(m).__name__ == "AdaptivePatch"]


    def _probe_dtm(model, img):
        """Per titik adaptive patch (dsf_dtm/dsf_dtc) pd 1 citra val tetap: (rerata |offset| px, maks |offset| px, rerata mask).
        Satuan offset = piksel peta MASUKAN titik itu (dsf_dtm P1: citra, P2: stride 2, P3: 4, P4: 8, P5: 16). Hook hanya membaca."""
        xs, hooks = [], []
        for m in _dtm_mods(model):
            hooks.append(m.register_forward_hook(lambda mod, i, o: xs.append(i[0].detach())))
        try:
            with torch.no_grad():
                p = next(model.parameters())
                model(img.to(p.device, p.dtype))
        finally:
            for h in hooks:
                h.remove()
        out = []
        with torch.no_grad():
            for m, x in zip(_dtm_mods(model), xs):
                o, mk = m.offset_mask(x)
                out.append((float(o.abs().mean()), float(o.abs().max()), float(mk.mean())))
        return out


    def _das_mods(model):
        return [m for m in model.modules() if type(m).__name__ == "DynamicAdaptiveScan"]


    def _probe_das(model, img):
        """Per blok DAS (dsf_das) pd 1 citra val tetap: (rerata |offset| px, maks |offset| px). Satuan = piksel peta fitur
        blok itu (stage 1 stride 4, 2: 8, 3: 16, 4: 32). Hook hanya membaca masukan (inp = masukan SS2D)."""
        mods, xs, hooks = _das_mods(model), {}, []
        for m in mods:                                  # masukan dipasangkan per modul (bukan per urutan panggilan)
            hooks.append(m.register_forward_hook(lambda mod, i, o: xs.__setitem__(id(mod), i[0].detach())))
        try:
            with torch.no_grad():
                p = next(model.parameters())
                model(img.to(p.device, p.dtype))
        finally:
            for h in hooks:
                h.remove()
        assert len(xs) == len(mods), f"probe DAS: {len(xs)} dari {len(mods)} blok terpanggil"
        out = []
        with torch.no_grad():
            for m in mods:
                o = m.offsets(xs[id(m)])
                out.append((float(o.abs().mean()), float(o.abs().max())))
        return out


    def _p3_adapter(model):
        dm = model.model[1] if hasattr(model, "model") and len(model.model) > 1 else None
        return getattr(dm, "p3_adapter", None)


    def _probe_p3(model, img):
        """dsf_p3das*: pd 1 citra val tetap -> (|residual| / |P3|, |proj_out.weight|). Residual awal = 0 (proj_out init nol)."""
        ad, buf = _p3_adapter(model), {}
        h = ad.register_forward_hook(lambda mod, i, o: buf.__setitem__("x", i[0].detach()))
        try:
            with torch.no_grad():
                p = next(model.parameters())
                model(img.to(p.device, p.dtype))
        finally:
            h.remove()
        with torch.no_grad():
            x = buf["x"]
            r = ad.residual(x)
            return float(r.float().norm() / x.float().norm().clamp_min(1e-12)), float(ad.proj_out.weight.float().norm())


    def _dh_mods(model):
        return [m for m in model.modules() if type(m).__name__ == "DeformConvDH"]


    def _probe_dh(model, img):
        """Per level kepala (dsf_dh: P3, P4, P5) pd 1 citra val tetap: (rerata |offset| px, maks |offset| px, rerata mask).
        Offset = yg dipakai forward (sudah dibatasi); satuan piksel peta level itu (stride 8/16/32). Mask awal 1."""
        mods, xs, hooks = _dh_mods(model), {}, []
        for m in mods:
            hooks.append(m.register_forward_hook(lambda mod, i, o: xs.__setitem__(id(mod), i[0].detach().float())))
        try:
            with torch.no_grad():
                p = next(model.parameters())
                model(img.to(p.device, p.dtype))
        finally:
            for h in hooks:
                h.remove()
        assert len(xs) == len(mods), f"probe DH: {len(xs)} dari {len(mods)} level terpanggil"
        out = []
        with torch.no_grad():
            for m in mods:
                o, mk = m.offsets_mask(xs[id(m)])
                out.append((float(o.abs().mean()), float(o.abs().max()), float(mk.mean())))
        return out


    def dtm_guard_check(off_abs, ep, ep_cek=DTM_GUARD[0], thr=DTM_GUARD[1]):
        """True bila pengaman DTM harus menghentikan run: di epoch ep_cek, rerata |offset| MAKSIMUM antar-titik < thr px."""
        return ep == ep_cek and len(off_abs) > 0 and max(off_abs) < thr


    def dtm_guard_tripped(monitor_csv, ep_cek=DTM_GUARD[0], thr=DTM_GUARD[1]):
        """Untuk menjalankan ulang: True bila monitor.csv mencatat pengaman DTM sudah terpicu (baris epoch ep_cek)."""
        import pandas as pd
        try:
            df = pd.read_csv(monitor_csv)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            return False
        cols = [c for c in df.columns if c.startswith(("dtm", "das", "dssm")) and c.endswith("_off_abs_px")]
        row = df[df["epoch"] == ep_cek].drop_duplicates("epoch", keep="last") if "epoch" in df.columns else df.iloc[:0]
        return bool(cols) and len(row) == 1 and dtm_guard_check([float(row[c].iloc[0]) for c in cols], ep_cek, ep_cek, thr)


    def make_monitor(csv_path, t0, budget_h=None, dtm_guard=None, dssm_guard=None):
        """Callback on_fit_epoch_end -> satu baris CSV per epoch (+ TimeStop bila budget_h diberikan; + DTMTidakAktif bila
        dtm_guard = (epoch, ambang px) diberikan dan model punya adaptive patch)."""
        state = {"probe": None, "last_ep": None, "ep_t": time.time(), "dur": []}
        csv_path = Path(csv_path)

        def on_fit_epoch_end(trainer):
            from ultralytics.utils.torch_utils import de_parallel
            ep = trainer.epoch + 1
            # final_eval() 8.2.29 memanggil callback ini sekali lagi (metrik best.pt, epoch sama) -> lewati
            if state["last_ep"] == ep:
                return
            state["last_ep"] = ep
            now = time.time()
            state["dur"].append(now - state["ep_t"])
            state["ep_t"] = now
            model = de_parallel(trainer.model)
            tl = [float(x) for x in trainer.tloss] if trainer.tloss is not None else [math.nan] * 3
            row = {"epoch": ep, "train_box": tl[0], "train_cls": tl[1], "train_dfl": tl[2],
                   "lr_w": trainer.optimizer.param_groups[1]["lr"], "lr_bias": trainer.optimizer.param_groups[0]["lr"],
                   "epoch_min": state["dur"][-1] / 60}
            for k, v in (trainer.metrics or {}).items():
                row[k.replace("/", "_")] = float(v)
            bb = model.model[0]
            for i, d in enumerate(getattr(bb, "dsf", [])):  # bobot DSF ternormalisasi
                w = d.norm_weights().detach().float().cpu()
                row[f"dsf{i + 1}_to1_from1"], row[f"dsf{i + 1}_to1_from2"] = float(w[0, 0]), float(w[0, 1])
                row[f"dsf{i + 1}_to2_from1"], row[f"dsf{i + 1}_to2_from2"] = float(w[1, 0]), float(w[1, 1])
            dssm_stop = False
            if _dssm_mods(model):
                if state["probe"] is None:
                    state["probe"] = (trainer.test_loader.dataset[0]["img"][None].float() / 255).cpu()
                _pr = _probe_dssm(trainer.ema.ema.float().eval(), state["probe"])
                for j, (oa, bc, bo) in enumerate(_pr):
                    row[f"dssm{j}_off_abs_px"], row[f"dssm{j}_b_pusat"], row[f"dssm{j}_b_lain_abs"] = oa, bc, bo
                print(f"   DSSM ep {ep}: |offset| px per blok " + " ".join(f"{oa:.4f}" for oa, _, _ in _pr)
                      + f" | maks {max(oa for oa, _, _ in _pr):.4f}", flush=True)   # deformasi aktif? (0 = tidak bergerak)
                dssm_stop = dssm_guard is not None and dtm_guard_check([oa for oa, _, _ in _pr], ep, *dssm_guard)
            dtm_stop = False
            if _dtm_mods(model):
                if state["probe"] is None:
                    state["probe"] = (trainer.test_loader.dataset[0]["img"][None].float() / 255).cpu()
                _pr = _probe_dtm(trainer.ema.ema.float().eval(), state["probe"])
                for j, (oa, omx, mm) in enumerate(_pr):
                    row[f"dtm{j}_off_abs_px"], row[f"dtm{j}_off_max_px"], row[f"dtm{j}_mask"] = oa, omx, mm
                print(f"   DTM ep {ep}: |offset| px per titik " + " ".join(f"{oa:.3f}" for oa, _, _ in _pr)
                      + f" | maks rerata {max(oa for oa, _, _ in _pr):.3f} | maks {max(m for _, m, _ in _pr):.2f}"
                      + " | mask " + " ".join(f"{mm:.2f}" for _, _, mm in _pr), flush=True)
                dtm_stop = dtm_guard is not None and dtm_guard_check([oa for oa, _, _ in _pr], ep, *dtm_guard)
            das_stop = False
            if _das_mods(model):
                if state["probe"] is None:
                    state["probe"] = (trainer.test_loader.dataset[0]["img"][None].float() / 255).cpu()
                _pr = _probe_das(trainer.ema.ema.float().eval(), state["probe"])
                for j, (oa, omx) in enumerate(_pr):
                    row[f"das{j}_off_abs_px"], row[f"das{j}_off_max_px"] = oa, omx
                print(f"   DAS ep {ep}: |offset| px per blok " + " ".join(f"{oa:.3f}" for oa, _ in _pr)
                      + f" | maks rerata {max(oa for oa, _ in _pr):.3f} | maks {max(m for _, m in _pr):.2f}", flush=True)
                das_stop = dtm_guard is not None and dtm_guard_check([oa for oa, _ in _pr], ep, *dtm_guard)
            if _p3_adapter(model) is not None:
                if state["probe"] is None:
                    state["probe"] = (trainer.test_loader.dataset[0]["img"][None].float() / 255).cpu()
                rr, pn = _probe_p3(trainer.ema.ema.float().eval(), state["probe"])
                row["p3_res_rel"], row["p3_proj_out_norm"] = rr, pn
                print(f"   P3 ep {ep}: |residual adapter|/|P3| {rr:.4f} | |proj_out| {pn:.4f}", flush=True)
            if _dh_mods(model):
                if state["probe"] is None:
                    state["probe"] = (trainer.test_loader.dataset[0]["img"][None].float() / 255).cpu()
                _pr = _probe_dh(trainer.ema.ema.float().eval(), state["probe"])
                for j, (oa, omx, mm) in enumerate(_pr):
                    row[f"dh{j}_off_abs_px"], row[f"dh{j}_off_max_px"], row[f"dh{j}_mask"] = oa, omx, mm
                print(f"   DH ep {ep}: |offset| px per level " + " ".join(f"{oa:.3f}" for oa, _, _ in _pr)
                      + f" | maks {max(m for _, m, _ in _pr):.2f} | mask " + " ".join(f"{mm:.2f}" for _, _, mm in _pr), flush=True)
            scans = _deform_scans(model)
            if scans:
                # 1 citra val tetap via indeks dataset (tak menyentuh iterator loader); model = EMA (eval)
                if state["probe"] is None:
                    state["probe"] = (trainer.test_loader.dataset[0]["img"][None].float() / 255).cpu()
                ema = trainer.ema.ema
                i32, z32 = _probe(ema.float().eval(), state["probe"])
                ema16 = copy.deepcopy(ema).half().eval()
                i16, _ = _probe(ema16, state["probe"])
                del ema16
                for j, s in enumerate(scans):
                    o = s.conv_offset.out
                    ar = torch.arange(i32[j].shape[1], device=i32[j].device)
                    t = torch.tanh(z32[j])
                    row[f"def{j}_bias_dp"] = float(o.bias.detach()[2]) if o.bias is not None else float("nan")
                    row[f"def{j}_outw_norm"] = float(o.weight.detach().float().norm())
                    row[f"def{j}_tanh_absmean"] = float(t.abs().mean())       # ->1 = jenuh
                    row[f"def{j}_tanh_grad"] = float((1 - t ** 2).mean())     # ->0 = gradien path mati
                    row[f"def{j}_moved_fp32"] = float((i32[j] != ar).float().mean())
                    row[f"def{j}_moved_fp16"] = float((i16[j] != ar).float().mean())
                    row[f"def{j}_disp_max_fp16"] = int((i16[j] - ar).abs().max())
                    row[f"def{j}_fp16_vs_fp32_beda"] = float((i16[j] != i32[j]).float().mean())
            new = not csv_path.exists()
            with csv_path.open("a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row.keys()))
                if new:
                    w.writeheader()
                w.writerow(row)
            if dtm_stop:
                raise DTMTidakAktif(f"epoch {ep}: rerata |offset| semua titik adaptive patch < {dtm_guard[1]} px -> mekanisme "
                                    "tidak aktif (pengaman saringan DTM); last.pt tersimpan")
            if dssm_stop:
                raise DTMTidakAktif(f"epoch {ep}: rerata |offset| semua blok DSSM < {dssm_guard[1]} px -> deformasi DF-Mamba "
                                    "tidak aktif (pengaman lr offset DSSM, 21 Nov 2026); last.pt tersimpan")
            if das_stop:
                raise DTMTidakAktif(f"epoch {ep}: rerata |offset| semua blok DAS < {dtm_guard[1]} px -> mekanisme "
                                    "tidak aktif (pengaman saringan DAS); last.pt tersimpan")
            if budget_h is not None and ep < trainer.epochs:
                need = 1.3 * max(state["dur"][-3:]) + 15 * 60  # 1 epoch lagi (+30%) + final eval/kemas
                if (time.time() - t0) + need > budget_h * 3600:
                    raise TimeStop(f"batas waktu sesi: berhenti setelah epoch {ep}/{trainer.epochs} (last.pt resumable)")

        return on_fit_epoch_end


    def collapse_check(results_csv, ep_ref=140, ratio=1.5, b2_ref=0.5452):
        """Kriteria kolaps FINAL (aturan no. 1, dikunci 22 Okt 2026 14:20 WIB): KOLAPS bila
        (a) loss latih (box/cls/dfl) pernah NaN/inf, ATAU (b) train/cls_loss ep140 >= 1.5 x minimumnya di ep 1-140,
        ATAU (c) train/cls_loss ep140 >= 1.5 x rerata cls_loss ep140 B2 dataset yg sama (steel-pipe B2 s1-5 = 0.5452).
        Bila baris 140 bolong: epoch terakhir <= 140."""
        import numpy as np
        import pandas as pd
        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        df = df.apply(pd.to_numeric, errors="coerce").dropna(subset=["epoch"])
        # resume setelah sesi putus di antara save_metrics() dan save_model() -> epoch yg sama tertulis 2x; pakai yg terakhir
        n_dup = int(df.epoch.duplicated().sum())
        df = df.drop_duplicates("epoch", keep="last").sort_values("epoch")
        tr = df[["train/box_loss", "train/cls_loss", "train/dfl_loss"]]
        nan = bool((~np.isfinite(tr.to_numpy(dtype=float))).any())
        sub = df[df.epoch <= ep_ref]
        last = float(sub["train/cls_loss"].iloc[-1]) if len(sub) else math.nan
        rb = last / float(sub["train/cls_loss"].min()) if len(sub) else math.nan
        rc = last / b2_ref
        done = int(df.epoch.max()) >= ep_ref
        kol = nan or (done and (rb >= ratio or rc >= ratio))
        status = "KOLAPS" if kol else ("sehat" if done else "belum_ep140")
        return {"status_latih": status, "loss_nan": nan, f"rasio_b_ep{ep_ref}": round(rb, 3),
                f"rasio_c_ep{ep_ref}": round(rc, 3), "epoch_tercatat": int(df.epoch.max()), "epoch_ganda": n_dup}


    def val_flags(monitor_csv, from_ep=6, thr=0.01):
        """G5 (deskriptif): epoch >= from_ep dgn val mAP50-95 < thr sementara loss latih finite."""
        import pandas as pd
        df = pd.read_csv(monitor_csv).drop_duplicates("epoch", keep="last")
        m = df[(df.epoch >= from_ep) & (df["metrics_mAP50-95(B)"] < thr)
               & df[["train_box", "train_cls", "train_dfl"]].notna().all(axis=1)]
        return {"G5_epoch_val_kolaps": m.epoch.astype(int).tolist(), "G5_jumlah": int(len(m))}


    def verify_gridfix(DeformableScan, device="cuda"):
        """Uji PERILAKU grid-fix (tak bergantung format teks berkas):
        (1) _ref_grid = linspace(-1, 1) persis (pra-perbaikan: geser +0.5 px);
        (2) _path_ref = linspace(-1, 1) persis (pra-perbaikan: geser +0.5 token);
        (3) offset nol (init) -> jalur deformable = salinan PERSIS urutan raster (pra-perbaikan: rata-rata 2x2)."""
        torch.manual_seed(0)
        H, W, N = 5, 7, 35
        m = DeformableScan(8, kernel_size=5).to(device).float().eval()
        g = m._ref_grid(H, W, 1, torch.float32, device)[0]
        ok_grid = torch.allclose(g[:, 0, 0], torch.linspace(-1, 1, H, device=device), atol=1e-6) and \
            torch.allclose(g[0, :, 1], torch.linspace(-1, 1, W, device=device), atol=1e-6)
        ok_path = torch.allclose(m._path_ref(N, 1, torch.float32, device)[0], torch.linspace(-1, 1, N, device=device), atol=1e-6)
        x = torch.randn(2, 8, H, W, device=device)
        with torch.no_grad():
            xd, idx = m(x)
        ok_ident = bool((idx == torch.arange(H * W, device=device)).all()) and \
            torch.allclose(xd, x.flatten(2), atol=1e-5)
        res = {"ref_grid_linspace": bool(ok_grid), "path_ref_linspace": bool(ok_path), "offset0_identitas_raster": ok_ident}
        assert all(res.values()), f"deform_ss2d.py TIDAK berperilaku grid-fix: {res}"
        return res


    def fit_info(results_csv):
        """(epoch terakhir, epoch terbaik, fitness terbaik) dari results.csv; fitness = 0.1 mAP50 + 0.9 mAP50-95 (= Ultralytics),
        epoch terbaik = epoch TERAKHIR yg mencapai fitness maksimum (EarlyStopping memakai >=). None bila belum ada baris."""
        import pandas as pd
        try:
            df = pd.read_csv(results_csv)
        except (FileNotFoundError, pd.errors.EmptyDataError):
            return None
        df.columns = [c.strip() for c in df.columns]
        if not {"epoch", "metrics/mAP50(B)", "metrics/mAP50-95(B)"} <= set(df.columns):
            return None
        df = df.drop_duplicates("epoch", keep="last").sort_values("epoch")
        if not len(df):
            return None
        fit = (0.1 * df["metrics/mAP50(B)"] + 0.9 * df["metrics/mAP50-95(B)"]).to_numpy()
        j = len(fit) - 1 - int(fit[::-1].argmax())
        return int(df["epoch"].max()), int(df["epoch"].to_numpy()[j]), float(fit[j])


    def early_stopped(results_csv, patience):
        """True bila aturan EarlyStopping Ultralytics (patience > 0) sudah terpenuhi di results.csv: epoch terakhir - epoch
        terakhir yg mencapai fitness maksimum (0.1 mAP50 + 0.9 mAP50-95) >= patience. Dipakai saat menentukan status run
        (sesi putus setelah early stop, sebelum final_eval men-strip last.pt -> jangan dilatih lagi)."""
        if not patience:
            return False
        fi = fit_info(results_csv)
        return fi is not None and fi[0] - fi[1] >= patience


    # ---------------------------------------------------------------- saringan DTM (disetujui penulis 6 Nov 2026, sebelum hasil)
    # Protokol: dsf_subset + sgd_paper (500 ep, patience 100), molab; ukuran utama mAP50-95 VAL best.pt, berpasangan per seed thd dsf.
    # Acuan dsf (val, 4 desimal; analisis-dfmamba-dsf-yolo.md §6l): s1 0.7186, s2 0.7147, s3 0.7203. Air-hole val: dari CSV kumulatif
    # bila ada (model DSF-SGDpaper-500ep-es100), cadangan s1 0.5407, s2 0.524 (3 desimal), s3 0.5402.
    DTM_ACUAN_DSF = {1: 0.7186, 2: 0.7147, 3: 0.7203}
    DTM_ACUAN_AIR = {1: 0.5407, 2: 0.524, 3: 0.5402}
    DTM_LABEL = {"dsf": "DSF-SGDpaper-500ep-es100", "dsf_dtm": "DSF-DTM-SGDpaper-500ep-es100"}
    DTM_ATURAN = dict(tahap1_lanjut=0.005, tahap1_berhenti=-0.005, tahap2_lanjut=0.006, sd_dsf=0.0029, t_kritis_df2=4.303)


    def _ambil(cum, model, seed, cls="ALL", dataset="steelpipe_dsfsubset"):
        if cum is None or not len(cum):
            return None
        r = cum[(cum["dataset"] == dataset) & (cum["model"] == model) & (cum["seed"] == seed) & (cum["class"] == cls)]
        return float(r["mAP50_95"].iloc[-1]) if len(r) else None


    def _saring(nama, arch_uji, label_uji, lanjut_ket, arch, seed, map_val, air_val, cum=None):
        """Aturan saringan satu faktor (DTM, 6 Nov 2026; DAS, 9 Nov 2026). cum = CSV kumulatif per kelas (sudah memuat run ini)."""
        import math
        A = DTM_ATURAN
        out = {"saring_nama": nama, "saring_protokol": "dsf_subset + sgd_paper, val, berpasangan per seed thd dsf"}
        if seed not in DTM_ACUAN_DSF:
            out["saring_verdict"] = "DESKRIPTIF (acuan dsf hanya seed 1-3)"
            return out
        d = map_val - DTM_ACUAN_DSF[seed]
        air_ref = _ambil(cum, DTM_LABEL["dsf"], seed, "air-hole")
        out.update(saring_delta_vs_dsf=d, saring_acuan_dsf=DTM_ACUAN_DSF[seed],
                   saring_delta_air_vs_dsf=air_val - (air_ref if air_ref is not None else DTM_ACUAN_AIR[seed]),
                   saring_acuan_air_sumber="csv" if air_ref is not None else "cadangan")
        if arch != arch_uji:
            out["saring_verdict"] = f"KONTROL (dibaca bersama {arch_uji})"
            return out
        if seed == 1:
            d4 = round(d, 4)
            out["saring_tahap"] = 1
            out["saring_verdict"] = (f"LANJUT tahap 2 ({arch_uji} seed 2-3)" if d4 >= A["tahap1_lanjut"] else
                                     "BERHENTI" if d4 <= A["tahap1_berhenti"] else "AMBIGU (keputusan penulis)")
            return out
        vals = {s: (map_val if s == seed else _ambil(cum, label_uji, s)) for s in (1, 2, 3)}
        airs = {s: (air_val if s == seed else _ambil(cum, label_uji, s, "air-hole")) for s in (1, 2, 3)}
        out["saring_tahap"] = 2
        if any(v is None for v in vals.values()):
            out["saring_verdict"] = f"TAHAP 2 BELUM LENGKAP (seed {arch_uji} tersedia: " + ", ".join(str(s) for s, v in vals.items() if v is not None) + ")"
            return out
        ds = [vals[s] - DTM_ACUAN_DSF[s] for s in (1, 2, 3)]
        mean = sum(ds) / 3
        m4 = round(mean, 4)
        out.update(saring_delta_per_seed=ds, saring_delta_rerata=mean, saring_positif=sum(x > 0 for x in ds),
                   saring_verdict=(lanjut_ket if m4 >= A["tahap2_lanjut"] and all(x > 0 for x in ds)
                                   else "BERHENTI" if m4 <= 0 else "AMBIGU (keputusan penulis)"))
        sd_val = (sum((vals[s] - sum(vals.values()) / 3) ** 2 for s in vals) / 2) ** 0.5
        out.update(**{f"saring_sd_val_{nama.lower()}": sd_val}, saring_tidak_stabil=sd_val > 2 * A["sd_dsf"])
        if all(v is not None for v in airs.values()):
            da = []
            for s in (1, 2, 3):
                r = _ambil(cum, DTM_LABEL["dsf"], s, "air-hole")
                da.append(airs[s] - (r if r is not None else DTM_ACUAN_AIR[s]))
            ma = sum(da) / 3
            sa = (sum((x - ma) ** 2 for x in da) / 2) ** 0.5
            t = ma / (sa / math.sqrt(3)) if sa > 0 else (math.inf if ma > 0 else -math.inf if ma < 0 else 0.0)
            out.update(saring_air_delta_per_seed=da, saring_air_t=t,
                       saring_air_klaim=all(x > 0 for x in da) and t >= A["t_kritis_df2"])
        return out


    def saring_dtm(arch, seed, map_val, air_val, cum=None):
        """Keputusan saringan DTM utk run ini. cum = CSV kumulatif per kelas (sudah memuat run ini). Mengembalikan dict utk summary."""
        return _saring("DTM", "dsf_dtm", DTM_LABEL["dsf_dtm"], "LANJUT (5 seed + dsf_ss2d s2-s3 + kontrol dsf_dtc)",
                       arch, seed, map_val, air_val, cum)


    # ---------------------------------------------------------------- saringan DAS (diusulkan 9 Nov 2026 = aturan DTM; sebelum hasil)
    # dsf_das = dsf_ss2d + DAS; protokol, acuan dsf, ambang, pengaman epoch 20 / 0.01 px, dan klaim air-hole = saringan DTM.
    DAS_LABEL = {"dsf_das": "DSF-DAS-SGDpaper-500ep-es100", "dsf_ss2d": "DSF-Mamba-SGDpaper-500ep-es100",
                 "dsf_dtm": "DSF-DTM-SGDpaper-500ep-es100"}


    def saring_das(arch, seed, map_val, air_val, cum=None):
        """Keputusan saringan DAS utk run ini + efek bersih thd dsf_ss2d seed sama, dari arah mana pun run dievaluasi:
        run dsf_das -> Δ thd dsf_ss2d (bila sudah ada); run dsf_ss2d -> Δ dsf_das (dan dsf_dtm) thd run ini (bila sudah ada)."""
        out = _saring("DAS", "dsf_das", DAS_LABEL["dsf_das"], "LANJUT (5 seed + dsf_ss2d s2-s3)", arch, seed, map_val, air_val, cum)
        if arch == "dsf_das":
            ref = _ambil(cum, DAS_LABEL["dsf_ss2d"], seed)
            if ref is not None:
                out["saring_delta_vs_dsf_ss2d"] = map_val - ref
        elif arch == "dsf_ss2d":
            for a in ("dsf_das", "dsf_dtm"):
                v = _ambil(cum, DAS_LABEL[a], seed)
                if v is not None:
                    out[f"saring_efek_bersih_{a}"] = v - map_val      # = mAP val varian - dsf_ss2d (seed sama)
        return out


    # ---------------------------------------------------------------- pembanding DF-Mamba tanpa deformasi (dsf_dfm0; diusulkan 11 Nov 2026, sebelum hasil)
    # Pertanyaan: apakah kenaikan air-hole dsf_dfm thd dsf (+0.0135 val, 3/3 seed, t 2.97) berasal dari DEFORMASI titik sampling?
    # dsf_dfm0 = dsf_dfm dgn offset ketujuh DSSM dikunci 0 (b_k tetap dipelajari). Efek deformasi = dsf_dfm - dsf_dfm0, seed sama,
    # AP air-hole VAL best.pt (dsf_subset + sgd_paper 500 ep / es100). Klaim butuh Δ > 0 di 3/3 seed (4 desimal) DAN t berpasangan
    # >= 4.30 (df 2), sama dgn aturan klaim objek kecil DTM/DAS. Berurutan: begitu satu seed Δ <= 0, klaim mustahil -> BERHENTI.
    # Acuan dsf_dfm (analisis-dfmamba-dsf-yolo.md §6l): dari CSV kumulatif bila ada; cadangan val s1 0.7158, s2 0.7161, s3 0.6930;
    # air-hole val s1 0.5567, s2 0.5442 (CSV 10 Nov), s3 0.546 (TIDAK ada di CSV; = 3 x rerata 0.549 - s1 - s2, presisi +-0.002).
    DFM0_LABEL = {"dsf_dfm": "DSF-DFM-SGDpaper-500ep-es100", "dsf_dfm0": "DSF-DFM0-SGDpaper-500ep-es100",
                  "dsf": "DSF-SGDpaper-500ep-es100"}
    DFM_ACUAN = {"ALL": {1: 0.7158, 2: 0.7161, 3: 0.6930}, "air-hole": {1: 0.5567, 2: 0.5442, 3: 0.546}}
    DFM0_PRESISI_S3 = 0.002                       # ketidakpastian acuan air-hole dsf_dfm s3 (cadangan 3 desimal)


    def saring_dfm0(seed, map_val, air_val, cum=None):
        """Efek deformasi DF-Mamba pada air-hole (dsf_dfm - dsf_dfm0, seed sama). cum = CSV kumulatif per kelas (sudah memuat
        run ini). Seed lain dsf_dfm0 dibaca dari cum. Mengembalikan dict utk summary."""
        import math
        out = {"saring_nama": "DFM0", "saring_protokol": "dsf_subset + sgd_paper, val, berpasangan per seed thd dsf_dfm"}
        if seed not in (1, 2, 3):
            out["saring_verdict"] = "DESKRIPTIF (acuan dsf_dfm hanya seed 1-3)"
            return out

        def acuan(cls, s):
            v = _ambil(cum, DFM0_LABEL["dsf_dfm"], s, cls)
            return (v, "csv") if v is not None else (DFM_ACUAN[cls][s], "cadangan")

        ada = {}                                  # seed -> (val dfm0, air dfm0)
        for s in (1, 2, 3):
            if s == seed:
                ada[s] = (map_val, air_val)
            else:
                v, a = _ambil(cum, DFM0_LABEL["dsf_dfm0"], s), _ambil(cum, DFM0_LABEL["dsf_dfm0"], s, "air-hole")
                if v is not None and a is not None:
                    ada[s] = (v, a)
        d_air, d_val, src = {}, {}, {}
        for s, (v, a) in sorted(ada.items()):
            ra, sa = acuan("air-hole", s)
            rv, _ = acuan("ALL", s)
            d_air[s], d_val[s], src[s] = ra - a, rv - v, sa
        out.update(saring_air_efek_deformasi=d_air, saring_val_efek_deformasi=d_val, saring_acuan_sumber=src)
        ref_dsf = {s: _ambil(cum, DFM0_LABEL["dsf"], s, "air-hole") for s in ada}
        out["saring_air_dfm0_vs_dsf"] = {s: ada[s][1] - (ref_dsf[s] if ref_dsf[s] is not None else DTM_ACUAN_AIR[s]) for s in ada}
        out["saring_val_dfm0_vs_dsf"] = {s: ada[s][0] - DTM_ACUAN_DSF[s] for s in ada}
        ragu = [s for s in d_air if src[s] == "cadangan" and s == 3 and abs(d_air[s]) < DFM0_PRESISI_S3]
        if ragu:
            out["saring_catatan"] = f"acuan air-hole dsf_dfm s3 cadangan (+-{DFM0_PRESISI_S3}); |Δ| s3 di bawah presisi itu"
        gagal = [s for s in sorted(d_air) if round(d_air[s], 4) <= 0]
        if gagal:
            out["saring_verdict"] = (f"BERHENTI: deformasi tidak menjelaskan kenaikan air-hole (Δ dsf_dfm - dsf_dfm0 <= 0 di seed "
                                     + ", ".join(map(str, gagal)) + "; klaim butuh 3/3 positif)")
            return out
        kurang = [s for s in (1, 2, 3) if s not in d_air]
        if kurang:
            out["saring_verdict"] = f"LANJUT seed {kurang[0]} (Δ air-hole positif di seed " + ", ".join(map(str, sorted(d_air))) + ")"
            return out
        da = [d_air[s] for s in (1, 2, 3)]
        ma = sum(da) / 3
        sa = (sum((x - ma) ** 2 for x in da) / 2) ** 0.5
        t = ma / (sa / math.sqrt(3)) if sa > 0 else math.inf
        klaim = t >= DTM_ATURAN["t_kritis_df2"]
        out.update(saring_air_rerata=ma, saring_air_t=t, saring_air_klaim=klaim,
                   saring_verdict=("KLAIM: deformasi menolong air-hole (3/3 positif, t >= 4.30)" if klaim
                                   else "SUGESTIF: 3/3 positif tetapi t < 4.30 (tidak diklaim)"))
        return out


    # ---------------------------------------------------------------- kepala regresi deformable & resolusi 960 (diusulkan 11 Nov 2026, sebelum hasil)
    # Protokol dsf_subset + sgd_paper (500 ep / es100), val, berpasangan per seed; ambang = saringan DTM (DTM_ATURAN).
    #   DH     : dsf_dh  @640 thd dsf @640 (acuan DTM_ACUAN_DSF).
    #   RES960 : dsf     @960 thd dsf @640 (acuan sama; menguji resolusi latih, keluar dari protokol 640 paper DSF-YOLO).
    #   DH960  : dsf_dh  @960 thd dsf @960 seed sama (acuan dari CSV kumulatif; tanpa acuan -> belum bisa diputuskan).
    DH_LABEL = {"dsf_dh": "DSF-DH-SGDpaper-500ep-es100", "dsf_960": "DSF-SGDpaper-500ep-es100-img960",
                "dsf_dh_960": "DSF-DH-SGDpaper-500ep-es100-img960"}


    def saring_dh(arch, seed, map_val, air_val, cum=None):
        return _saring("DH", "dsf_dh", DH_LABEL["dsf_dh"], "LANJUT (5 seed)", arch, seed, map_val, air_val, cum)


    def saring_res(seed, map_val, air_val, cum=None):
        return _saring("RES960", "dsf", DH_LABEL["dsf_960"], "LANJUT (5 seed dsf img 960)", "dsf", seed, map_val, air_val, cum)


    def _saring960(nama, label_uji, label_acuan, lanjut1, lanjut2, seed, map_val, air_val, cum=None, klaim_air=False):
        """Uji @960 thd dsf @960 seed sama. Acuan hanya dari CSV kumulatif (cum sudah memuat run ini)."""
        import math
        A = DTM_ATURAN
        out = {"saring_nama": nama, "saring_protokol": "dsf_subset + sgd_paper, img 960, val, berpasangan per seed thd dsf img 960"}
        if seed not in (1, 2, 3):
            out["saring_verdict"] = "DESKRIPTIF (saringan hanya seed 1-3)"
            return out
        ref = _ambil(cum, label_acuan, seed)
        ref_air = _ambil(cum, label_acuan, seed, "air-hole")
        if ref is None or ref_air is None:
            out["saring_verdict"] = f"BELUM ADA ACUAN (dsf img 960 seed {seed} belum ada di CSV kumulatif)"
            return out
        out.update(saring_delta_vs_dsf=map_val - ref, saring_acuan_dsf=ref, saring_delta_air_vs_dsf=air_val - ref_air,
                   saring_acuan_air_sumber="csv")
        if seed == 1:
            d4 = round(map_val - ref, 4)
            out["saring_tahap"] = 1
            out["saring_verdict"] = (lanjut1 if d4 >= A["tahap1_lanjut"] else
                                     "BERHENTI" if d4 <= A["tahap1_berhenti"] else "AMBIGU (keputusan penulis)")
            return out
        out["saring_tahap"] = 2
        vals = {s: (map_val if s == seed else _ambil(cum, label_uji, s)) for s in (1, 2, 3)}
        refs = {s: _ambil(cum, label_acuan, s) for s in (1, 2, 3)}
        if any(v is None for v in vals.values()) or any(v is None for v in refs.values()):
            out["saring_verdict"] = ("TAHAP 2 BELUM LENGKAP (pasangan img 960 tersedia: seed "
                                     + ", ".join(str(s) for s in (1, 2, 3) if vals[s] is not None and refs[s] is not None) + ")")
            return out
        ds = [vals[s] - refs[s] for s in (1, 2, 3)]
        mean = sum(ds) / 3
        m4 = round(mean, 4)
        sd_val = (sum((vals[s] - sum(vals.values()) / 3) ** 2 for s in vals) / 2) ** 0.5
        out.update(saring_delta_per_seed=ds, saring_delta_rerata=mean, saring_positif=sum(x > 0 for x in ds),
                   saring_verdict=(lanjut2 if m4 >= A["tahap2_lanjut"] and all(x > 0 for x in ds)
                                   else "BERHENTI" if m4 <= 0 else "AMBIGU (keputusan penulis)"),
                   **{f"saring_sd_val_{nama.lower()}": sd_val}, saring_tidak_stabil=sd_val > 2 * A["sd_dsf"])
        if klaim_air:
            airs = {s: (air_val if s == seed else _ambil(cum, label_uji, s, "air-hole")) for s in (1, 2, 3)}
            rair = {s: _ambil(cum, label_acuan, s, "air-hole") for s in (1, 2, 3)}
            if all(v is not None for v in airs.values()) and all(v is not None for v in rair.values()):
                da = [airs[s] - rair[s] for s in (1, 2, 3)]
                ma = sum(da) / 3
                sa = (sum((x - ma) ** 2 for x in da) / 2) ** 0.5
                t = ma / (sa / math.sqrt(3)) if sa > 0 else (math.inf if ma > 0 else -math.inf if ma < 0 else 0.0)
                out.update(saring_air_delta_per_seed=da, saring_air_t=t,
                           saring_air_klaim=all(x > 0 for x in da) and t >= A["t_kritis_df2"])
        return out


    def saring_dh960(seed, map_val, air_val, cum=None):
        """dsf_dh @960 thd dsf @960 seed sama. Acuan hanya dari CSV kumulatif (cum sudah memuat run ini)."""
        return _saring960("DH960", DH_LABEL["dsf_dh_960"], DH_LABEL["dsf_960"], "LANJUT tahap 2 (dsf_dh & dsf img 960 seed 2-3)",
                          "LANJUT (5 seed)", seed, map_val, air_val, cum)


    # ---------------------------------------------------------------- adapter DAS pada P3 (dsf_p3das; diusulkan 12 Nov 2026, sebelum hasil)
    # dsf_p3das = dsf + adapter residual SS2D_DAS pd P3 (init = dsf). Ambang, pengaman epoch 20 / 0.01 px, klaim air-hole = saringan DTM.
    #   @640: thd dsf @640 (DTM_ACUAN_DSF).  @960: thd dsf @960 seed sama (CSV kumulatif).
    #   dsf_p3das0 (offset dikunci nol) = kontrol deskriptif: efek bersih deformasi = dsf_p3das - dsf_p3das0 (seed & img sama).
    P3DAS_LABEL = {"dsf_p3das": "DSF-P3DAS-SGDpaper-500ep-es100", "dsf_p3das0": "DSF-P3DAS0-SGDpaper-500ep-es100"}


    def saring_p3das(arch, seed, map_val, air_val, cum=None, imgsz=640):
        suf = "" if imgsz == 640 else f"-img{imgsz}"
        lab = {a: v + suf for a, v in P3DAS_LABEL.items()}
        if imgsz == 640:
            out = _saring("P3DAS", "dsf_p3das", lab["dsf_p3das"], "LANJUT (5 seed + kontrol dsf_p3das0)", arch, seed, map_val, air_val, cum)
        elif imgsz == 960:
            out = _saring960("P3DAS960", lab["dsf_p3das"], DH_LABEL["dsf_960"], "LANJUT tahap 2 (dsf_p3das & dsf img 960 seed 2-3)",
                             "LANJUT (5 seed + kontrol dsf_p3das0)", seed, map_val, air_val, cum, klaim_air=True)
            if arch == "dsf_p3das0":
                out = {k: v for k, v in out.items() if k in ("saring_nama", "saring_protokol", "saring_delta_vs_dsf", "saring_acuan_dsf",
                                                             "saring_delta_air_vs_dsf", "saring_acuan_air_sumber")}
                out["saring_verdict"] = "KONTROL (dibaca bersama dsf_p3das)"
        else:
            return {"saring_nama": "P3DAS", "saring_verdict": f"DESKRIPTIF (img {imgsz} tanpa aturan)"}
        lain = "dsf_p3das0" if arch == "dsf_p3das" else "dsf_p3das"
        v = _ambil(cum, lab[lain], seed)
        if v is not None:   # efek bersih deformasi (offset bebas - offset nol), seed & resolusi sama
            out["saring_efek_bersih_deformasi"] = (map_val - v) if arch == "dsf_p3das" else (v - map_val)
        return out''',
        "paper2_patch.py": r'''"""Patch Paper 2 (Fase 13 grid-fix) ke repo Mamba-YOLO + YAML semua varian + YAML dataset steel-pipe.

    Port apa adanya dari Sel 2 (tripwire deform_ss2d.py) dan Sel 4b notebook Colab
    `Paper_2_fase_13_rerun_gridfix_steelpipe.ipynb`: patch 1.1-1.4, 2.1, NP-1..NP-4, 3.1-3.3, 4.1, 4.2, 5.1, 6.1,
    pembuatan YAML (P1, backbone-only, neck-only, bb-deep, bb-late, bb-early, bb-late-alt, noproj) dan steelpipe.yaml.
    Tambahan molab (dicatat, tidak mengubah numerik):
      7.1 HANYA bila os.cpu_count() < jumlah worker yg diminta: build_dataloader Ultralytics tidak lagi memotong jumlah
          worker ke os.cpu_count() (agar aliran augmentasi = run Colab, 8 worker). Di mesin dgn >= 8 CPU tidak dipasang.
    Tidak mengimpor torch.
    """
    import hashlib
    import math
    import os
    import py_compile
    import re
    from pathlib import Path

    GRIDFIX_SHA256 = "675445871a2e4d55400175ef5f6fda83c90ece651bf818e3f54481bc14a6d9aa"
    #   cfed78de317a7781... = PRA-perbaikan (grid & path_ref +0.5 px/token) -> DITOLAK
    #   51520b33f9f77f28... = v2 jalur-terbatas (Fase 12)                    -> DITOLAK

    STEEL_NAMES = ["air-hole", "bite-edge", "broken-arc", "crack", "dense-gas-hole", "non-fusion", "slag-inclusion", "unfused-hole"]
    STEEL_NAMES_NASKAH = ["air-hole", "bite-edge", "broken-arc", "crack", "hollow-bead", "overlap", "slag-inclusion", "unfused"]

    # Target params DIHITUNG PADA nc=8 (steel-pipe) = Sel 3 Fase 13 (+ B2 = Mamba-YOLO-T asli, naskah Section IV-B)
    MODEL_CONFIG = {
        "B2":           {"yaml": "Mamba-YOLO-T.yaml",                 "params": 5_986_912, "ndef": 0},
        "P1":           {"yaml": "DeMamba-YOLO-T.yaml",               "params": 5_930_869, "ndef": 10},
        "P1-NoProj":    {"yaml": "DeMamba-YOLO-T-noproj.yaml",        "params": 6_329_230, "ndef": 10},
        "BackboneOnly": {"yaml": "DeMamba-YOLO-T-backbone-only.yaml", "params": 5_952_204, "ndef": 6},
        "NeckOnly":     {"yaml": "DeMamba-YOLO-T-neck-only.yaml",     "params": 5_965_577, "ndef": 4},
        "BB-Late":      {"yaml": "DeMamba-YOLO-T-bb-late.yaml",       "params": 5_964_057, "ndef": 4},
        "BB-Early":     {"yaml": "DeMamba-YOLO-T-bb-early.yaml",      "params": 5_975_059, "ndef": 2},
        "BB-Late-Alt":  {"yaml": "DeMamba-YOLO-T-bb-late-alt.yaml",   "params": 5_972_944, "ndef": 3},
    }

    # D1 (R1.1/R1.2, aturan D6 disetujui 3 Des 2026 18:29 WIB; d1-kontrol-ablasi-protokol.md). Semua varian = 10 blok deformable
    # di posisi P1. "scan" = atribut DeformableScan (default = perilaku grid-fix persis). Params dihitung pd nc=8 dan dicek pre-flight.
    D1_SPEC = {
        "E1":  dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(lock_spatial=True, lock_path=True)),
        "E2":  dict(mode="k4_vert",    r=1.4, proj=True,  scan=dict()),   # r: grid 0,1 terdekat ke B2 dlm +/-5% (+1,24%), 3 Des
        "E3":  dict(mode="k5_augment", r=1.7, proj=False, scan=dict()),
        "E4a": dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(center_path=True, offset_lr_ratio=0.1, offset_warmup_epochs=5)),
        "E4b": dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(center_path=True, offset_lr_ratio=0.01, offset_warmup_epochs=5)),
        "E4c": dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(center_path=True, offset_lr_ratio=0.01, offset_warmup_epochs=5,
                                                                    clamp_path=0.5)),
        "E5":  dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(lock_spatial=True)),
        "E6":  dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(lock_path=True, spatial_px=2.0)),
        # D2 (A8, R1.2; d2-keluaran-offset-resmi-protokol.md): P1 dgn lapisan keluaran jaringan offset spt kode DefMamba resmi
        # (Conv 1x1 TANPA bias, init bawaan PyTorch); selain itu = P1 persis.
        "F1":  dict(mode="k3_replace", r=1.4, proj=True,  scan=dict(offset_out_bias=False, offset_out_init="default")),
        # D3 (A8, R1.2; d3-modul-defmamba-resmi-protokol.md): modul deformable scan DefMamba RESMI (patch D-8: jaringan offset, rpe_table,
        # titik acuan, topk, backward, gabungan /3), kernel per stride spt resmi (ksize [9, 7, 5, 3] utk stride 4/8/16/32).
        "G1":  dict(mode="k3_official", r=2.0, proj=None, scan=dict(), ks="resmi"),   # r 2,0: keputusan K-1 Beny 18 Des 2026 ±06:35 WIB (lebar SSM = B2)
    }
    D1_PARAMS = {"E1": 5_930_869, "E2": 6_061_351, "E3": 6_215_245, "E4a": 5_930_869, "E4b": 5_930_869, "E4c": 5_930_869,
                 "E5": 5_930_869, "E6": 5_930_869, "F1": 5_930_839, "G1": 6_117_316}
    for _k, _s in D1_SPEC.items():
        MODEL_CONFIG[_k] = {"yaml": f"DeMamba-YOLO-T-d1-{_k.lower()}.yaml", "params": D1_PARAMS[_k], "ndef": 10, "d1": True}


    # D3 G1: kanal argumen YAML P1 -> stride (4/8/16/32) -> ksize resmi DeformableLayer [9, 7, 5, 3][stage]
    G1_KS = {128: 9, 256: 7, 512: 5, 1024: 3}


    def _d1_names(k, s, base):
        return [f"Deform{base}{k}K{kk}" for kk in (9, 7, 5, 3)] if s.get("ks") == "resmi" else [f"Deform{base}{k}"]


    def _d1_block_src():
        """Sumber kelas blok D1 (didefinisikan eksplisit di modul agar checkpoint bisa di-unpickle dgn nama kelasnya)."""
        out = []
        for k, s in D1_SPEC.items():
            for base in ("VSSBlock", "XSSBlock"):
                for nama in _d1_names(k, s, base):
                    if s.get("ks") == "resmi":
                        kk = int(nama.rsplit("K", 1)[1])
                        args = f'deform_mode="{s["mode"]}", deform_kernel_size={kk}'
                        doc = f"D3 {k}: modul DefMamba resmi (patch D-8), ksize {kk}, ssm_ratio {s['r']}."
                    else:
                        args = f'deform_mode="{s["mode"]}", deform_kernel_size=5, deform_use_proj={s["proj"]}, deform_scan_kwargs={s["scan"]!r}'
                        doc = f'D1 {k}: {s["mode"]}, ssm_ratio {s["r"]}, proj {s["proj"]}, scan {s["scan"]}.'
                    out.append(f"\n\nclass {nama}({base}):\n"
                               f'    """{doc}"""\n'
                               f"    SSM_CLASS = partial(DeformSS2D, {args})\n\n"
                               f"    def __init__(self, *args, ssm_ratio=2.0, **kwargs):\n"
                               f"        super().__init__(*args, ssm_ratio={s['r']}, **kwargs)\n")
        return "".join(out)


    D1_BLOCKS = [n for k, s in D1_SPEC.items() for b in ("VSSBlock", "XSSBlock") for n in _d1_names(k, s, b)]
    D1_XSS = [n for k, s in D1_SPEC.items() for n in _d1_names(k, s, "XSSBlock")]

    # D3 G1 (patch D-8): sumber modul resmi yg disisipkan ke deform_ss2d.py, dan salinan VERBATIM 4 kelas resmi (DefMamba commit
    # 3088a34, classification/models/utils.py: DeformablePathTrans, ConvOffset, DeformableLayer, DeformableLayerReverse) utk uji
    # kesetaraan di pre-flight (verify_g1). sha256 potongan resmi dicek saat impor.
    G1_SRC = '\n\n# ============================================================================\n#  D3 (patch D-8): modul deformable scan DefMamba RESMI (varian G1)\n#  Disalin dari github.com/leiyeliu/DefMamba, commit 3088a3434a5584547bb21b8d15abda0aa959d218 (25 Agu 2025):\n#    classification/models/utils.py : DeformablePathTrans, ConvOffset, DeformableLayer, DeformableLayerReverse\n#    classification/models/vmamba.py: _init_weights (Linear trunc_normal std 0,02 + bias 0; LayerNorm 1/0),\n#                                     gabungan x_selective_scan: y = (y0 + flip(y1) + DR(y2, idx)) / 3\n#  Perubahan yang disengaja (hanya teknis, d3-modul-defmamba-resmi-protokol.md):\n#    (1) grid_sample dijalankan di fp32 (x.float(), grid.float()). Di latih AMP hasilnya sama dgn kode resmi (autocast\n#        mempromosikan grid_sample ke tipe terlebar = fp32 krn offset_range resmi fp32); di validasi Ultralytics\n#        (model.half(), tanpa autocast) kode resmi akan crash (Half vs Float).\n#    (2) lapisan keluaran ConvOffset bernama `out` (resmi: `conv2`) agar pemantau latih yg sama dapat membacanya.\n#    (3) kelas turunan DeformableScan (atribut D1 diisi nilai netral) agar pemantau/verifikasi yg sama mengenalinya;\n#        forward, init, dan backward tidak memakai apa pun dari DeformableScan.\n#    (4) bendera `_rekam_rpe` (mati kecuali di mode jalur) utk mencatat |bias rpe| dan |fitur hasil sampling| (D3-4).\n#    (5) keputusan K-3 (Beny 18 Des 2026): titik acuan spasial, acuan jalur, grid kunci rpe, tanh(offset) dan tanh(Δp)\n#        dihitung fp32 (resmi: dtype fitur, = fp16 di AMP; di 160x160 hanya 10,6% acuan jalur yg unik di fp16).\n#        Bila masukan fp32, hasil identik bitwise dgn kode resmi (uji_g1_resmi.py).\n# ============================================================================\n\nimport einops as _einops_g1\n\n\nclass DeformablePathTransG1(torch.autograd.Function):\n    """Salinan persis DeformablePathTrans resmi (forward: topk; backward: aturan gradien resmi)."""\n    @staticmethod\n    def forward(ctx, x, de_index):\n        B, C, N = x.shape\n        _, indices = torch.topk(de_index, k=N, dim=-1, largest=False)\n        x_gathered = torch.gather(x, 2, indices.unsqueeze(1).expand(-1, C, -1)).contiguous()\n        x_out = x_gathered.permute(0, 2, 1).contiguous()\n        ctx.save_for_backward(x, de_index, indices)\n        return x_out, indices\n\n    @staticmethod\n    def backward(ctx, grad_output, grad_indices):\n        x, de_index, indices = ctx.saved_tensors\n        grad_x = torch.zeros_like(x)\n        grad_x.scatter_add_(2, indices.unsqueeze(1).expand(-1, x.shape[1], -1), grad_output.permute(0, 2, 1).contiguous()).contiguous()\n        grad_de_index = (grad_output.permute(0, 2, 1).contiguous()-grad_x).mean(dim=1)\n        grad_de_index = grad_de_index.view_as(de_index)\n        return grad_x, grad_de_index\n\n\nclass ConvOffsetG1(nn.Module):\n    """Salinan persis ConvOffset resmi; conv2 -> out (nama saja)."""\n    def __init__(self, embed_dim, kk, pad_size):\n        super().__init__()\n        self.conv1 = nn.Conv2d(embed_dim, embed_dim, kk, 1, pad_size, groups=embed_dim)\n        self.ca = nn.Sequential(\n                nn.Linear(embed_dim, embed_dim//16),\n                nn.GELU(),\n                nn.Linear(embed_dim//16, embed_dim),\n                nn.Sigmoid()\n                )\n        self.ln = nn.LayerNorm(embed_dim)\n        self.gelu = nn.GELU()\n        self.out = nn.Conv2d(embed_dim, 3, 1, 1, 0, bias=False)\n\n    def forward(self, x):\n        x1 = self.conv1(x)\n        x_c = F.adaptive_avg_pool2d(x, (1, 1))\n        x_c = self.ca(x_c.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)\n        x = x1 * x_c.expand_as(x)\n        x = self.gelu(self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))\n        x = self.out(x)\n        return x\n\n\nclass DeformableScanG1(DeformableScan):\n    """DeformableLayer resmi (kernel = ksize[index] resmi, diberikan langsung sbg kernel_size). forward -> (x (B,N,C), indices)."""\n    official = True\n\n    def __init__(self, embed_dim: int, kernel_size: int = 5):\n        nn.Module.__init__(self)\n        kk = int(kernel_size)\n        pad_size = kk // 2 if kk != 1 else 0\n        self.ksize_g1 = kk\n        self.conv_offset = ConvOffsetG1(embed_dim, kk, pad_size)\n        self.rpe_table = nn.Parameter(\n            torch.zeros(embed_dim, 7, 7)\n        )\n        nn.init.trunc_normal_(self.rpe_table, std=0.01)\n        # init resmi VSSM._init_weights utk Linear/LayerNorm di modul ini (Conv: init bawaan PyTorch)\n        for m in self.conv_offset.modules():\n            if isinstance(m, nn.Linear):\n                nn.init.trunc_normal_(m.weight, std=.02)\n                if m.bias is not None:\n                    nn.init.constant_(m.bias, 0)\n            elif isinstance(m, nn.LayerNorm):\n                nn.init.constant_(m.bias, 0)\n                nn.init.constant_(m.weight, 1.0)\n        # atribut netral agar kode D1 (pemantau, verifikasi, optimizer) memperlakukannya spt P1 tanpa stabilizer\n        self.lock_spatial, self.lock_path, self.spatial_px = False, False, 0.5\n        self.center_path, self.clamp_path = False, None\n        self.offset_lr_ratio, self.offset_warmup_epochs = None, 0\n        self.offset_frozen = False\n        self.offset_out_bias, self.offset_out_init = False, "default"\n\n    @torch.no_grad()\n    def _get_ref_points(self, H_key, W_key, B, dtype, device):\n        ref_y, ref_x = torch.meshgrid(\n            torch.linspace(0.5, H_key - 0.5, H_key, dtype=dtype, device=device),\n            torch.linspace(0.5, W_key - 0.5, W_key, dtype=dtype, device=device),\n            indexing=\'ij\'\n        )\n        ref = torch.stack((ref_y, ref_x), -1)\n        ref[..., 1].div_(W_key - 1.0).mul_(2.0).sub_(1.0)\n        ref[..., 0].div_(H_key - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref[None, ...].expand(B, -1, -1, -1)  # B H W 2\n\n        return ref\n\n    @torch.no_grad()\n    def _get_key_ref_points(self, H, W, B, dtype, device):\n        ref_y, ref_x = torch.meshgrid(\n            torch.linspace(0, H, H, dtype=dtype, device=device),\n            torch.linspace(0, W, W, dtype=dtype, device=device),\n            indexing=\'ij\'\n        )\n        ref = torch.stack((ref_y, ref_x), -1)\n        ref[..., 1].div_(W - 1.0).mul_(2.0).sub_(1.0)\n        ref[..., 0].div_(H - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref[None, ...].expand(B, -1, -1, -1)  # B H W 2\n\n        return ref\n\n    @torch.no_grad()\n    def _get_path_ref_points(self, N, B, dtype, device):\n        ref_path = torch.linspace(0.5, N - 0.5, N, dtype=dtype, device=device),\n        ref_path[0].div_(N - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref_path[0][None, ...].expand(B, -1)  # B H W 1\n        return ref\n\n    def forward(self, x):\n        dtype, device = x.dtype, x.device\n        B, C, H, W = x.size()\n        N = H * W\n\n        offset = self.conv_offset(x).contiguous()  # B 2 Hg Wg\n        offset, de_index = torch.split(offset, [2, 1], dim=1)\n        Hk, Wk = offset.size(2), offset.size(3)\n\n        offset_range = torch.tensor([1.0 / (Hk - 1.0), 1.0 / (Wk - 1.0)], device=device).reshape(1, 2, 1, 1)\n        offset = offset.float().tanh().mul(offset_range)   # perubahan (5): fp32\n\n        offset = _einops_g1.rearrange(offset, \'b p h w -> b h w p\').contiguous()\n        reference = self._get_ref_points(Hk, Wk, B, torch.float32, device)   # perubahan (5): fp32\n\n        de_index = de_index.float().tanh().flatten(1)   # perubahan (5): fp32\n        path_reference = self._get_path_ref_points(N, B, torch.float32, device)   # perubahan (5): fp32\n\n        pos = offset + reference\n\n        path_pos = de_index + path_reference\n\n        with torch.autocast(device_type=device.type, enabled=False):   # perubahan (1): fp32 eksplisit\n            x_sampled = F.grid_sample(\n                input=x.float(),\n                grid=pos[..., (1, 0)].float(),  # y, x -> x, y\n                mode=\'bilinear\', align_corners=True)  # B, C, Hg, Wg\n\n            rpe_table = self.rpe_table.float()\n            rpe_bias = rpe_table[None, ...].expand(B, -1, -1, -1)\n            rpe_bias = F.interpolate(rpe_bias, size=(H, W), mode=\'bilinear\', align_corners=False)\n            key_grid = self._get_key_ref_points(H, W, B, torch.float32, device)   # perubahan (5): fp32\n            displacement = (key_grid - pos) * 0.5\n            pos_bias = F.grid_sample(\n                input=rpe_bias,\n                grid=displacement[..., (1, 0)].float(),\n                mode=\'bilinear\', align_corners=True\n            )\n            if getattr(self, "_rekam_rpe", False):   # D3-4 deskriptif (hanya mode jalur): |bias rpe| dan |fitur hasil sampling|\n                self._rpe_stat = (float(pos_bias.abs().mean()), float(x_sampled.abs().mean()))\n            x = x_sampled + pos_bias\n            x = x.flatten(2)\n            x, indices = DeformablePathTransG1.apply(x, path_pos) #B N C\n        return x, indices\n\n    @staticmethod\n    def reverse_g1(x, indices=None):\n        """Salinan persis DeformableLayerReverse.forward resmi."""\n        x = x.flatten(2)\n        B, C, N = x.size()\n        index_re = torch.zeros_like(indices, device=x.device)\n        index_re.scatter_add_(1, indices, torch.arange(indices.size(-1), device=x.device).unsqueeze(0).expand(indices.size(0), -1))\n        x = torch.gather(x, 2, index_re.unsqueeze(1).expand(-1, C, -1))\n        return x\n'
    OFFICIAL_DEFMAMBA_SRC = "class DeformablePathTrans(torch.autograd.Function):\n    @staticmethod\n    def forward(ctx, x, de_index):\n        B, C, N = x.shape\n        _, indices = torch.topk(de_index, k=N, dim=-1, largest=False)\n        x_gathered = torch.gather(x, 2, indices.unsqueeze(1).expand(-1, C, -1)).contiguous()\n        x_out = x_gathered.permute(0, 2, 1).contiguous()\n        ctx.save_for_backward(x, de_index, indices)\n        return x_out, indices\n\n    @staticmethod\n    def backward(ctx, grad_output, grad_indices):\n        x, de_index, indices = ctx.saved_tensors\n        grad_x = torch.zeros_like(x)\n        grad_x.scatter_add_(2, indices.unsqueeze(1).expand(-1, x.shape[1], -1), grad_output.permute(0, 2, 1).contiguous()).contiguous()\n        grad_de_index = (grad_output.permute(0, 2, 1).contiguous()-grad_x).mean(dim=1)\n        grad_de_index = grad_de_index.view_as(de_index)\n        return grad_x, grad_de_index\n\n\nclass ConvOffset(nn.Module):\n    def __init__(self, embed_dim, kk, pad_size):\n        super().__init__()\n        self.conv1 = nn.Conv2d(embed_dim, embed_dim, kk, 1, pad_size, groups=embed_dim)\n        self.ca = nn.Sequential(\n                nn.Linear(embed_dim, embed_dim//16),\n                nn.GELU(),\n                nn.Linear(embed_dim//16, embed_dim),\n                nn.Sigmoid()\n                )\n        self.ln = nn.LayerNorm(embed_dim)\n        self.gelu = nn.GELU()\n        self.conv2 = nn.Conv2d(embed_dim, 3, 1, 1, 0, bias=False)\n\n    def forward(self, x):\n        x1 = self.conv1(x)\n        x_c = F.adaptive_avg_pool2d(x, (1, 1))\n        x_c = self.ca(x_c.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)\n        x = x1 * x_c.expand_as(x)\n        x = self.gelu(self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))\n        x = self.conv2(x)\n        return x\n\n\nclass DeformableLayer(nn.Module):\n    def __init__(\n            self, index=0, embed_dim=192, debug=False, h=0, w=0):\n        super().__init__()\n        self.ksize = [9, 7, 5, 3]\n        self.stride = 1\n        kk = self.ksize[index]\n        pad_size = kk // 2 if kk != 1 else 0\n        self.debug = debug\n        self.conv_offset = ConvOffset(embed_dim, kk, pad_size)\n        self.rpe_table = nn.Parameter(\n            torch.zeros(embed_dim, 7, 7)\n        )\n        trunc_normal_(self.rpe_table, std=0.01)\n\n    @torch.no_grad()\n    def _get_ref_points(self, H_key, W_key, B, dtype, device):\n        ref_y, ref_x = torch.meshgrid(\n            torch.linspace(0.5, H_key - 0.5, H_key, dtype=dtype, device=device),\n            torch.linspace(0.5, W_key - 0.5, W_key, dtype=dtype, device=device),\n            indexing='ij'\n        )\n        ref = torch.stack((ref_y, ref_x), -1)\n        ref[..., 1].div_(W_key - 1.0).mul_(2.0).sub_(1.0)\n        ref[..., 0].div_(H_key - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref[None, ...].expand(B, -1, -1, -1)  # B H W 2\n\n        return ref\n\n    @torch.no_grad()\n    def _get_key_ref_points(self, H, W, B, dtype, device):\n        ref_y, ref_x = torch.meshgrid(\n            torch.linspace(0, H, H, dtype=dtype, device=device),\n            torch.linspace(0, W, W, dtype=dtype, device=device),\n            indexing='ij'\n        )\n        ref = torch.stack((ref_y, ref_x), -1)\n        ref[..., 1].div_(W - 1.0).mul_(2.0).sub_(1.0)\n        ref[..., 0].div_(H - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref[None, ...].expand(B, -1, -1, -1)  # B H W 2\n\n        return ref\n\n    @torch.no_grad()\n    def _get_path_ref_points(self, N, B, dtype, device):\n        ref_path = torch.linspace(0.5, N - 0.5, N, dtype=dtype, device=device),\n        ref_path[0].div_(N - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref_path[0][None, ...].expand(B, -1)  # B H W 1\n        return ref\n\n    @torch.no_grad()\n    def _get_path_key_ref_points(self, N, B, dtype, device):\n        ref_path = torch.linspace(0, N, N, dtype=dtype, device=device),\n        ref_path[0].div_(N - 1.0).mul_(2.0).sub_(1.0)\n        ref = ref_path[0][None, ...].expand(B, -1).flatten(1)  # B H W 1\n        return ref\n\n    @torch.jit.ignore\n    def no_weight_decay_keywords(self):\n        return {'relative_position_bias_table', 'rpe_table'}\n\n    def forward(self, x):\n        dtype, device = x.dtype, x.device\n        B, C, H, W = x.size()\n        N = H * W\n\n        offset = self.conv_offset(x).contiguous()  # B 2 Hg Wg\n        offset, de_index = torch.split(offset, [2, 1], dim=1)\n        Hk, Wk = offset.size(2), offset.size(3)\n\n        offset_range = torch.tensor([1.0 / (Hk - 1.0), 1.0 / (Wk - 1.0)], device=device).reshape(1, 2, 1, 1)\n        offset = offset.tanh().mul(offset_range)\n\n        offset = einops.rearrange(offset, 'b p h w -> b h w p').contiguous()\n        reference = self._get_ref_points(Hk, Wk, B, dtype, device)\n\n        de_index = de_index.tanh().flatten(1)\n        path_reference = self._get_path_ref_points(N, B, dtype, device)\n\n        pos = offset + reference\n\n        path_pos = de_index + path_reference\n\n        x_sampled = F.grid_sample(\n            input=x,\n            grid=pos[..., (1, 0)],  # y, x -> x, y\n            mode='bilinear', align_corners=True)  # B, C, Hg, Wg\n\n        rpe_table = self.rpe_table\n        rpe_bias = rpe_table[None, ...].expand(B, -1, -1, -1)\n        rpe_bias = F.interpolate(rpe_bias, size=(H, W), mode='bilinear', align_corners=False)\n        key_grid = self._get_key_ref_points(H, W, B, dtype, device)\n        displacement = (key_grid - pos) * 0.5\n        pos_bias = F.grid_sample(\n            input=rpe_bias,\n            grid=displacement[..., (1, 0)],\n            mode='bilinear', align_corners=True\n        )\n        x = x_sampled + pos_bias\n        x = x.flatten(2)\n        x, indices = DeformablePathTrans.apply(x, path_pos) #B N C\n        return x, indices\n\n\nclass DeformableLayerReverse(nn.Module):\n    def __init__(self):\n        super().__init__()\n    def forward(self, x, indices=None):\n        x = x.flatten(2)\n        B, C, N = x.size()\n        index_re = torch.zeros_like(indices, device=x.device)\n        index_re.scatter_add_(1, indices, torch.arange(indices.size(-1), device=x.device).unsqueeze(0).expand(indices.size(0), -1))\n        x = torch.gather(x, 2, index_re.unsqueeze(1).expand(-1, C, -1))\n        return x\n"
    OFFICIAL_DEFMAMBA_SHA256 = "8d6a99a03df9e6418152720e0978f9620a6a10d0aee4a91a36887c9d577dcc1c"
    assert hashlib.sha256(OFFICIAL_DEFMAMBA_SRC.encode()).hexdigest() == OFFICIAL_DEFMAMBA_SHA256


    def check_deform_gridfix(path):
        """Tripwire berkas SUMBER deform_ss2d.py (sebelum patch runtime) = Sel 2 Fase 13."""
        raw = open(path, "rb").read()
        sha = hashlib.sha256(raw).hexdigest()
        norm = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()
        txt = raw.decode("utf-8", "replace")
        if "linspace(0.5, H - 0.5" in txt or "linspace(0.5, N - 0.5" in txt:
            raise RuntimeError("deform_ss2d.py = versi PRA-PERBAIKAN (grid +0.5 px) -> STOP")
        if "bounded_path_positions" in txt:
            raise RuntimeError("deform_ss2d.py = versi v2 jalur-terbatas (Fase 12), bukan grid-fix -> STOP")
        req = {"STE (x_soft)": "x_soft" in txt, "ssm_ratio=1.4": "ssm_ratio=1.4" in txt,
               "class DeformVSSBlock": "class DeformVSSBlock" in txt and "class DeformXSSBlock" in txt}
        assert all(req.values()), f"deform_ss2d.py bukan versi final: {req}"
        assert GRIDFIX_SHA256 in (sha, norm), f"deform_ss2d.py sha256 {sha[:16]}... BUKAN grid-fix ({GRIDFIX_SHA256[:16]}...) -> STOP"
        return GRIDFIX_SHA256


    def _patch(repo, path, subs, log):
        p = Path(repo) / path
        src = p.read_text()
        for old, new, tag in subs:
            if new in src:
                log.append(f"~ {tag}: skip")
                continue
            assert src.count(old) == 1, f"GAGAL {tag}: {src.count(old)}x (harus 1x)"
            src = src.replace(old, new)
            log.append(f"OK {tag}")
        p.write_text(src)


    def _swap_positions(text, positions):
        lines = text.split("\n")
        hit = {p: 0 for p in positions}
        for i, line in enumerate(lines):
            stripped = line.rstrip()
            for p in positions:
                if stripped.endswith(f"# {p}") and "VSSBlock" in line and "Deform" not in line:
                    lines[i] = line.replace("VSSBlock", "DeformVSSBlock")
                    hit[p] += 1
        for p in positions:
            assert hit[p] == 1, f"posisi {p}: ditemukan {hit[p]}x (harus tepat 1x) -- format YAML berubah?"
        return "\n".join(lines)


    def patch_paper2(repo, deform_src_text, steel_base, workers=8, cpu_count=None):
        """Tulis deform_ss2d.py, terapkan patch Fase 13, buat YAML varian + steelpipe.yaml. -> (log, steel_yaml, yaml_sha)."""
        repo = Path(repo)
        log = []
        mod = repo / "ultralytics/nn/modules/deform_ss2d.py"
        mod.write_text(deform_src_text)
        check_deform_gridfix(mod)
        src = mod.read_text()
        checks = {"STE (gradien Delta-p)": "x_soft" in src, "ssm_ratio=1.4 (capacity match P1)": "ssm_ratio=1.4" in src,
                  "subclass block terdaftar": "class DeformVSSBlock" in src and "class DeformXSSBlock" in src}
        assert all(checks.values()), f"deform_ss2d.py BUKAN versi final: {checks}"

        _patch(repo, "ultralytics/nn/modules/mamba_yolo.py", [
            ("class XSSBlock(nn.Module):\n    def __init__(",
             "class XSSBlock(nn.Module):\n    SSM_CLASS = SS2D\n    def __init__(", "1.1"),
            ("nn.Sequential(*(SS2D(d_model=self.hidden_dim,",
             "nn.Sequential(*(self.SSM_CLASS(d_model=self.hidden_dim,", "1.2"),
            ("class VSSBlock(nn.Module):\n    def __init__(",
             "class VSSBlock(nn.Module):\n    SSM_CLASS = SS2D\n    def __init__(", "1.3"),
            ("            self.op = SS2D(",
             "            self.op = self.SSM_CLASS(", "1.4"),
        ], log)
        _patch(repo, "ultralytics/nn/modules/deform_ss2d.py", [
            ("from .mamba_yolo import SS2D",
             "from .mamba_yolo import SS2D, VSSBlock, XSSBlock", "2.1"),
        ], log)
        # NP-1..NP-4: varian P1-NoProj, diterapkan RUNTIME ke salinan grid-fix (argumen baru default ke perilaku lama)
        _patch(repo, "ultralytics/nn/modules/deform_ss2d.py", [
            ("    def __init__(self, in_ch: int, kernel_size: int):\n"
             "        super().__init__()\n"
             "        pad = kernel_size // 2 if kernel_size > 1 else 0\n"
             "        self.proj = nn.Conv2d(in_ch, in_ch, kernel_size=1)\n",
             "    def __init__(self, in_ch: int, kernel_size: int, use_proj: bool = True):\n"
             "        super().__init__()\n"
             "        pad = kernel_size // 2 if kernel_size > 1 else 0\n"
             "        self.use_proj = use_proj\n"
             "        self.proj = nn.Conv2d(in_ch, in_ch, kernel_size=1) if use_proj else nn.Identity()\n", "NP-1"),
            ("    def __init__(self, embed_dim: int, kernel_size: int = 5):\n"
             "        super().__init__()\n"
             "        self.conv_offset = ConvOffset(embed_dim, kernel_size)\n",
             "    def __init__(self, embed_dim: int, kernel_size: int = 5, use_proj: bool = True):\n"
             "        super().__init__()\n"
             "        self.conv_offset = ConvOffset(embed_dim, kernel_size, use_proj=use_proj)\n", "NP-2"),
            ("                 deform_kernel_size: int = None,\n"
             "                 **kwargs):\n",
             "                 deform_kernel_size: int = None,\n"
             "                 deform_use_proj: bool = True,\n"
             "                 **kwargs):\n", "NP-3a"),
            ("        self.deform_scans = nn.ModuleList([\n"
             "            DeformableScan(d_inner, kernel_size=ks) for _ in range(n_deform)\n"
             "        ])\n",
             "        self.deform_use_proj = deform_use_proj\n"
             "        self.deform_scans = nn.ModuleList([\n"
             "            DeformableScan(d_inner, kernel_size=ks, use_proj=deform_use_proj) for _ in range(n_deform)\n"
             "        ])\n", "NP-3b"),
            ('\nif __name__ == "__main__":',
             '\n\nclass DeformVSSBlockNP(VSSBlock):\n'
             '    """P1-NoProj (backbone): ssm_ratio TETAP dari YAML/VSSBlock (2.0) + ConvOffset tanpa proj.\n'
             '    Total model 6.329.230 params (+5,72% vs B2) -- sengaja di atas toleransi +/-5% (stress test)."""\n'
             '    SSM_CLASS = partial(DeformSS2D, deform_mode="k3_replace", deform_kernel_size=5, deform_use_proj=False)\n'
             '    # TIDAK meng-override __init__ (beda dgn DeformVSSBlock yg memaksa ssm_ratio=1.4)\n'
             '\n\nclass DeformXSSBlockNP(XSSBlock):\n'
             '    """P1-NoProj (neck). Lihat DeformVSSBlockNP."""\n'
             '    SSM_CLASS = partial(DeformSS2D, deform_mode="k3_replace", deform_kernel_size=5, deform_use_proj=False)\n'
             '\n\nif __name__ == "__main__":', "NP-4"),
        ], log)
        # D-1..D-6: kontrol D1 (RUNTIME; semua argumen baru default ke perilaku grid-fix persis, 1.0/(H-1) tetap bitwise sama)
        _patch(repo, "ultralytics/nn/modules/deform_ss2d.py", [
            ("    def __init__(self, embed_dim: int, kernel_size: int = 5, use_proj: bool = True):\n"
             "        super().__init__()\n"
             "        self.conv_offset = ConvOffset(embed_dim, kernel_size, use_proj=use_proj)\n",
             "    def __init__(self, embed_dim: int, kernel_size: int = 5, use_proj: bool = True,\n"
             "                 lock_spatial: bool = False, lock_path: bool = False, spatial_px: float = 0.5,\n"
             "                 center_path: bool = False, clamp_path: float = None,\n"
             "                 offset_lr_ratio: float = None, offset_warmup_epochs: int = 0):\n"
             "        super().__init__()\n"
             "        self.conv_offset = ConvOffset(embed_dim, kernel_size, use_proj=use_proj)\n"
             "        # D1 (patch D-1): kunci offset, batas spasial (px), stabilizer E4; offset_frozen diatur callback warm-up\n"
             "        self.lock_spatial, self.lock_path, self.spatial_px = bool(lock_spatial), bool(lock_path), float(spatial_px)\n"
             "        self.center_path, self.clamp_path = bool(center_path), clamp_path\n"
             "        self.offset_lr_ratio, self.offset_warmup_epochs = offset_lr_ratio, int(offset_warmup_epochs)\n"
             "        self.offset_frozen = False\n", "D-1"),
            ("        spatial_off, path_off = torch.split(offset, [2, 1], dim=1)\n",
             "        spatial_off, path_off = torch.split(offset, [2, 1], dim=1)\n"
             "        # D1 (patch D-2): getattr -> checkpoint lama tanpa atribut = perilaku grid-fix persis\n"
             "        _frz = getattr(self, 'offset_frozen', False)\n"
             "        if getattr(self, 'lock_spatial', False) or _frz:\n"
             "            spatial_off = torch.zeros_like(spatial_off)\n"
             "        if getattr(self, 'lock_path', False) or _frz:\n"
             "            path_off = torch.zeros_like(path_off)\n"
             "        else:\n"
             "            if getattr(self, 'center_path', False):\n"
             "                path_off = path_off - path_off.mean(dim=(2, 3), keepdim=True)\n"
             "            if getattr(self, 'clamp_path', None) is not None:\n"
             "                path_off = path_off.clamp(-self.clamp_path, self.clamp_path)\n"
             "        _s = 2.0 * getattr(self, 'spatial_px', 0.5)\n", "D-2"),
            ("        off_range = torch.tensor([1.0 / max(H - 1, 1), 1.0 / max(W - 1, 1)],\n",
             "        off_range = torch.tensor([_s / max(H - 1, 1), _s / max(W - 1, 1)],\n", "D-3"),
            ('    VALID_MODES = {"k3_replace", "k5_augment", "k4_replace_all"}\n',
             '    VALID_MODES = {"k3_replace", "k5_augment", "k4_replace_all", "k4_vert"}\n', "D-4a"),
            ('        K_map = {"k3_replace": 3, "k5_augment": 5, "k4_replace_all": 4}\n',
             '        K_map = {"k3_replace": 3, "k5_augment": 5, "k4_replace_all": 4, "k4_vert": 4}\n', "D-4b"),
            ("                 deform_use_proj: bool = True,\n"
             "                 **kwargs):\n",
             "                 deform_use_proj: bool = True,\n"
             "                 deform_scan_kwargs: dict = None,\n"
             "                 **kwargs):\n", "D-4c"),
            ('        n_deform = {"k3_replace": 1, "k5_augment": 1, "k4_replace_all": 4}[deform_mode]\n',
             '        n_deform = {"k3_replace": 1, "k5_augment": 1, "k4_replace_all": 4, "k4_vert": 1}[deform_mode]\n', "D-4d"),
            ("            DeformableScan(d_inner, kernel_size=ks, use_proj=deform_use_proj) for _ in range(n_deform)\n",
             "            DeformableScan(d_inner, kernel_size=ks, use_proj=deform_use_proj, **dict(deform_scan_kwargs or {}))\n"
             "            for _ in range(n_deform)\n", "D-4e"),
            ("        elif self.deform_mode == \"k4_replace_all\":\n"
             "            xs_list = []\n",
             "        elif self.deform_mode == \"k4_vert\":\n"
             "            # D1 E2 (patch D-5): row-major, kebalikannya, column-major, deformable\n"
             "            x_fwd = x.flatten(2)\n"
             "            x_bwd = torch.flip(x_fwd, dims=[-1])\n"
             "            x_col = x.transpose(2, 3).flatten(2)\n"
             "            x_def, idx = self.deform_scans[0](x)\n"
             "            xs = torch.stack([x_fwd, x_bwd, x_col, x_def], dim=1)\n"
             "            deform_indices.append((3, idx))\n\n"
             "        elif self.deform_mode == \"k4_replace_all\":\n"
             "            xs_list = []\n", "D-5a"),
            ("        elif self.deform_mode == \"k4_replace_all\":\n"
             "            y_total = torch.zeros(",
             "        elif self.deform_mode == \"k4_vert\":\n"
             "            y_fwd = ys[:, 0]\n"
             "            y_bwd = torch.flip(ys[:, 1], dims=[-1])\n"
             "            y_col = ys[:, 2].reshape(B, C, W, H).transpose(2, 3).reshape(B, C, L)\n"
             "            y_def = DeformableScan.reverse(ys[:, 3], deform_indices[0][1])\n"
             "            return y_fwd + y_bwd + y_col + y_def\n\n"
             "        elif self.deform_mode == \"k4_replace_all\":\n"
             "            y_total = torch.zeros(", "D-5b"),
            ('\n\nif __name__ == "__main__":',
             "\n\n# ===== D1 (patch D-6): blok varian E1-E6 =====" + _d1_block_src() + '\n\nif __name__ == "__main__":', "D-6"),
        ], log)
        # D2 (patch D-7): lapisan keluaran ConvOffset opsional tanpa bias / init bawaan (default = grid-fix persis, termasuk aliran RNG:
        # Conv2d tetap dibuat dgn bias lalu dinolkan spt sumber; hanya F1 memakai bias=False dan tidak dinolkan)
        _patch(repo, "ultralytics/nn/modules/deform_ss2d.py", [
            ("    def __init__(self, in_ch: int, kernel_size: int, use_proj: bool = True):\n",
             "    def __init__(self, in_ch: int, kernel_size: int, use_proj: bool = True, out_bias: bool = True, out_init: str = \"zero\"):\n", "D-7a"),
            ("        self.out = nn.Conv2d(in_ch, 3, kernel_size=1)\n"
             "        # Init offset kecil supaya awal training mirip SS2D\n"
             "        nn.init.zeros_(self.out.weight)\n"
             "        nn.init.zeros_(self.out.bias)\n",
             "        self.out = nn.Conv2d(in_ch, 3, kernel_size=1, bias=bool(out_bias))\n"
             "        # Init offset kecil supaya awal training mirip SS2D\n"
             "        # D2 (patch D-7): out_init \"default\" = init bawaan PyTorch (kode DefMamba resmi), tanpa penolan\n"
             "        assert out_init in (\"zero\", \"default\"), out_init\n"
             "        if out_init == \"zero\":\n"
             "            nn.init.zeros_(self.out.weight)\n"
             "            if self.out.bias is not None:\n"
             "                nn.init.zeros_(self.out.bias)\n", "D-7b"),
            ("                 offset_lr_ratio: float = None, offset_warmup_epochs: int = 0):\n"
             "        super().__init__()\n"
             "        self.conv_offset = ConvOffset(embed_dim, kernel_size, use_proj=use_proj)\n",
             "                 offset_lr_ratio: float = None, offset_warmup_epochs: int = 0,\n"
             "                 offset_out_bias: bool = True, offset_out_init: str = \"zero\"):\n"
             "        super().__init__()\n"
             "        self.conv_offset = ConvOffset(embed_dim, kernel_size, use_proj=use_proj,\n"
             "                                      out_bias=offset_out_bias, out_init=offset_out_init)\n"
             "        self.offset_out_bias, self.offset_out_init = bool(offset_out_bias), str(offset_out_init)\n", "D-7c"),
        ], log)
        # D3 (patch D-8): modul deformable scan DefMamba RESMI (G1). Hanya MENAMBAH mode "k3_official" dan kelasnya; mode lain tidak berubah.
        _patch(repo, "ultralytics/nn/modules/deform_ss2d.py", [
            ('    VALID_MODES = {"k3_replace", "k5_augment", "k4_replace_all", "k4_vert"}\n',
             '    VALID_MODES = {"k3_replace", "k5_augment", "k4_replace_all", "k4_vert", "k3_official"}\n', "D-8a"),
            ('        K_map = {"k3_replace": 3, "k5_augment": 5, "k4_replace_all": 4, "k4_vert": 4}\n',
             '        K_map = {"k3_replace": 3, "k5_augment": 5, "k4_replace_all": 4, "k4_vert": 4, "k3_official": 3}\n', "D-8b"),
            ('        n_deform = {"k3_replace": 1, "k5_augment": 1, "k4_replace_all": 4, "k4_vert": 1}[deform_mode]\n',
             '        n_deform = {"k3_replace": 1, "k5_augment": 1, "k4_replace_all": 4, "k4_vert": 1, "k3_official": 1}[deform_mode]\n'
             '        assert deform_mode != "k3_official" or not deform_scan_kwargs, "k3_official (G1) tidak menerima deform_scan_kwargs"\n', "D-8c"),
            ("            DeformableScan(d_inner, kernel_size=ks, use_proj=deform_use_proj, **dict(deform_scan_kwargs or {}))\n"
             "            for _ in range(n_deform)\n",
             "            (DeformableScanG1(d_inner, kernel_size=ks) if deform_mode == \"k3_official\" else\n"
             "             DeformableScan(d_inner, kernel_size=ks, use_proj=deform_use_proj, **dict(deform_scan_kwargs or {})))\n"
             "            for _ in range(n_deform)\n", "D-8d"),
            ("        elif self.deform_mode == \"k5_augment\":\n"
             "            xs_ss2d = cross_scan_axial(x)\n",
             "        elif self.deform_mode == \"k3_official\":\n"
             "            # D3 G1 (patch D-8): x_selective_scan resmi: xs[:, 2] = DS(x)[0].permute(0, 2, 1), ditulis ke tensor ber-dtype x\n"
             "            x_fwd = x.flatten(2)\n"
             "            x_bwd = torch.flip(x_fwd, dims=[-1])\n"
             "            temp, idx = self.deform_scans[0](x)\n"
             "            xs = torch.stack([x_fwd, x_bwd, temp.permute(0, 2, 1).to(x_fwd.dtype)], dim=1)\n"
             "            deform_indices.append((2, idx))\n\n"
             "        elif self.deform_mode == \"k5_augment\":\n"
             "            xs_ss2d = cross_scan_axial(x)\n", "D-8e"),
            ("        elif self.deform_mode == \"k5_augment\":\n"
             "            y_ss2d = cross_merge_axial(ys[:, :4], H, W)\n",
             "        elif self.deform_mode == \"k3_official\":\n"
             "            # D3 G1 (patch D-8): gabungan resmi (y0 + flip(y1) + DR(y2, idx)) / 3\n"
             "            return (ys[:, 0] + ys[:, 1].flip(dims=[-1]) + DeformableScanG1.reverse_g1(ys[:, 2], deform_indices[0][1])) / 3.\n\n"
             "        elif self.deform_mode == \"k5_augment\":\n"
             "            y_ss2d = cross_merge_axial(ys[:, :4], H, W)\n", "D-8f"),
            ("\n\n# ===== D1 (patch D-6): blok varian E1-E6 =====",
             G1_SRC + "\n\n# ===== D1 (patch D-6): blok varian E1-E6 =====", "D-8g"),
        ], log)
        _patch(repo, "ultralytics/nn/tasks.py", [
            ("    XSSBlock\n)\n",
             "    XSSBlock\n)\nfrom ultralytics.nn.modules.deform_ss2d import DeformVSSBlock, DeformXSSBlock, DeformVSSBlockNP, DeformXSSBlockNP\n", "3.1"),
            ("SimpleStem, VisionClueMerge, VSSBlock, XSSBlock\n        }:",
             "SimpleStem, VisionClueMerge, VSSBlock, XSSBlock, DeformVSSBlock, DeformXSSBlock, DeformVSSBlockNP, DeformXSSBlockNP\n        }:", "3.2"),
            ("RepC3, XSSBlock}:",
             "RepC3, XSSBlock, DeformXSSBlock, DeformXSSBlockNP}:", "3.3"),
            ('            ckpt = torch.load(file, map_location="cpu")\n\n    except ModuleNotFoundError as e:',
             '            ckpt = torch.load(file, map_location="cpu", weights_only=False)\n\n    except ModuleNotFoundError as e:', "4.1"),
            ('        check_requirements(e.name)  # install missing module\n        ckpt = torch.load(file, map_location="cpu")',
             '        check_requirements(e.name)  # install missing module\n        ckpt = torch.load(file, map_location="cpu", weights_only=False)', "4.2"),
        ], log)
        _patch(repo, "ultralytics/nn/tasks.py", [
            ("from ultralytics.nn.modules.deform_ss2d import DeformVSSBlock, DeformXSSBlock, DeformVSSBlockNP, DeformXSSBlockNP\n",
             "from ultralytics.nn.modules.deform_ss2d import DeformVSSBlock, DeformXSSBlock, DeformVSSBlockNP, DeformXSSBlockNP\n"
             f"from ultralytics.nn.modules.deform_ss2d import {', '.join(D1_BLOCKS)}  # D1\n", "D-T1"),
            # nama D1 DIDEPANKAN agar teks baru 3.2/3.3 tetap utuh (patch ulang idempoten)
            ("SimpleStem, VisionClueMerge, VSSBlock, XSSBlock, DeformVSSBlock, DeformXSSBlock, DeformVSSBlockNP, DeformXSSBlockNP\n        }:",
             f"{', '.join(D1_BLOCKS)},\n            SimpleStem, VisionClueMerge, VSSBlock, XSSBlock, DeformVSSBlock, DeformXSSBlock, "
             "DeformVSSBlockNP, DeformXSSBlockNP\n        }:", "D-T2"),
            ("RepC3, XSSBlock, DeformXSSBlock, DeformXSSBlockNP}:",
             f"{', '.join(D1_XSS)}, RepC3, XSSBlock, DeformXSSBlock, DeformXSSBlockNP}}:", "D-T3"),
        ], log)
        # D-O: build_optimizer -> grup ke-4 utk SEMUA parameter jaringan offset bila model punya DeformableScan dgn
        # offset_lr_ratio (E4): lr = lr dasar x rasio, weight_decay 0. Model lain: tidak ada grup ke-4 (perilaku lama).
        _patch(repo, "ultralytics/engine/trainer.py", [
            ("        if name in {\"Adam\", \"Adamax\", \"AdamW\", \"NAdam\", \"RAdam\"}:\n"
             "            optimizer = getattr(optim, name, optim.Adam)(g[2],",
             "        _offm = [m for m in model.modules() if getattr(m, \"offset_lr_ratio\", None) is not None]  # D-O (D1 E4)\n"
             "        _off = []\n"
             "        if _offm:\n"
             "            _rat = {float(m.offset_lr_ratio) for m in _offm}\n"
             "            assert len(_rat) == 1, f\"offset_lr_ratio tidak seragam: {_rat}\"\n"
             "            _rat = _rat.pop()\n"
             "            _seen = set()\n"
             "            for m in _offm:\n"
             "                for p in m.parameters():\n"
             "                    if id(p) not in _seen:\n"
             "                        _seen.add(id(p))\n"
             "                        _off.append(p)\n"
             "            g = tuple([p for p in gi if id(p) not in _seen] for gi in g)\n"
             "        if name in {\"Adam\", \"Adamax\", \"AdamW\", \"NAdam\", \"RAdam\"}:\n"
             "            optimizer = getattr(optim, name, optim.Adam)(g[2],", "D-O1"),
            ("        optimizer.add_param_group({\"params\": g[1], \"weight_decay\": 0.0})  # add g1 (BatchNorm2d weights)\n",
             "        optimizer.add_param_group({\"params\": g[1], \"weight_decay\": 0.0})  # add g1 (BatchNorm2d weights)\n"
             "        if _off:  # D-O (D1 E4): grup ke-4 = jaringan offset, lr x rasio, tanpa weight decay\n"
             "            optimizer.add_param_group({\"params\": _off, \"lr\": lr * _rat, \"weight_decay\": 0.0})\n"
             "            LOGGER.info(f\"D1 E4: grup offset {len(_off)} params, lr {lr * _rat:.3g} (x{_rat}), weight_decay 0\")\n", "D-O2"),
        ], log)
        _patch(repo, "ultralytics/utils/torch_utils.py", [
            ('    x = torch.load(f, map_location=torch.device("cpu"))\n    if "model" not in x:',
             '    x = torch.load(f, map_location=torch.device("cpu"), weights_only=False)\n    if "model" not in x:', "5.1"),
        ], log)

        cfg = repo / "ultralytics/cfg/models/mamba-yolo"
        base_yaml = (cfg / "Mamba-YOLO-T.yaml").read_text()
        y = re.sub(r"\bVSSBlock\b", "DeformVSSBlock", base_yaml)
        y = re.sub(r"\bXSSBlock\b", "DeformXSSBlock", y)
        (cfg / "DeMamba-YOLO-T.yaml").write_text(y)

        split_marker = "# Mamba-YOLO PAFPN"
        idx = base_yaml.find(split_marker)
        assert idx != -1, "penanda split YAML tidak ketemu -- struktur Mamba-YOLO-T.yaml berubah?"
        backbone_part, head_part = base_yaml[:idx], base_yaml[idx:]
        assert "VSSBlock" in backbone_part and "XSSBlock" not in backbone_part
        assert "XSSBlock" in head_part and "VSSBlock" not in head_part
        (cfg / "DeMamba-YOLO-T-backbone-only.yaml").write_text(re.sub(r"\bVSSBlock\b", "DeformVSSBlock", backbone_part) + head_part)
        (cfg / "DeMamba-YOLO-T-neck-only.yaml").write_text(backbone_part + re.sub(r"\bXSSBlock\b", "DeformXSSBlock", head_part))
        for vname, positions in {"bb-deep": [7], "bb-late": [5, 7], "bb-early": [1, 3]}.items():
            (cfg / f"DeMamba-YOLO-T-{vname}.yaml").write_text(_swap_positions(base_yaml, positions))

        _lines = base_yaml.split("\n")
        _t5 = None
        for _i, _l in enumerate(_lines):
            if _l.rstrip().endswith("# 5") and "VSSBlock" in _l and "Deform" not in _l:
                assert _t5 is None, "posisi 5: >1 baris cocok"
                _t5 = _i
        assert _t5 is not None, "posisi 5 tidak ditemukan"
        _dsd = ["  - [-1, 1, DeformVSSBlock, [512]]      # 5a (D)",
                "  - [-1, 1, VSSBlock, [512]]             # 5b (S)",
                "  - [-1, 1, DeformVSSBlock, [512]]      # 5c (D)"]
        _lines = _lines[:_t5] + _dsd + _lines[_t5 + 1:]
        _hit7 = 0
        for _i, _l in enumerate(_lines):
            if _l.rstrip().endswith("# 7") and "VSSBlock" in _l and "Deform" not in _l:
                _lines[_i] = _l.replace("VSSBlock", "DeformVSSBlock")
                _hit7 += 1
        assert _hit7 == 1, f"posisi 7: {_hit7}x"
        _text = "\n".join(_lines)
        for _old, _new in [
            ("  - [[-1, 5], 1, Concat, [1]]  # cat backbone P4",
             "  - [[-1, 7], 1, Concat, [1]]  # cat backbone P4 (geser +2 krn split posisi 5)"),
            ("  - [[-1, 11], 1, Concat, [1]]  # cat head P4",
             "  - [[-1, 13], 1, Concat, [1]]  # cat head P4 (geser +2 krn split posisi 5)"),
            ("  - [[-1, 8], 1, Concat, [1]]  # cat head P5",
             "  - [[-1, 10], 1, Concat, [1]]  # cat head P5 (geser +2 krn split posisi 5)"),
            ("  - [[14, 17, 20], 1, Detect, [nc]]  # Detect(P3, P4, P5)",
             "  - [[16, 19, 22], 1, Detect, [nc]]  # Detect(P3, P4, P5) (geser +2 krn split posisi 5)")]:
            assert _text.count(_old) == 1, f"GAGAL cari saat reindex: {_old!r}"
            _text = _text.replace(_old, _new)
        (cfg / "DeMamba-YOLO-T-bb-late-alt.yaml").write_text(_text)

        _patch(repo, "ultralytics/utils/metrics.py", [
            ("ap = np.trapz(np.interp(x, mrec, mpre), x)",
             "ap = (np.trapezoid if hasattr(np, 'trapezoid') else np.trapz)(np.interp(x, mrec, mpre), x)", "6.1"),
        ], log)

        _y = (cfg / "DeMamba-YOLO-T.yaml").read_text()
        assert _y.count("DeformVSSBlock") == 4 and _y.count("DeformXSSBlock") == 4, "YAML P1 tak terduga"
        _y = re.sub(r"\bDeformVSSBlock\b", "DeformVSSBlockNP", _y)
        _y = re.sub(r"\bDeformXSSBlock\b", "DeformXSSBlockNP", _y)
        (cfg / "DeMamba-YOLO-T-noproj.yaml").write_text(_y)

        # D1: YAML = YAML P1 dgn nama blok varian (10 blok, posisi P1)
        _y = (cfg / "DeMamba-YOLO-T.yaml").read_text()
        for _k, _sp in D1_SPEC.items():
            if _sp.get("ks") == "resmi":   # D3 G1: kelas per ksize resmi dipilih dari kanal argumen YAML (= stride)
                _yk = re.sub(r"\b(Deform[VX]SSBlock), \[(\d+)\]",
                             lambda mt, _k=_k: f"{mt.group(1)}{_k}K{G1_KS[int(mt.group(2))]}, [{mt.group(2)}]", _y)
                assert sum(_yk.count(f"Deform{b}{_k}K") for b in ("VSSBlock", "XSSBlock")) == 8, "YAML G1 tak terduga"
            else:
                _yk = re.sub(r"\bDeformVSSBlock\b", f"DeformVSSBlock{_k}", _y)
                _yk = re.sub(r"\bDeformXSSBlock\b", f"DeformXSSBlock{_k}", _yk)
                assert _yk.count(f"DeformVSSBlock{_k}") == 4 and _yk.count(f"DeformXSSBlock{_k}") == 4
            (cfg / MODEL_CONFIG[_k]["yaml"]).write_text(_yk)

        # 7.1 (molab): jumlah worker dataloader TIDAK dipotong ke os.cpu_count() bila CPU < worker yg diminta
        cpu = os.cpu_count() if cpu_count is None else cpu_count
        if cpu < workers:
            _patch(repo, "ultralytics/data/build.py", [
                ("    nw = min(os.cpu_count() // max(nd, 1), workers)  # number of workers",
                 f"    nw = min(max(os.cpu_count(), {int(workers)}) // max(nd, 1), workers)  # number of workers (patch 7.1 molab)", "7.1"),
            ], log)
        else:
            log.append(f"- 7.1 tidak perlu (os.cpu_count() {cpu} >= {workers} worker)")

        import yaml as _yaml
        steel_yaml = repo / "ultralytics/cfg/datasets/steelpipe.yaml"
        with open(steel_yaml, "w") as _f:
            _yaml.safe_dump({"path": str(steel_base), "train": "images/train2021", "val": "images/val2021",
                             "nc": 8, "names": STEEL_NAMES}, _f, sort_keys=False, allow_unicode=True)

        for f in ["ultralytics/nn/modules/mamba_yolo.py", "ultralytics/nn/modules/deform_ss2d.py", "ultralytics/nn/tasks.py",
                  "ultralytics/utils/torch_utils.py", "ultralytics/utils/metrics.py", "ultralytics/data/build.py",
                  "ultralytics/engine/trainer.py"]:
            py_compile.compile(str(repo / f), doraise=True)
        yaml_sha = {v["yaml"]: hashlib.sha256((cfg / v["yaml"]).read_bytes()).hexdigest() for v in MODEL_CONFIG.values()}
        return log, str(steel_yaml), yaml_sha


    def dataset_fingerprint(base):
        """sha256 atas daftar terurut (split/nama berkas, sha256 isi) citra + label steel-pipe -> membandingkan salinan data."""
        h = hashlib.sha256()
        n = 0
        for sub in ("images/train2021", "images/val2021", "labels/train2021", "labels/val2021"):
            d = Path(base) / sub
            for p in sorted(d.iterdir()):
                if p.is_file() and not p.name.endswith(".cache"):
                    h.update(f"{sub}/{p.name}:{hashlib.sha256(p.read_bytes()).hexdigest()}\n".encode())
                    n += 1
        return h.hexdigest(), n


    def cache_bytes(base, split, imgsz=640):
        """Perkiraan byte cache RAM Ultralytics (citra di-resize sisi panjang -> imgsz, BGR uint8) dari header citra."""
        from PIL import Image
        tot, n = 0, 0
        for p in sorted((Path(base) / "images" / split).iterdir()):
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
                continue
            with Image.open(p) as im:
                w0, h0 = im.size
            r = imgsz / max(h0, w0)
            w, h = (min(math.ceil(w0 * r), imgsz), min(math.ceil(h0 * r), imgsz)) if r != 1 else (w0, h0)
            tot += w * h * 3
            n += 1
        return tot, n
    ''',
    }
    for _n, _s in _SRC.items():
        (WORK / _n).write_text(_s)
    if str(WORK) not in sys.path:
        sys.path.insert(0, str(WORK))
    importlib.invalidate_caches()
    import molab_utils as mu
    import paper2_patch as pp
    mu = importlib.reload(mu)
    pp = importlib.reload(pp)
    return mu, pp


@app.cell
def sumber_deform(base64):
    # deform_ss2d.py GRID-FIX (= code/deform_ss2d.py rilis GitHub Paper 2; sha256 675445871a2e4d55...), dicek di sel repo
    DEFORM_SS2D_SRC = base64.b64decode(
        "IiIiCkRlZm9ybVNTMkQg4oCUIERlZm9ybWFibGUgU2VsZWN0aXZlIFNjYW4gMkQgTW9kdWxlCj09PT09PT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09CgpTdWJjbGFzcyBkYXJpIFNTMkQgZGkgTWFtYmEtWU9MTyB5YW5nIG1lbmdn"
        "YW50aSBzY2FubmluZyB0ZXRhcCAoQ3Jvc3NTY2FuIDQgYXJhaCkKZGVuZ2FuIGRlZm9ybWFibGUgc2Nhbm5pbmcgYWxhIERlZk1h"
        "bWJhIChMaXUgZXQgYWwuLCBDVlBSIDIwMjUpLgoKVGlnYSBtb2RlIGtvbmZpZ3VyYWJlbCB2aWEgYGRlZm9ybV9tb2RlYDoKICAt"
        "ICJrM19yZXBsYWNlIiAgICAgIDogSz0zICgxIGZvcndhcmQgKyAxIGJhY2t3YXJkICsgMSBkZWZvcm1hYmxlKSDigJQgaWt1dGkg"
        "RGVmTWFtYmEgcGVyc2lzCiAgLSAiazVfYXVnbWVudCIgICAgICA6IEs9NSAoNCBTUzJEICsgMSBkZWZvcm1hYmxlKSDigJQgcGFs"
        "aW5nIGtheWEKICAtICJrNF9yZXBsYWNlX2FsbCIgIDogSz00IGRlZm9ybWFibGUgc2VtdWEgYXJhaCDigJQgcGFsaW5nIGFncmVz"
        "aWYKCkltcGxlbWVudGFzaSBwdXJlLVB5VG9yY2ggKHRhbnBhIGtlcm5lbCBDVURBIGJhcnUpIHVudHVrIGtlbXVkYWhhbiBkZWJ1"
        "Zy4KVGV0YXAgbWVtYWthaSBrZXJuZWwgc2VsZWN0aXZlX3NjYW4gQ1VEQSB5YW5nIHN1ZGFoIGFkYSBkaSBNYW1iYS1ZT0xPLgoK"
        "UGVuZW1wYXRhbjogZHJvcCBmaWxlIGluaSBrZSB1bHRyYWx5dGljcy9ubi9tb2R1bGVzL2RlZm9ybV9zczJkLnB5CiIiIgoKaW1w"
        "b3J0IG1hdGgKaW1wb3J0IHRvcmNoCmltcG9ydCB0b3JjaC5ubiBhcyBubgppbXBvcnQgdG9yY2gubm4uZnVuY3Rpb25hbCBhcyBG"
        "CmZyb20gZWlub3BzIGltcG9ydCByZWFycmFuZ2UsIHJlcGVhdApmcm9tIGZ1bmN0b29scyBpbXBvcnQgcGFydGlhbAoKIyBJbXBv"
        "cnQgZGFyaSBNYW1iYS1ZT0xPCmZyb20gLm1hbWJhX3lvbG8gaW1wb3J0IFNTMkQsIFZTU0Jsb2NrLCBYU1NCbG9jawpmcm9tIC5j"
        "b21tb25fdXRpbHNfbWJ5b2xvIGltcG9ydCBTZWxlY3RpdmVTY2FuQ29yZQoKCiMgPT09PT09PT09PT09PT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PQojICBPZmZzZXQgTmV0d29yayDigJQgbWVu"
        "aXJ1IERlZk1hbWJhIENvbnZPZmZzZXQKIyA9PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PT09PT09PT09CgpjbGFzcyBDb252T2Zmc2V0KG5uLk1vZHVsZSk6CiAgICAiIiIKICAgIE1lbXBy"
        "ZWRpa3NpIG9mZnNldCAozpR5LCDOlHgpICsgcGF0aCBpbmRleCAozpRwKSBkYXJpIGZlYXR1cmUgbWFwLgoKICAgIElucHV0OiAg"
        "KEIsIEMsIEgsIFcpCiAgICBPdXRwdXQ6IChCLCAzLCBILCBXKSAg4oCUIGNoYW5uZWwgMCwxID0gzpR5LCDOlHg7IGNoYW5uZWwg"
        "MiA9IM6UcCAocGF0aCkKICAgICIiIgogICAgZGVmIF9faW5pdF9fKHNlbGYsIGluX2NoOiBpbnQsIGtlcm5lbF9zaXplOiBpbnQp"
        "OgogICAgICAgIHN1cGVyKCkuX19pbml0X18oKQogICAgICAgIHBhZCA9IGtlcm5lbF9zaXplIC8vIDIgaWYga2VybmVsX3NpemUg"
        "PiAxIGVsc2UgMAogICAgICAgIHNlbGYucHJvaiA9IG5uLkNvbnYyZChpbl9jaCwgaW5fY2gsIGtlcm5lbF9zaXplPTEpCiAgICAg"
        "ICAgc2VsZi5ub3JtID0gbm4uTGF5ZXJOb3JtKGluX2NoKQogICAgICAgIHNlbGYuYWN0ID0gbm4uR0VMVSgpCiAgICAgICAgc2Vs"
        "Zi5kd2NvbnYgPSBubi5Db252MmQoaW5fY2gsIGluX2NoLCBrZXJuZWxfc2l6ZT1rZXJuZWxfc2l6ZSwKICAgICAgICAgICAgICAg"
        "ICAgICAgICAgICAgICAgICBwYWRkaW5nPXBhZCwgZ3JvdXBzPWluX2NoKQogICAgICAgICMgQ2hhbm5lbCBhdHRlbnRpb24gc2Vk"
        "ZXJoYW5hIChzcXVlZXplLWV4Y2l0YXRpb24pCiAgICAgICAgc2VsZi5jYSA9IG5uLlNlcXVlbnRpYWwoCiAgICAgICAgICAgIG5u"
        "LkFkYXB0aXZlQXZnUG9vbDJkKDEpLAogICAgICAgICAgICBubi5Db252MmQoaW5fY2gsIG1heChpbl9jaCAvLyA0LCA0KSwga2Vy"
        "bmVsX3NpemU9MSksCiAgICAgICAgICAgIG5uLkdFTFUoKSwKICAgICAgICAgICAgbm4uQ29udjJkKG1heChpbl9jaCAvLyA0LCA0"
        "KSwgaW5fY2gsIGtlcm5lbF9zaXplPTEpLAogICAgICAgICAgICBubi5TaWdtb2lkKCksCiAgICAgICAgKQogICAgICAgICMgT3V0"
        "cHV0IDMgY2hhbm5lbDogzpR5LCDOlHgsIM6UcAogICAgICAgIHNlbGYub3V0ID0gbm4uQ29udjJkKGluX2NoLCAzLCBrZXJuZWxf"
        "c2l6ZT0xKQogICAgICAgICMgSW5pdCBvZmZzZXQga2VjaWwgc3VwYXlhIGF3YWwgdHJhaW5pbmcgbWlyaXAgU1MyRAogICAgICAg"
        "IG5uLmluaXQuemVyb3NfKHNlbGYub3V0LndlaWdodCkKICAgICAgICBubi5pbml0Lnplcm9zXyhzZWxmLm91dC5iaWFzKQoKICAg"
        "IGRlZiBmb3J3YXJkKHNlbGYsIHg6IHRvcmNoLlRlbnNvcikgLT4gdG9yY2guVGVuc29yOgogICAgICAgICMgeDogKEIsIEMsIEgs"
        "IFcpCiAgICAgICAgeSA9IHNlbGYucHJvaih4KQogICAgICAgICMgTGF5ZXJOb3JtIGRpIGNoYW5uZWw6IHBpbmRhaCBrZSAoQiwg"
        "SCwgVywgQykKICAgICAgICB5ID0geS5wZXJtdXRlKDAsIDIsIDMsIDEpCiAgICAgICAgeSA9IHNlbGYubm9ybSh5KQogICAgICAg"
        "IHkgPSB5LnBlcm11dGUoMCwgMywgMSwgMikuY29udGlndW91cygpCiAgICAgICAgeSA9IHNlbGYuYWN0KHkpCiAgICAgICAgeSA9"
        "IHNlbGYuZHdjb252KHkpCiAgICAgICAgeSA9IHkgKiBzZWxmLmNhKHkpCiAgICAgICAgcmV0dXJuIHNlbGYub3V0KHkpICAjIChC"
        "LCAzLCBILCBXKQoKCiMgPT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PQojICBEZWZvcm1hYmxlIFNjYW4g4oCUIHZlcnNpIHB1cmUtUHlUb3JjaAojID09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT0KCmNsYXNzIERlZm9y"
        "bWFibGVTY2FuKG5uLk1vZHVsZSk6CiAgICAiIiIKICAgIE1lbmdnYW50aWthbiBDcm9zc1NjYW4gdW50dWsgc2F0dSBhcmFoIGRl"
        "Zm9ybWFibGUuCgogICAgSW50aSBvcGVyYXNpIChtZW5naWt1dGkgRGVmTWFtYmEpOgogICAgICAxLiBQcmVkaWtzaSBvZmZzZXQg"
        "KM6UeSwgzpR4KSArIHBhdGggaW5kZXggzpRwIGRhcmkgZml0dXIgaW5wdXQKICAgICAgMi4gU2FtcGxlIGZpdHVyIGRpIHBvc2lz"
        "aSBhZGFwdGlmIHDMgiA9IHBfcmVmICsgzpRwIHZpYSBiaWxpbmVhciBpbnRlcnBvbGF0aW9uCiAgICAgIDMuIFNvcnQgdG9rZW4g"
        "YmVyZGFzYXJrYW4gcG9zaXNpIHBhdGggYWRhcHRpZiDihpIgdXJ1dGFuIGRlZm9ybWFibGUKICAgICAgNC4gUmV0dXJuIHRva2Vu"
        "IHVydXQgKyBpbmRla3MgdW50dWsgdW4tc29ydCBuYW50aQoKICAgIElucHV0OiAgeCAoQiwgQywgSCwgVykKICAgIE91dHB1dDog"
        "eF9kZWZvcm1lZCAoQiwgQywgTiksIGluZGljZXMgKEIsIE4pCiAgICAgICAgICAgIGRpIG1hbmEgTiA9IEgqVwogICAgIiIiCiAg"
        "ICBkZWYgX19pbml0X18oc2VsZiwgZW1iZWRfZGltOiBpbnQsIGtlcm5lbF9zaXplOiBpbnQgPSA1KToKICAgICAgICBzdXBlcigp"
        "Ll9faW5pdF9fKCkKICAgICAgICBzZWxmLmNvbnZfb2Zmc2V0ID0gQ29udk9mZnNldChlbWJlZF9kaW0sIGtlcm5lbF9zaXplKQoK"
        "ICAgIEB0b3JjaC5ub19ncmFkKCkKICAgIGRlZiBfcmVmX2dyaWQoc2VsZiwgSDogaW50LCBXOiBpbnQsIEI6IGludCwgZHR5cGUs"
        "IGRldmljZSk6CiAgICAgICAgIiIiUmVmZXJlbmNlIGdyaWQgbm9ybWFsaXplZCBbLTEsIDFdIHVudHVrIGdyaWRfc2FtcGxlLiIi"
        "IgogICAgICAgIHJ5LCByeCA9IHRvcmNoLm1lc2hncmlkKAogICAgICAgICAgICB0b3JjaC5saW5zcGFjZSgwLjAsIEggLSAxLjAs"
        "IEgsIGR0eXBlPWR0eXBlLCBkZXZpY2U9ZGV2aWNlKSwKICAgICAgICAgICAgdG9yY2gubGluc3BhY2UoMC4wLCBXIC0gMS4wLCBX"
        "LCBkdHlwZT1kdHlwZSwgZGV2aWNlPWRldmljZSksCiAgICAgICAgICAgIGluZGV4aW5nPSdpaicKICAgICAgICApCiAgICAgICAg"
        "cmVmID0gdG9yY2guc3RhY2soKHJ5LCByeCksIC0xKSAgIyAoSCwgVywgMikKICAgICAgICByZWZbLi4uLCAxXS5kaXZfKFcgLSAx"
        "LjApLm11bF8oMi4wKS5zdWJfKDEuMCkKICAgICAgICByZWZbLi4uLCAwXS5kaXZfKEggLSAxLjApLm11bF8oMi4wKS5zdWJfKDEu"
        "MCkKICAgICAgICByZXR1cm4gcmVmW05vbmVdLmV4cGFuZChCLCAtMSwgLTEsIC0xKSAgIyAoQiwgSCwgVywgMikKCiAgICBAdG9y"
        "Y2gubm9fZ3JhZCgpCiAgICBkZWYgX3BhdGhfcmVmKHNlbGYsIE46IGludCwgQjogaW50LCBkdHlwZSwgZGV2aWNlKToKICAgICAg"
        "ICAiIiJQYXRoIHJlZmVyZW5jZSAxRCBub3JtYWxpemVkIFstMSwgMV0uIiIiCiAgICAgICAgcmVmID0gdG9yY2gubGluc3BhY2Uo"
        "MC4wLCBOIC0gMS4wLCBOLCBkdHlwZT1kdHlwZSwgZGV2aWNlPWRldmljZSkKICAgICAgICByZWYgPSByZWYuZGl2KE4gLSAxLjAp"
        "Lm11bCgyLjApLnN1YigxLjApCiAgICAgICAgcmV0dXJuIHJlZltOb25lXS5leHBhbmQoQiwgLTEpICAjIChCLCBOKQoKICAgIGRl"
        "ZiBmb3J3YXJkKHNlbGYsIHg6IHRvcmNoLlRlbnNvcik6CiAgICAgICAgQiwgQywgSCwgVyA9IHguc2hhcGUKICAgICAgICBOID0g"
        "SCAqIFcKICAgICAgICBkdHlwZSwgZGV2aWNlID0geC5kdHlwZSwgeC5kZXZpY2UKCiAgICAgICAgIyAxLiBQcmVkaWtzaSBvZmZz"
        "ZXQgKM6UeSwgzpR4LCDOlHApCiAgICAgICAgb2Zmc2V0ID0gc2VsZi5jb252X29mZnNldCh4KSAgIyAoQiwgMywgSCwgVykKICAg"
        "ICAgICBzcGF0aWFsX29mZiwgcGF0aF9vZmYgPSB0b3JjaC5zcGxpdChvZmZzZXQsIFsyLCAxXSwgZGltPTEpCgogICAgICAgICMg"
        "Mi4gQmlsaW5lYXIgc2FtcGxlIGRlbmdhbiBvZmZzZXQgc3Bhc2lhbAogICAgICAgICMgZHR5cGU9ZHR5cGUgV0FKSUI6IHRhbnBh"
        "IGluaSwgdG9yY2gudGVuc29yKFsuLi5dKSBkZWZhdWx0IGtlIGZwMzIsCiAgICAgICAgIyBkYW4gc2FhdCB2YWxpZGFzaSBVbHRy"
        "YWx5dGljcyBtZW5qYWxhbmthbiBtb2RlbCB2aWEgLmhhbGYoKSAoYnVrYW4KICAgICAgICAjIGxld2F0IGF1dG9jYXN0KCkgeWFu"
        "ZyBvdG9tYXRpcyBtZW55YW1ha2FuIHRpcGUpLCBwcm9tb3NpIEhhbGYtPmZwMzIKICAgICAgICAjIGRpIHNpbmkgbWVtYnVhdCAn"
        "cG9zJyBqYWRpIGZwMzIgc2VtZW50YXJhICd4JyB0ZXRhcCBIYWxmIC0+IGNyYXNoCiAgICAgICAgIyBncmlkX3NhbXBsZSAoIkhh"
        "bGZUZW5zb3IgZG9lcyBub3QgZXF1YWwgRmxvYXRUZW5zb3IiKS4KICAgICAgICBvZmZfcmFuZ2UgPSB0b3JjaC50ZW5zb3IoWzEu"
        "MCAvIG1heChIIC0gMSwgMSksIDEuMCAvIG1heChXIC0gMSwgMSldLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICBk"
        "dHlwZT1kdHlwZSwgZGV2aWNlPWRldmljZSkucmVzaGFwZSgxLCAyLCAxLCAxKQogICAgICAgIHNwYXRpYWxfb2ZmID0gc3BhdGlh"
        "bF9vZmYudGFuaCgpLm11bChvZmZfcmFuZ2UpCiAgICAgICAgc3BhdGlhbF9vZmYgPSByZWFycmFuZ2Uoc3BhdGlhbF9vZmYsICdi"
        "IHAgaCB3IC0+IGIgaCB3IHAnKS5jb250aWd1b3VzKCkKICAgICAgICByZWYgPSBzZWxmLl9yZWZfZ3JpZChILCBXLCBCLCBkdHlw"
        "ZSwgZGV2aWNlKQogICAgICAgIHBvcyA9IHJlZiArIHNwYXRpYWxfb2ZmICAjIChCLCBILCBXLCAyKQoKICAgICAgICAjIGF1dG9j"
        "YXN0KGVuYWJsZWQ9RmFsc2UpICsgY2FzdCBla3NwbGlzaXQga2UgZnAzMjogcGVydGFoYW5hbiBsYXBpcyBrZWR1YS4KICAgICAg"
        "ICAjIGdyaWRfc2FtcGxlIHNlbnNpdGlmIHRlcmhhZGFwIGtlY29jb2thbiBkdHlwZSBpbnB1dCB2cyBncmlkOyBtZW1ha3NhCiAg"
        "ICAgICAgIyBmcDMyIGRpIHNpbmkgbWVtYnVhdG55YSBrZWJhbCB0ZXJoYWRhcCBwZXJiZWRhYW4gcHJlY2lzaW9uLXN0YXRlCiAg"
        "ICAgICAgIyBhbnRhcmEgdHJhaW5pbmcgKGF1dG9jYXN0KSB2cyB2YWxpZGFzaSAobW9kZWwuaGFsZigpKSBVbHRyYWx5dGljcy4K"
        "ICAgICAgICB3aXRoIHRvcmNoLmF1dG9jYXN0KGRldmljZV90eXBlPXguZGV2aWNlLnR5cGUsIGVuYWJsZWQ9RmFsc2UpOgogICAg"
        "ICAgICAgICB4X3NhbXBsZWQgPSBGLmdyaWRfc2FtcGxlKAogICAgICAgICAgICAgICAgeC5mbG9hdCgpLCBwb3NbLi4uLCAoMSwg"
        "MCldLmZsb2F0KCksICAjICh5LCB4KSAtPiAoeCwgeSkgdW50dWsgZ3JpZF9zYW1wbGUKICAgICAgICAgICAgICAgIG1vZGU9J2Jp"
        "bGluZWFyJywgYWxpZ25fY29ybmVycz1UcnVlCiAgICAgICAgICAgICkudG8oZHR5cGUpICAjIChCLCBDLCBILCBXKQogICAgICAg"
        "IHhfZmxhdCA9IHhfc2FtcGxlZC5mbGF0dGVuKDIpICAjIChCLCBDLCBOKQoKICAgICAgICAjIDMuIFNvcnQgYnkgcGF0aCBwb3Np"
        "dGlvbgogICAgICAgIHBhdGhfb2ZmID0gcGF0aF9vZmYudGFuaCgpLmZsYXR0ZW4oMSkgICMgKEIsIE4pCiAgICAgICAgcGF0aF9y"
        "ZWYgPSBzZWxmLl9wYXRoX3JlZihOLCBCLCBkdHlwZSwgZGV2aWNlKSAgIyAoQiwgTikKICAgICAgICBwYXRoX3BvcyA9IHBhdGhf"
        "b2ZmICsgcGF0aF9yZWYgICMgKEIsIE4pCgogICAgICAgIGluZGljZXMgPSB0b3JjaC5hcmdzb3J0KHBhdGhfcG9zLCBkaW09LTEp"
        "ICAjIChCLCBOKQogICAgICAgIGlkeF9leHBhbmQgPSBpbmRpY2VzLnVuc3F1ZWV6ZSgxKS5leHBhbmQoLTEsIEMsIC0xKQogICAg"
        "ICAgIHhfaGFyZCA9IHRvcmNoLmdhdGhlcih4X2ZsYXQsIDIsIGlkeF9leHBhbmQpICAjIChCLCBDLCBOKSBwZXJtdXRhc2kgZWtz"
        "YWsKCiAgICAgICAgIyBTdHJhaWdodC10aHJvdWdoIGVzdGltYXRvcjogYXJnc29ydCB0aWRhayBkaWZlcmVuc2lhYmVsLCBzZWhp"
        "bmdnYSB0YW5wYQogICAgICAgICMgaW5pIHBhdGggb2Zmc2V0ICjOlHApIHRpZGFrIHBlcm5haCBtZW5lcmltYSBncmFkaWVuIGRh"
        "biBzY2FuIHBhdGggdGlkYWsKICAgICAgICAjIGJlbGFqYXIuIE5pbGFpIGZvcndhcmQgdGlkYWsgYmVydWJhaCBrYXJlbmEgKHhf"
        "c29mdCAtIHhfc29mdC5kZXRhY2goKSkgPSAwLgogICAgICAgIHNvcnRlZF9wb3MgPSB0b3JjaC5nYXRoZXIocGF0aF9wb3MsIDEs"
        "IGluZGljZXMpICAjIChCLCBOKSBkaWZlcmVuc2lhYmVsCiAgICAgICAgZ3JpZCA9IHRvcmNoLnN0YWNrKFtzb3J0ZWRfcG9zLCB0"
        "b3JjaC56ZXJvc19saWtlKHNvcnRlZF9wb3MpXSwgLTEpLnVuc3F1ZWV6ZSgxKQogICAgICAgIHdpdGggdG9yY2guYXV0b2Nhc3Qo"
        "ZGV2aWNlX3R5cGU9eF9mbGF0LmRldmljZS50eXBlLCBlbmFibGVkPUZhbHNlKToKICAgICAgICAgICAgeF9zb2Z0ID0gRi5ncmlk"
        "X3NhbXBsZSh4X2ZsYXQuZmxvYXQoKS51bnNxdWVlemUoMiksIGdyaWQuZmxvYXQoKSwgbW9kZT0nYmlsaW5lYXInLAogICAgICAg"
        "ICAgICAgICAgICAgICAgICAgICAgICAgICAgIHBhZGRpbmdfbW9kZT0nYm9yZGVyJywgYWxpZ25fY29ybmVycz1UcnVlKS5zcXVl"
        "ZXplKDIpLnRvKHhfZmxhdC5kdHlwZSkKICAgICAgICB4X2RlZm9ybWVkID0geF9oYXJkICsgKHhfc29mdCAtIHhfc29mdC5kZXRh"
        "Y2goKSkgICMgKEIsIEMsIE4pCgogICAgICAgIHJldHVybiB4X2RlZm9ybWVkLCBpbmRpY2VzCgogICAgQHN0YXRpY21ldGhvZAog"
        "ICAgZGVmIHJldmVyc2UoeF9zZXE6IHRvcmNoLlRlbnNvciwgaW5kaWNlczogdG9yY2guVGVuc29yKSAtPiB0b3JjaC5UZW5zb3I6"
        "CiAgICAgICAgIiIiVW4tc29ydDoga2VtYmFsaWthbiB1cnV0YW4gdG9rZW4ga2UgcG9zaXNpIHNwYXRpYWwgYXNsaS4iIiIKICAg"
        "ICAgICBCLCBDLCBOID0geF9zZXEuc2hhcGUKICAgICAgICBpbmRleF9yZSA9IHRvcmNoLnplcm9zX2xpa2UoaW5kaWNlcykKICAg"
        "ICAgICBpbmRleF9yZS5zY2F0dGVyXygxLCBpbmRpY2VzLAogICAgICAgICAgICAgICAgICAgICAgICAgIHRvcmNoLmFyYW5nZShO"
        "LCBkZXZpY2U9eF9zZXEuZGV2aWNlKS51bnNxdWVlemUoMCkuZXhwYW5kKEIsIC0xKSkKICAgICAgICByZXR1cm4gdG9yY2guZ2F0"
        "aGVyKHhfc2VxLCAyLCBpbmRleF9yZS51bnNxdWVlemUoMSkuZXhwYW5kKC0xLCBDLCAtMSkpCgoKIyA9PT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09CiMgIENyb3NzU2Nhbl9N"
        "aXhlZCDigJQgcGVuZ2dhbnRpIENyb3NzU2NhbiBkZW5nYW4gbW9kZSBrb25maWd1cmFiZWwKIyA9PT09PT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09CgpkZWYgY3Jvc3Nfc2Nhbl9h"
        "eGlhbCh4OiB0b3JjaC5UZW5zb3IpIC0+IHRvcmNoLlRlbnNvcjoKICAgICIiIlNjYW4gNCBhcmFoIGJpYXNhIChDcm9zc1NjYW4g"
        "U1MyRCBhc2xpKSDigJQgdmVyc2kgbm9uLWF1dG9ncmFkIEZ1bmN0aW9uLiIiIgogICAgQiwgQywgSCwgVyA9IHguc2hhcGUKICAg"
        "IEwgPSBIICogVwogICAgeHMgPSB4Lm5ld19lbXB0eShCLCA0LCBDLCBMKQogICAgeHNbOiwgMF0gPSB4LmZsYXR0ZW4oMikgICAg"
        "ICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAjIHJvdy1tYWpvcgogICAgeHNbOiwgMV0gPSB4LnRyYW5zcG9zZSgyLCAz"
        "KS5mbGF0dGVuKDIpICAgICAgICAgICAgICAgICAgICAjIGNvbC1tYWpvcgogICAgeHNbOiwgMjo0XSA9IHRvcmNoLmZsaXAoeHNb"
        "OiwgMDoyXSwgZGltcz1bLTFdKSAgICAgICAgICAgICAjIHJldmVyc2Uga2VkdWFueWEKICAgIHJldHVybiB4cwoKCmRlZiBjcm9z"
        "c19tZXJnZV9heGlhbCh5czogdG9yY2guVGVuc29yLCBIOiBpbnQsIFc6IGludCkgLT4gdG9yY2guVGVuc29yOgogICAgIiIiSW52"
        "ZXJzZSBkYXJpIGNyb3NzX3NjYW5fYXhpYWwuIiIiCiAgICBCLCBLLCBDLCBMID0geXMuc2hhcGUKICAgIHlzX3JlID0geXMuY2xv"
        "bmUoKQogICAgeXNfcmVbOiwgMjo0XSA9IHRvcmNoLmZsaXAoeXNbOiwgMjo0XSwgZGltcz1bLTFdKQogICAgeXNfcmVbOiwgMV0g"
        "PSB5c19yZVs6LCAxXS52aWV3KEIsIEMsIFcsIEgpLnRyYW5zcG9zZSgyLCAzKS5yZXNoYXBlKEIsIEMsIEwpCiAgICB5c19yZVs6"
        "LCAzXSA9IHlzX3JlWzosIDNdLnZpZXcoQiwgQywgVywgSCkudHJhbnNwb3NlKDIsIDMpLnJlc2hhcGUoQiwgQywgTCkKICAgIHJl"
        "dHVybiB5c19yZS5zdW0oZGltPTEpCgoKIyA9PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PT09PT09PT09CiMgIERlZm9ybVNTMkQg4oCUIGtlbGFzIHV0YW1hCiMgPT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PQoKY2xhc3MgRGVmb3Jt"
        "U1MyRChTUzJEKToKICAgICIiIgogICAgU3ViY2xhc3MgU1MyRCBkZW5nYW4gZGVmb3JtYWJsZSBzY2FubmluZy4KCiAgICBkZWZv"
        "cm1fbW9kZToKICAgICAgImszX3JlcGxhY2UiICAgICA6IEs9MyAoZm9yd2FyZCArIGJhY2t3YXJkICsgZGVmb3JtYWJsZSkgICAg"
        "ICAgIOKGkiBpa3V0IERlZk1hbWJhCiAgICAgICJrNV9hdWdtZW50IiAgICAgOiBLPTUgKDQgU1MyRCArIDEgZGVmb3JtYWJsZSkg"
        "ICAgICAgICAgICAgICAgICDihpIgcGFsaW5nIGtheWEKICAgICAgIms0X3JlcGxhY2VfYWxsIiA6IEs9NCAoc2VtdWEgYXJhaCBq"
        "YWRpIGRlZm9ybWFibGUgaW5kZXBlbmRlbikgIOKGkiBwYWxpbmcgYWdyZXNpZgoKICAgIFN0YWdlIG1lbmVudHVrYW4ga2VybmVs"
        "IHNpemUgb2Zmc2V0IG5ldHdvcms6CiAgICAgIHN0YWdlIDAgKEgvNCk6IEs9OSAgICBzdGFnZSAyIChILzE2KTogSz01CiAgICAg"
        "IHN0YWdlIDEgKEgvOCk6IEs9NyAgICBzdGFnZSAzIChILzMyKTogSz0zCiAgICAiIiIKICAgIFZBTElEX01PREVTID0geyJrM19y"
        "ZXBsYWNlIiwgIms1X2F1Z21lbnQiLCAiazRfcmVwbGFjZV9hbGwifQoKICAgIGRlZiBfX2luaXRfXyhzZWxmLCAqYXJncywKICAg"
        "ICAgICAgICAgICAgICBkZWZvcm1fbW9kZTogc3RyID0gImszX3JlcGxhY2UiLAogICAgICAgICAgICAgICAgIGRlZm9ybV9zdGFn"
        "ZTogaW50ID0gMCwKICAgICAgICAgICAgICAgICBkZWZvcm1fa2VybmVsX3NpemU6IGludCA9IE5vbmUsCiAgICAgICAgICAgICAg"
        "ICAgKiprd2FyZ3MpOgogICAgICAgIGFzc2VydCBkZWZvcm1fbW9kZSBpbiBzZWxmLlZBTElEX01PREVTLCBcCiAgICAgICAgICAg"
        "IGYiZGVmb3JtX21vZGUgaGFydXMgc2FsYWggc2F0dSBkYXJpIHtzZWxmLlZBTElEX01PREVTfSwgZGFwYXQ6IHtkZWZvcm1fbW9k"
        "ZX0iCgogICAgICAgIEtfbWFwID0geyJrM19yZXBsYWNlIjogMywgIms1X2F1Z21lbnQiOiA1LCAiazRfcmVwbGFjZV9hbGwiOiA0"
        "fQogICAgICAgIHNlbGYuX3RhcmdldF9LID0gS19tYXBbZGVmb3JtX21vZGVdCgogICAgICAgIHN1cGVyKCkuX19pbml0X18oKmFy"
        "Z3MsICoqa3dhcmdzKQoKICAgICAgICBzZWxmLmRlZm9ybV9tb2RlID0gZGVmb3JtX21vZGUKICAgICAgICBzZWxmLmRlZm9ybV9z"
        "dGFnZSA9IGRlZm9ybV9zdGFnZQoKICAgICAgICAjIFJlaW5pc2lhbGlzYXNpIHBhcmFtZXRlciBTU00gZGVuZ2FuIEsgYmFydQog"
        "ICAgICAgIGlmIHNlbGYuX3RhcmdldF9LICE9IDQ6CiAgICAgICAgICAgIHNlbGYuX3JlaW5pdF9zc21fcGFyYW1zKHNlbGYuX3Rh"
        "cmdldF9LKQoKICAgICAgICAjIE9mZnNldCBuZXR3b3JrKHMpCiAgICAgICAga3NfZGVmYXVsdCA9IHswOiA5LCAxOiA3LCAyOiA1"
        "LCAzOiAzfS5nZXQoZGVmb3JtX3N0YWdlLCA1KQogICAgICAgIGtzID0gZGVmb3JtX2tlcm5lbF9zaXplIGlmIGRlZm9ybV9rZXJu"
        "ZWxfc2l6ZSBpcyBub3QgTm9uZSBlbHNlIGtzX2RlZmF1bHQKCiAgICAgICAgZF9pbm5lciA9IHNlbGYueF9wcm9qX3dlaWdodC5z"
        "aGFwZVstMV0KCiAgICAgICAgbl9kZWZvcm0gPSB7ImszX3JlcGxhY2UiOiAxLCAiazVfYXVnbWVudCI6IDEsICJrNF9yZXBsYWNl"
        "X2FsbCI6IDR9W2RlZm9ybV9tb2RlXQogICAgICAgIHNlbGYuZGVmb3JtX3NjYW5zID0gbm4uTW9kdWxlTGlzdChbCiAgICAgICAg"
        "ICAgIERlZm9ybWFibGVTY2FuKGRfaW5uZXIsIGtlcm5lbF9zaXplPWtzKSBmb3IgXyBpbiByYW5nZShuX2RlZm9ybSkKICAgICAg"
        "ICBdKQoKICAgIGRlZiBfcmVpbml0X3NzbV9wYXJhbXMoc2VsZiwgS19uZXc6IGludCk6CiAgICAgICAgIiIiUmVpbml0IHhfcHJv"
        "al93ZWlnaHQsIGR0X3Byb2pzLCBBX2xvZ3MsIERzIHVudHVrIEtfbmV3LiIiIgogICAgICAgIGRfaW5uZXIgPSBzZWxmLnhfcHJv"
        "al93ZWlnaHQuc2hhcGVbLTFdCiAgICAgICAgZF9zdGF0ZSA9IHNlbGYuQV9sb2dzLnNoYXBlWy0xXQogICAgICAgIGR0X3Jhbmsg"
        "PSBzZWxmLmR0X3Byb2pzX3dlaWdodC5zaGFwZVstMV0KCiAgICAgICAgc2VsZi5LID0gS19uZXcKICAgICAgICBkZXZpY2UgPSBz"
        "ZWxmLnhfcHJval93ZWlnaHQuZGV2aWNlCgogICAgICAgIG5ld194X3Byb2ogPSBbXQogICAgICAgIGZvciBfIGluIHJhbmdlKEtf"
        "bmV3KToKICAgICAgICAgICAgbGluID0gbm4uTGluZWFyKGRfaW5uZXIsIGR0X3JhbmsgKyBkX3N0YXRlICogMiwgYmlhcz1GYWxz"
        "ZSkudG8oZGV2aWNlKQogICAgICAgICAgICBuZXdfeF9wcm9qLmFwcGVuZChsaW4ud2VpZ2h0KQogICAgICAgIHNlbGYueF9wcm9q"
        "X3dlaWdodCA9IG5uLlBhcmFtZXRlcih0b3JjaC5zdGFjayhuZXdfeF9wcm9qLCBkaW09MCkpCgogICAgICAgIHNlbGYuZHRfcHJv"
        "anNfd2VpZ2h0ID0gbm4uUGFyYW1ldGVyKAogICAgICAgICAgICB0b3JjaC5yYW5kbigoS19uZXcsIGRfaW5uZXIsIGR0X3Jhbmsp"
        "LCBkZXZpY2U9ZGV2aWNlKQogICAgICAgICkKICAgICAgICBzZWxmLmR0X3Byb2pzX2JpYXMgPSBubi5QYXJhbWV0ZXIoCiAgICAg"
        "ICAgICAgIHRvcmNoLnJhbmRuKChLX25ldywgZF9pbm5lciksIGRldmljZT1kZXZpY2UpCiAgICAgICAgKQoKICAgICAgICBzZWxm"
        "LkFfbG9ncyA9IG5uLlBhcmFtZXRlcigKICAgICAgICAgICAgdG9yY2guemVyb3MoKEtfbmV3ICogZF9pbm5lciwgZF9zdGF0ZSks"
        "IGRldmljZT1kZXZpY2UpCiAgICAgICAgKQogICAgICAgIHNlbGYuRHMgPSBubi5QYXJhbWV0ZXIodG9yY2gub25lcygoS19uZXcg"
        "KiBkX2lubmVyKSwgZGV2aWNlPWRldmljZSkpCgogICAgZGVmIF9idWlsZF94cyhzZWxmLCB4OiB0b3JjaC5UZW5zb3IpOgogICAg"
        "ICAgICIiIkJhbmd1biBpbnB1dCBzZXF1ZW5jZXMgKEIsIEssIEMsIEwpIHNlc3VhaSBkZWZvcm1fbW9kZS4iIiIKICAgICAgICBC"
        "LCBDLCBILCBXID0geC5zaGFwZQogICAgICAgIGRlZm9ybV9pbmRpY2VzID0gW10KCiAgICAgICAgaWYgc2VsZi5kZWZvcm1fbW9k"
        "ZSA9PSAiazNfcmVwbGFjZSI6CiAgICAgICAgICAgIHhfZndkID0geC5mbGF0dGVuKDIpCiAgICAgICAgICAgIHhfYndkID0gdG9y"
        "Y2guZmxpcCh4X2Z3ZCwgZGltcz1bLTFdKQogICAgICAgICAgICB4X2RlZiwgaWR4ID0gc2VsZi5kZWZvcm1fc2NhbnNbMF0oeCkK"
        "ICAgICAgICAgICAgeHMgPSB0b3JjaC5zdGFjayhbeF9md2QsIHhfYndkLCB4X2RlZl0sIGRpbT0xKQogICAgICAgICAgICBkZWZv"
        "cm1faW5kaWNlcy5hcHBlbmQoKDIsIGlkeCkpCgogICAgICAgIGVsaWYgc2VsZi5kZWZvcm1fbW9kZSA9PSAiazVfYXVnbWVudCI6"
        "CiAgICAgICAgICAgIHhzX3NzMmQgPSBjcm9zc19zY2FuX2F4aWFsKHgpCiAgICAgICAgICAgIHhfZGVmLCBpZHggPSBzZWxmLmRl"
        "Zm9ybV9zY2Fuc1swXSh4KQogICAgICAgICAgICB4cyA9IHRvcmNoLmNhdChbeHNfc3MyZCwgeF9kZWYudW5zcXVlZXplKDEpXSwg"
        "ZGltPTEpCiAgICAgICAgICAgIGRlZm9ybV9pbmRpY2VzLmFwcGVuZCgoNCwgaWR4KSkKCiAgICAgICAgZWxpZiBzZWxmLmRlZm9y"
        "bV9tb2RlID09ICJrNF9yZXBsYWNlX2FsbCI6CiAgICAgICAgICAgIHhzX2xpc3QgPSBbXQogICAgICAgICAgICBmb3IgaSBpbiBy"
        "YW5nZSg0KToKICAgICAgICAgICAgICAgIHhfZGVmLCBpZHggPSBzZWxmLmRlZm9ybV9zY2Fuc1tpXSh4KQogICAgICAgICAgICAg"
        "ICAgeHNfbGlzdC5hcHBlbmQoeF9kZWYpCiAgICAgICAgICAgICAgICBkZWZvcm1faW5kaWNlcy5hcHBlbmQoKGksIGlkeCkpCiAg"
        "ICAgICAgICAgIHhzID0gdG9yY2guc3RhY2soeHNfbGlzdCwgZGltPTEpCgogICAgICAgIHJldHVybiB4cywgZGVmb3JtX2luZGlj"
        "ZXMKCiAgICBkZWYgX21lcmdlX3lzKHNlbGYsIHlzOiB0b3JjaC5UZW5zb3IsIGRlZm9ybV9pbmRpY2VzLCBIOiBpbnQsIFc6IGlu"
        "dCk6CiAgICAgICAgIiIiSW52ZXJzZSBkYXJpIF9idWlsZF94cy4gKEIsIEssIEMsIEwpIOKGkiAoQiwgQywgTCkiIiIKICAgICAg"
        "ICBCLCBLLCBDLCBMID0geXMuc2hhcGUKCiAgICAgICAgaWYgc2VsZi5kZWZvcm1fbW9kZSA9PSAiazNfcmVwbGFjZSI6CiAgICAg"
        "ICAgICAgIHlfZndkID0geXNbOiwgMF0KICAgICAgICAgICAgeV9id2QgPSB0b3JjaC5mbGlwKHlzWzosIDFdLCBkaW1zPVstMV0p"
        "CiAgICAgICAgICAgIHlfZGVmID0gRGVmb3JtYWJsZVNjYW4ucmV2ZXJzZSh5c1s6LCAyXSwgZGVmb3JtX2luZGljZXNbMF1bMV0p"
        "CiAgICAgICAgICAgIHJldHVybiB5X2Z3ZCArIHlfYndkICsgeV9kZWYKCiAgICAgICAgZWxpZiBzZWxmLmRlZm9ybV9tb2RlID09"
        "ICJrNV9hdWdtZW50IjoKICAgICAgICAgICAgeV9zczJkID0gY3Jvc3NfbWVyZ2VfYXhpYWwoeXNbOiwgOjRdLCBILCBXKQogICAg"
        "ICAgICAgICB5X2RlZiA9IERlZm9ybWFibGVTY2FuLnJldmVyc2UoeXNbOiwgNF0sIGRlZm9ybV9pbmRpY2VzWzBdWzFdKQogICAg"
        "ICAgICAgICByZXR1cm4geV9zczJkICsgeV9kZWYKCiAgICAgICAgZWxpZiBzZWxmLmRlZm9ybV9tb2RlID09ICJrNF9yZXBsYWNl"
        "X2FsbCI6CiAgICAgICAgICAgIHlfdG90YWwgPSB0b3JjaC56ZXJvcyhCLCBDLCBMLCBkZXZpY2U9eXMuZGV2aWNlLCBkdHlwZT15"
        "cy5kdHlwZSkKICAgICAgICAgICAgZm9yIHNsb3RfaWR4LCBpZHggaW4gZGVmb3JtX2luZGljZXM6CiAgICAgICAgICAgICAgICB5"
        "X3RvdGFsID0geV90b3RhbCArIERlZm9ybWFibGVTY2FuLnJldmVyc2UoeXNbOiwgc2xvdF9pZHhdLCBpZHgpCiAgICAgICAgICAg"
        "IHJldHVybiB5X3RvdGFsCgogICAgZGVmIGZvcndhcmRfY29yZXYyKHNlbGYsIHg6IHRvcmNoLlRlbnNvciwgY2hhbm5lbF9maXJz"
        "dD1GYWxzZSwKICAgICAgICAgICAgICAgICAgICAgICAgU2VsZWN0aXZlU2Nhbj1TZWxlY3RpdmVTY2FuQ29yZSwKICAgICAgICAg"
        "ICAgICAgICAgICAgICAgY3Jvc3Nfc2VsZWN0aXZlX3NjYW49Tm9uZSwKICAgICAgICAgICAgICAgICAgICAgICAgZm9yY2VfZnAz"
        "Mj1Ob25lKToKICAgICAgICAiIiJPdmVycmlkZSBmb3J3YXJkX2NvcmV2MiB1bnR1ayBwYWthaSBkZWZvcm1hYmxlIHNjYW5uaW5n"
        "LiIiIgogICAgICAgIGZvcmNlX2ZwMzIgPSAoc2VsZi50cmFpbmluZyBhbmQgKG5vdCBzZWxmLmRpc2FibGVfZm9yY2UzMikpIGlm"
        "IGZvcmNlX2ZwMzIgaXMgTm9uZSBlbHNlIGZvcmNlX2ZwMzIKCiAgICAgICAgaWYgbm90IGNoYW5uZWxfZmlyc3Q6CiAgICAgICAg"
        "ICAgIHggPSB4LnBlcm11dGUoMCwgMywgMSwgMikuY29udGlndW91cygpCgogICAgICAgIGlmIHNlbGYuc3NtX2xvd19yYW5rOgog"
        "ICAgICAgICAgICB4ID0gc2VsZi5pbl9yYW5rKHgpCgogICAgICAgIEIsIEQsIEgsIFcgPSB4LnNoYXBlCiAgICAgICAgTCA9IEgg"
        "KiBXCiAgICAgICAgSyA9IHNlbGYuX3RhcmdldF9LCgogICAgICAgICMgTEFOR0tBSCAxOiBCdWlsZCB4cyBzZXN1YWkgZGVmb3Jt"
        "X21vZGUKICAgICAgICB4cywgZGVmb3JtX2luZGljZXMgPSBzZWxmLl9idWlsZF94cyh4KQoKICAgICAgICAjIExBTkdLQUggMjog"
        "UHJvamVjdCB1bnR1ayBTU00KICAgICAgICB4X2RibCA9IHRvcmNoLmVpbnN1bSgiYmtkbCxrY2QtPmJrY2wiLCB4cywgc2VsZi54"
        "X3Byb2pfd2VpZ2h0KQogICAgICAgIGR0cywgQnMsIENzID0gdG9yY2guc3BsaXQoeF9kYmwsIFtzZWxmLmR0X3JhbmssIHNlbGYu"
        "ZF9zdGF0ZSwgc2VsZi5kX3N0YXRlXSwgZGltPTIpCiAgICAgICAgZHRzID0gdG9yY2guZWluc3VtKCJia3JsLGtkci0+YmtkbCIs"
        "IGR0cywgc2VsZi5kdF9wcm9qc193ZWlnaHQpCgogICAgICAgIHhzX2ZsYXQgPSB4cy52aWV3KEIsIEsgKiBELCBMKQogICAgICAg"
        "IGR0c19mbGF0ID0gZHRzLmNvbnRpZ3VvdXMoKS52aWV3KEIsIEsgKiBELCBMKQogICAgICAgIEFzID0gLXRvcmNoLmV4cChzZWxm"
        "LkFfbG9ncy5mbG9hdCgpKQogICAgICAgIEJzID0gQnMuY29udGlndW91cygpCiAgICAgICAgQ3MgPSBDcy5jb250aWd1b3VzKCkK"
        "ICAgICAgICBEcyA9IHNlbGYuRHMuZmxvYXQoKQogICAgICAgIGRlbHRhX2JpYXMgPSBzZWxmLmR0X3Byb2pzX2JpYXMudmlldygt"
        "MSkuZmxvYXQoKQoKICAgICAgICBpZiBmb3JjZV9mcDMyOgogICAgICAgICAgICB4c19mbGF0ID0geHNfZmxhdC5mbG9hdCgpCiAg"
        "ICAgICAgICAgIGR0c19mbGF0ID0gZHRzX2ZsYXQuZmxvYXQoKQogICAgICAgICAgICBCcyA9IEJzLmZsb2F0KCkKICAgICAgICAg"
        "ICAgQ3MgPSBDcy5mbG9hdCgpCgogICAgICAgICMgTEFOR0tBSCAzOiBTU00KICAgICAgICB5cyA9IFNlbGVjdGl2ZVNjYW5Db3Jl"
        "LmFwcGx5KAogICAgICAgICAgICB4c19mbGF0LCBkdHNfZmxhdCwgQXMsIEJzLCBDcywgRHMsCiAgICAgICAgICAgIGRlbHRhX2Jp"
        "YXMsIFRydWUsICAjIGRlbHRhX3NvZnRwbHVzPVRydWUKICAgICAgICApLnZpZXcoQiwgSywgRCwgTCkKCiAgICAgICAgIyBMQU5H"
        "S0FIIDQ6IE1lcmdlCiAgICAgICAgeSA9IHNlbGYuX21lcmdlX3lzKHlzLCBkZWZvcm1faW5kaWNlcywgSCwgVykKICAgICAgICB5"
        "ID0geS52aWV3KEIsIEQsIEgsIFcpCgogICAgICAgICMgT3V0IG5vcm0gKyBwZXJtdXRlIGtlIChCLCBILCBXLCBEKQogICAgICAg"
        "IHkgPSB5LnBlcm11dGUoMCwgMiwgMywgMSkuY29udGlndW91cygpCiAgICAgICAgaWYgc2VsZi5vdXRfbm9ybSBpcyBub3QgTm9u"
        "ZToKICAgICAgICAgICAgeSA9IHNlbGYub3V0X25vcm0oeSkKCiAgICAgICAgaWYgc2VsZi5zc21fbG93X3Jhbms6CiAgICAgICAg"
        "ICAgIHkgPSBzZWxmLm91dF9yYW5rKHkpCgogICAgICAgIHJldHVybiB5CgoKIyA9PT09PT09PT09PT09PT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09CiMgIFRlc3QgY2VwYXQgKGphbGFua2FuIHVu"
        "dHVrIHZlcmlmaWthc2kpCiMgPT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PQoKIyA9PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PT09PT09CiMgIEJsb2NrLWxldmVsIHN1YmNsYXNzZXMg4oCUIGluaWxhaCB5YW5nIGRpZGFmdGFy"
        "a2FuIGRpIHRhc2tzLnB5ICYgZGlwYW5nZ2lsIFlBTUwKIyA9PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09"
        "PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09CgpjbGFzcyBEZWZvcm1WU1NCbG9jayhWU1NCbG9jayk6CiAgICAi"
        "IiJWU1NCbG9jayAoYmFja2JvbmUpIGRlbmdhbiBTUzJEIC0+IERlZm9ybVNTMkQuCgogICAgc3NtX3JhdGlvIGRpdHVydW5rYW4g"
        "ZGFyaSBkZWZhdWx0IDIuMCBrZSAxLjQgdW50dWsgcGVuY29jb2thbiBrYXBhc2l0YXMKICAgIHRlcmhhZGFwIEIyICh0YXJnZXQg"
        "Ky8tNSUpLiBWU1NCbG9jay5fX2luaXRfXyBtZW5lcnVza2FuIHNzbV9yYXRpbyBzZWNhcmEKICAgIGVrc3BsaXNpdCBrZSBzZWxm"
        "LlNTTV9DTEFTUyguLi4pLCBzZWhpbmdnYSBvdmVycmlkZSBoYXJ1cyB0ZXJqYWRpIGRpCiAgICBsZXZlbCBfX2luaXRfXyBpbmks"
        "IGJ1a2FuIGxld2F0IGRlZmF1bHQgZGkgZGFsYW0gcGFydGlhbCBTU01fQ0xBU1MKICAgIChkZWZhdWx0IHBhcnRpYWwgYWthbiB0"
        "ZXJ0aW1wYSBvbGVoIG5pbGFpIGVrc3BsaXNpdCBkYXJpIFZTU0Jsb2NrKS4KICAgIEhhc2lsIHZlcmlmaWthc2kgKHNjYWxlIFQs"
        "IERTRi1ZT0xPIG5jPTgpOiBCMj01Ljk4N00sIFAxPTUuOTMxTSAoLTAuOSUpLgogICAgIiIiCiAgICBTU01fQ0xBU1MgPSBwYXJ0"
        "aWFsKERlZm9ybVNTMkQsIGRlZm9ybV9tb2RlPSJrM19yZXBsYWNlIiwgZGVmb3JtX2tlcm5lbF9zaXplPTUpCgogICAgZGVmIF9f"
        "aW5pdF9fKHNlbGYsICphcmdzLCBzc21fcmF0aW89Mi4wLCAqKmt3YXJncyk6CiAgICAgICAgc3VwZXIoKS5fX2luaXRfXygqYXJn"
        "cywgc3NtX3JhdGlvPTEuNCwgKiprd2FyZ3MpCgoKY2xhc3MgRGVmb3JtWFNTQmxvY2soWFNTQmxvY2spOgogICAgIiIiWFNTQmxv"
        "Y2sgKG5lY2spIGRlbmdhbiBTUzJEIC0+IERlZm9ybVNTMkQuCgogICAgc3NtX3JhdGlvIGRpdHVydW5rYW4gZGFyaSBkZWZhdWx0"
        "IDIuMCBrZSAxLjQgdW50dWsgcGVuY29jb2thbiBrYXBhc2l0YXMKICAgIHRlcmhhZGFwIEIyICh0YXJnZXQgKy8tNSUpLiBMaWhh"
        "dCBjYXRhdGFuIGRpIERlZm9ybVZTU0Jsb2NrIGRpIGF0YXMuCiAgICAiIiIKICAgIFNTTV9DTEFTUyA9IHBhcnRpYWwoRGVmb3Jt"
        "U1MyRCwgZGVmb3JtX21vZGU9ImszX3JlcGxhY2UiLCBkZWZvcm1fa2VybmVsX3NpemU9NSkKCiAgICBkZWYgX19pbml0X18oc2Vs"
        "ZiwgKmFyZ3MsIHNzbV9yYXRpbz0yLjAsICoqa3dhcmdzKToKICAgICAgICBzdXBlcigpLl9faW5pdF9fKCphcmdzLCBzc21fcmF0"
        "aW89MS40LCAqKmt3YXJncykKCgppZiBfX25hbWVfXyA9PSAiX19tYWluX18iOgogICAgdG9yY2gubWFudWFsX3NlZWQoMCkKICAg"
        "IGRldmljZSA9ICJjdWRhIiBpZiB0b3JjaC5jdWRhLmlzX2F2YWlsYWJsZSgpIGVsc2UgImNwdSIKICAgIHByaW50KGYiRGV2aWNl"
        "OiB7ZGV2aWNlfSIpCgogICAgQiwgRCwgSCwgVyA9IDIsIDEyOCwgMTYsIDE2CgogICAgZm9yIG1vZGUgaW4gWyJrM19yZXBsYWNl"
        "IiwgIms1X2F1Z21lbnQiLCAiazRfcmVwbGFjZV9hbGwiXToKICAgICAgICBwcmludChmIlxuPT09IFRlc3Rpbmcge21vZGV9ID09"
        "PSIpCiAgICAgICAgeCA9IHRvcmNoLnJhbmRuKEIsIEQsIEgsIFcsIGRldmljZT1kZXZpY2UsIHJlcXVpcmVzX2dyYWQ9VHJ1ZSkg"
        "ICMgTkNIVwogICAgICAgIG0gPSBEZWZvcm1TUzJEKGRfbW9kZWw9RCwgZGVmb3JtX21vZGU9bW9kZSwgZGVmb3JtX3N0YWdlPTIp"
        "LnRvKGRldmljZSkKICAgICAgICBuX3BhcmFtcyA9IHN1bShwLm51bWVsKCkgZm9yIHAgaW4gbS5wYXJhbWV0ZXJzKCkpCiAgICAg"
        "ICAgeSA9IG0oeCkKICAgICAgICBsb3NzID0geS5mbG9hdCgpLnN1bSgpCiAgICAgICAgbG9zcy5iYWNrd2FyZCgpCiAgICAgICAg"
        "cHJpbnQoZiIgIElucHV0ICA6IHt0dXBsZSh4LnNoYXBlKX0iKQogICAgICAgIHByaW50KGYiICBPdXRwdXQgOiB7dHVwbGUoeS5z"
        "aGFwZSl9IikKICAgICAgICBwcmludChmIiAgUGFyYW1zIDoge25fcGFyYW1zLzFlNjouM2Z9TSIpCiAgICAgICAgcHJpbnQoZiIg"
        "IEdyYWQgICA6IHsnT0snIGlmIHguZ3JhZCBpcyBub3QgTm9uZSBlbHNlICdGQUlMJ30iKQogICAgICAgIHguZ3JhZCA9IE5vbmUK"
    ).decode("utf-8")
    return (DEFORM_SS2D_SRC,)


@app.cell
def lingkungan(DATA_DIR, RESULT_ROOT, WORK, WORKERS, mo, mu, os):
    ENV0 = mu.env_report([WORK, DATA_DIR, RESULT_ROOT])
    _gpu = ENV0.get("gpu") or {}
    _warn = []
    if not _gpu:
        _warn.append("GPU tidak terdeteksi (nvidia-smi). Nyalakan GPU lewat tombol spesifikasi notebook di header, lalu restart kernel.")
    elif "RTX PRO 6000" not in _gpu.get("name", ""):
        _warn.append(f"GPU = {_gpu.get('name')} (bukan RTX PRO 6000): tetap jalan, dicatat di summary. Jangkar B2 harus di GPU yang sama.")
    if not ENV0["cxx"] or not ENV0["python_h"]:
        _warn.append("g++ atau Python.h tidak ada: kernel selective_scan tidak bisa dibangun di sini. " + mu.WHEEL_HINT)
    if (os.cpu_count() or 1) < WORKERS:
        _warn.append(f"os.cpu_count() = {os.cpu_count()} < {WORKERS}: patch 7.1 akan dipasang agar Ultralytics tetap memakai {WORKERS} worker.")
    if ENV0["cpu_efektif"] < WORKERS:
        _warn.append(f"CPU efektif {ENV0['cpu_efektif']} < {WORKERS} worker: aliran data tetap sama dgn Colab, hanya pemuatan data lebih lambat.")
    mo.vstack([mo.md("### Lingkungan sesi ini"), mo.ui.table([{"butir": k, "nilai": str(v)} for k, v in ENV0.items()], selection=None)]
              + [mo.callout(mo.md(w), kind="warn") for w in _warn])
    return (ENV0,)


@app.cell(hide_code=True)
def ket_drive(mo):
    mo.md(r"""
    ## 3. Google Drive: login dengan salin-tempel kode

    Hasil dicerminkan ke **My Drive/demamba-yolowd/molab_paper2/** (`output/<run>`, `analysis`, `kirim`).
    Cara login (sekali per sesi): buka tautan yang muncul di keluaran sel, pilih akun, izinkan akses Drive, salin kode, tempel di kotak
    isian, Enter. Tanpa Drive (kotak dikosongkan lalu Enter): notebook tetap jalan, hasil hanya ada di sesi ini.
    `last.pt` & `best.pt` disalin saat epoch 1, lalu paling lama tiap 15 menit, lalu di akhir. Bila Drive tersambung tetapi tidak bisa
    dicek saat latih dimulai, latih berhenti agar salinan di Drive tidak tertimpa run baru.
    """)
    return


@app.cell
def drive(ANALYS, mo, mu):
    DRIVE_DIR = "demamba-yolowd/molab_paper2"         # terpisah dari run DSF molab dan run Colab
    DRIVE_SYNC_MENIT = 15
    DRIVE, fs = None, None
    _ok, _why = mu.drive_pkgs()
    if _ok:
        from gdrive_fsspec import GoogleDriveFileSystem
        try:
            fs = GoogleDriveFileSystem(use_listings_cache=False, skip_instance_cache=True, auth_kwargs={"use_local_webserver": False})
            mo.output.clear_console()
            fs.files.list(q="'root' in parents and trashed = false", pageSize=1, fields="files(id)").execute()
            DRIVE = mu.DriveMirror(fs.files, DRIVE_DIR)
        except Exception as _e:
            mo.output.clear_console()
            DRIVE, fs, _why = None, None, f"{type(_e).__name__}: {str(_e)[:300]}"
    _ket = []
    if DRIVE is not None:
        for _csv in ("per_class_results_gridfix_molab.csv", "per_class_results_gridfix_molab_probe.csv",
                     "per_class_results_gridfix_molab_e9.csv", "per_class_results_gridfix_molab_d1.csv",
                     "status_latih_gridfix_molab.csv"):
            if not (ANALYS / _csv).exists() and DRIVE.get_file(f"analysis/{_csv}", ANALYS / _csv):
                _ket.append(f"`{_csv}`")
    mo.callout(mo.md(f"**Google Drive tersambung**: hasil dicerminkan ke `My Drive/{DRIVE_DIR}/`"
                     + (f" · dipulihkan dari Drive: {', '.join(_ket)}" if _ket else "")) if DRIVE is not None else
               mo.md(f"**Google Drive TIDAK tersambung** ({_why}). Notebook tetap jalan, tetapi hasil hanya ada di sesi ini."),
               kind="success" if DRIVE is not None else "warn")
    return DRIVE, DRIVE_DIR, DRIVE_SYNC_MENIT


@app.cell(hide_code=True)
def ket_torch(mo):
    mo.md(r"""
    ## 4. Pin torch 2.11.0+cu128

    Memasang torch & torchvision versi run Colab bila belum sesuai (bila diminta restart kernel: restart, lalu jalankan ulang).
    Sel cek memastikan GPU terlihat, TF32 dimatikan, dan torch memuat kernel utk arsitektur GPU ini (sm_120 utk RTX PRO 6000).
    """)
    return


@app.cell
def pasang_torch(ENV0, TORCH_INDEX, TORCH_PIN, TV_PIN, mo, mu):
    assert ENV0.get("gpu"), "GPU mati -> nyalakan GPU (RTX PRO 6000) lewat tombol spesifikasi notebook, lalu restart kernel"
    TORCH_STATUS = mu.ensure_torch(TORCH_PIN, TV_PIN, TORCH_INDEX)
    mo.md(f"torch: **{TORCH_STATUS}** ({mu.dist_version('torch')}, torchvision {mu.dist_version('torchvision')})")
    return (TORCH_STATUS,)


@app.cell
def torch_cek(TORCH_PIN, TORCH_STATUS, mo):
    assert TORCH_STATUS in ("sudah sesuai", "dipasang"), TORCH_STATUS
    import torch
    assert torch.__version__ == TORCH_PIN, f"torch {torch.__version__} != {TORCH_PIN} -> restart kernel lalu jalankan ulang"
    assert torch.cuda.is_available(), "torch tidak melihat GPU"
    torch.backends.cuda.matmul.allow_tf32 = False      # konvensi semua run proyek
    torch.backends.cudnn.allow_tf32 = False
    GPU_NAME, GPU_CAP = torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
    assert f"{GPU_CAP[0]}.{GPU_CAP[1]}" in torch.cuda.get_arch_list() or f"sm_{GPU_CAP[0]}{GPU_CAP[1]}" in torch.cuda.get_arch_list(), \
        f"torch {torch.__version__} tidak memuat kernel utk sm_{GPU_CAP[0]}{GPU_CAP[1]}: {torch.cuda.get_arch_list()}"
    mo.md(f"GPU **{GPU_NAME}** (sm_{GPU_CAP[0]}{GPU_CAP[1]}) · torch {torch.__version__} · CUDA {torch.version.cuda} · TF32 mati")
    return GPU_CAP, GPU_NAME, torch


@app.cell(hide_code=True)
def ket_data(mo):
    mo.md(r"""
    ## 5. Dataset steel-pipe (split resmi train2021/val2021)

    Zip rilis 1.0 penulis (Yang dkk. 2021, ±810 MB) diunduh dari GitHub tanpa kredensial; hanya folder `yolo/` yang diekstrak.
    Tripwire = Sel 2 Fase 13 (2726/682 citra; 6783 objek, 1381 di val). **Sidik isi** (sha256 atas daftar terurut nama berkas +
    sha256 isi citra & label) dicatat agar salinan ini bisa dibandingkan dgn salinan Kaggle yang dipakai Colab.
    """)
    return


@app.cell
def data(DATA_DIR, DATA_URL, DATA_ZIP_BYTES, mo, mu, pp):
    _zip = mu.download(DATA_URL, DATA_DIR / "steel-tube-dataset-all.zip", expected_size=DATA_ZIP_BYTES)
    STEEL_BASE = DATA_DIR / "steel-tube-dataset-all" / "yolo"
    if not (STEEL_BASE / "images" / "val2021").is_dir():
        mu.extract_prefix(_zip, "steel-tube-dataset-all/yolo/", DATA_DIR)
    _trip = mu.steel_tripwire(STEEL_BASE)              # juga menghapus *.cache label lama
    _fp, _nf = pp.dataset_fingerprint(STEEL_BASE)
    DATA_INFO = dict(url=DATA_URL, zip_sha256=mu.sha256_file(_zip), tripwire=_trip, sidik_isi=_fp, berkas=_nf)
    mo.md("Tripwire dataset steel-pipe **COCOK**: " + " · ".join(_trip) + f" · sha256 zip `{DATA_INFO['zip_sha256'][:16]}…`"
          + f" · sidik isi `{_fp[:16]}…` ({_nf} berkas)")
    return DATA_INFO, STEEL_BASE


@app.cell(hide_code=True)
def ket_repo(mo):
    mo.md(r"""
    ## 6. Mamba-YOLO + `deform_ss2d.py` grid-fix + patch Fase 13 + YAML

    Repo dipin di commit `51f7be9`. `deform_ss2d.py` ditulis ke `ultralytics/nn/modules/` dan dicek sha256-nya (harus grid-fix).
    Patch = Sel 4b Fase 13 (+ 7.1 hanya bila `os.cpu_count()` < 8). sha256 kedelapan YAML model harus sama dgn `code/configs`
    rilis GitHub Paper 2.
    """)
    return


@app.cell
def repo(DEFORM_SS2D_SRC, MAMBA_YOLO_COMMIT, MAMBA_YOLO_GIT, REPO, STEEL_BASE, WORKERS, YAML_SHA_RILIS, mo, mu, pp):
    REPO_COMMIT, REPO_VIA = mu.fetch_repo(MAMBA_YOLO_GIT, MAMBA_YOLO_COMMIT, REPO)
    assert REPO_COMMIT == MAMBA_YOLO_COMMIT
    PATCH_LOG, STEEL_YAML, YAML_SHA = pp.patch_paper2(REPO, DEFORM_SS2D_SRC, STEEL_BASE, workers=WORKERS)
    _beda = {k: (v or "")[:12] for k, v in ((k, YAML_SHA.get(k)) for k in YAML_SHA_RILIS) if YAML_SHA_RILIS[k] != v}
    assert not _beda, f"YAML model berbeda dari rilis GitHub Paper 2: {_beda}"   # YAML D1 (baru, tidak ada di rilis): dicek pre-flight
    DEFORM_SHA256 = pp.GRIDFIX_SHA256
    mo.md(f"Mamba-YOLO @ `{REPO_COMMIT[:12]}` (via {REPO_VIA}) · deform_ss2d.py **grid-fix** (`{DEFORM_SHA256[:16]}…`) · "
          f"8 YAML = rilis · patch: " + "; ".join(PATCH_LOG) + f" · data `{STEEL_YAML}`")
    return DEFORM_SHA256, PATCH_LOG, REPO_COMMIT, REPO_VIA, STEEL_YAML, YAML_SHA


@app.cell
def dependensi(MAMBA_YOLO_COMMIT, REPO, REPO_COMMIT, TORCH_PIN, mo, mu, torch):
    assert REPO_COMMIT == MAMBA_YOLO_COMMIT and torch.__version__ == TORCH_PIN
    for _mod, _pkg in (("seaborn", "seaborn"), ("timm", "timm"), ("einops", "einops"), ("thop", "ultralytics-thop"),
                       ("cpuinfo", "py-cpuinfo"), ("psutil", "psutil"), ("pandas", "pandas"), ("scipy", "scipy"),
                       ("yaml", "pyyaml"), ("matplotlib", "matplotlib"), ("PIL", "pillow"), ("requests", "requests"),
                       ("tqdm", "tqdm")):
        if not mu.import_ok(f"import {_mod}")[0]:
            mu.pip_install([_pkg])
    if not mu.import_ok("import cv2")[0]:
        mu.pip_install(["opencv-python-headless"])
    try:
        mu.pip_install(["--no-deps", "-e", str(REPO)])
        _e_note = "terpasang -e"
    except Exception as _e:
        _e_note = f"pip -e gagal (tidak fatal, impor lewat sys.path): {str(_e).splitlines()[0][:200]}"
    DEPS_OK = all(mu.import_ok(f"import {_m}")[0] for _m in ("cv2", "seaborn", "timm", "einops", "pandas", "yaml", "PIL", "psutil"))
    assert mu.dist_version("torch") == TORCH_PIN, f"instalasi dependensi mengubah torch -> {mu.dist_version('torch')}"
    assert DEPS_OK, "dependensi ultralytics belum lengkap"
    mo.md(f"Dependensi ultralytics siap · repo: {_e_note}")
    return (DEPS_OK,)


@app.cell(hide_code=True)
def ket_kernel(mo):
    mo.md(r"""
    ## 7. Kernel `selective_scan` (CUDA)

    Semua model di notebook ini (termasuk B2) membutuhkan kernel asli. Urutan: (a) sudah terpasang; (b) wheel yang diunggah ke
    sidebar atau hasil build sesi ini; (c) build dgn nvcc sistem 12.x ≥ 12.8, lalu toolchain nvcc 12.8 resmi kanal conda NVIDIA.
    Tiap kernel diuji fungsional sebelum dipakai. Bila semua gagal: latih tidak dimulai; kirim `kernel_galat.txt` ke Claude.
    Wheel hasil build bisa diunduh di bagian paling bawah lalu diunggah ke sidebar (atau `molab_kernel_cadangan_sm120.zip` dari
    notebook DSF) agar sesi berikutnya tidak membangun ulang.
    """)
    return


@app.cell
def kernel(
    CUDA_TOOLCHAIN,
    DEPS_OK,
    ENV0,
    GPU_CAP,
    KIRIM,
    MAMBA_YOLO_COMMIT,
    NB_DIR,
    Path,
    REPO,
    REPO_COMMIT,
    RESULT_ROOT,
    WORK,
    json,
    mo,
    mu,
    shutil,
    sys,
    torch,
):
    assert DEPS_OK and REPO_COMMIT == MAMBA_YOLO_COMMIT
    KERNEL = dict(sumber=None, galat=[])
    _import = lambda: mu.import_ok("import torch, selective_scan_cuda_core; assert not getattr(selective_scan_cuda_core, 'IS_STUB', False)")[0]
    if _import():
        _ok, _msg = mu.kernel_selftest()
        if _ok:
            KERNEL.update(sumber="sudah terpasang", uji=_msg)
        else:
            KERNEL["galat"].append(f"terpasang tapi uji gagal: {_msg}")
    if KERNEL["sumber"] is None:
        _whls = mu.find_kernel_wheels([NB_DIR, Path.cwd(), Path.home(), RESULT_ROOT / "kernel"],
                                      f"cp{sys.version_info.major}{sys.version_info.minor}", WORK / "kernel_unggahan")
        for _w in _whls:
            try:
                mu.pip_install(["--force-reinstall", "--no-deps", str(_w)])
                _ok, _msg = mu.kernel_selftest() if _import() else (False, "impor gagal")
            except Exception as _e:
                _ok, _msg = False, str(_e)[:1500]
            if _ok:
                KERNEL.update(sumber=f"wheel {_w.name}", uji=_msg)
                break
            KERNEL["galat"].append(f"{_w.name}: {_msg}")
    if KERNEL["sumber"] is None:
        _nv = mu.pick_nvcc(mu.nvcc_all(), CUDA_TOOLCHAIN)
        for _src in (["sistem"] if _nv is not None else []) + ["conda"]:
            try:
                _tc = _nv if _src == "sistem" else mu.conda_cuda_toolchain(CUDA_TOOLCHAIN, WORK / "cuda_toolchain", WORK / "conda_pkgs")
                _w = mu.build_ss_wheel(REPO, WORK, _tc, GPU_CAP)
                mu.pip_install(["--force-reinstall", "--no-deps", str(_w)])
                _ok, _msg = mu.kernel_selftest() if _import() else (False, "impor gagal setelah build")
                assert _ok, _msg
                (RESULT_ROOT / "kernel").mkdir(exist_ok=True)
                shutil.copy(_w, RESULT_ROOT / "kernel" / _w.name)
                KERNEL.update(sumber=f"build ({_tc.get('sumber', 'nvcc sistem')} {_tc['version']}, sm_{GPU_CAP[0]}{GPU_CAP[1]})",
                              uji=_msg, wheel=str(RESULT_ROOT / "kernel" / _w.name))
                break
            except Exception as _e:
                KERNEL["galat"].append(f"build ({_src}): {str(_e)[:4000]}")
    _items = [mo.md(f"Kernel selective_scan: **{KERNEL['sumber'] or 'TIDAK ADA'}** · uji fungsional: {KERNEL.get('uji', '-')}")]
    if KERNEL["galat"]:
        _log = KIRIM / "kernel_galat.txt"
        _log.write_text(json.dumps(dict(ENV0, gpu_cap=f"sm_{GPU_CAP[0]}{GPU_CAP[1]}", torch=torch.__version__), default=str, indent=1)
                        + "\n\n" + "\n\n".join(KERNEL["galat"]))
        _items += [mo.md("Catatan percobaan (" + str(len(KERNEL["galat"])) + "):\n\n" + "\n\n".join(f"```\n{_g[:3000]}\n```" for _g in KERNEL["galat"])),
                   mo.download(data=_log.read_bytes(), filename=_log.name, label="Unduh kernel_galat.txt (kirim ke Claude)")]
    mo.callout(mo.vstack(_items), kind="danger" if KERNEL["sumber"] is None else "success")
    return (KERNEL,)


@app.cell(hide_code=True)
def ket_impor(mo):
    mo.md(r"""
    ## 8. Impor Ultralytics

    Ultralytics 8.2.29 diimpor dari repo yang dipatch (sumber & versi dicek), integrasi luar (wandb, comet, dll.) dimatikan.
    """)
    return


@app.cell
def impor_ultralytics(GPU_CAP, GPU_NAME, KERNEL, REPO, REPO_COMMIT, REPO_VIA, WORKERS, importlib, mo, sys, torch):
    mo.stop(KERNEL["sumber"] is None, mo.callout(mo.md("Kernel `selective_scan` tidak tersedia: semua model notebook ini membutuhkannya. "
                                                       "Kirim `kernel_galat.txt` (sel kernel) ke Claude."), kind="danger"))
    for _k in [x for x in list(sys.modules) if x.startswith("ultralytics")]:
        del sys.modules[_k]
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    importlib.invalidate_caches()
    import ultralytics
    assert ultralytics.__file__.startswith(str(REPO)), f"ultralytics salah sumber: {ultralytics.__file__}"
    assert ultralytics.__version__ == "8.2.29", ultralytics.__version__
    from ultralytics import settings, YOLO
    settings.update({k: False for k in ("clearml", "comet", "dvc", "hub", "mlflow", "neptune", "raytune", "tensorboard", "wandb", "sync")})
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.nn.modules.deform_ss2d import DeformSS2D, ConvOffset, DeformableScan
    from ultralytics.nn.modules.mamba_yolo import VSSBlock, XSSBlock, SS2D
    from run_utils import make_monitor, TimeStop, collapse_check, val_flags, fit_info, verify_gridfix
    assert getattr(VSSBlock, "SSM_CLASS", None) is SS2D and getattr(XSSBlock, "SSM_CLASS", None) is SS2D, "SSM_CLASS harus SS2D (B2)"
    ENV = dict(platform="molab", repo_commit=REPO_COMMIT, repo_via=REPO_VIA, torch=torch.__version__, cuda=torch.version.cuda,
               gpu=GPU_NAME, gpu_cap=f"sm_{GPU_CAP[0]}{GPU_CAP[1]}", kernel=KERNEL["sumber"], kernel_uji=KERNEL.get("uji"),
               python=sys.version.split()[0], ultralytics=ultralytics.__version__, workers=WORKERS,
               tf32=(torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))
    mo.md(f"ultralytics {ultralytics.__version__} dari repo yang dipatch · kernel: **{KERNEL['sumber']}**")
    return (
        ConvOffset,
        DeformSS2D,
        DeformableScan,
        DetectionModel,
        ENV,
        TimeStop,
        YOLO,
        collapse_check,
        fit_info,
        make_monitor,
        val_flags,
        verify_gridfix,
    )


@app.cell
def bantu_d1(torch):
    # D1 (d1-kontrol-ablasi-protokol.md): uji perilaku blok varian, callback warm-up offset E4, pemantau offset spasial.
    def verify_d1(model, spec, DeformSS2D, DeformableScan, resmi_src=None):
        """Atribut semua blok = D1_SPEC; lalu uji perilaku pada salinan scan pertama dgn bobot offset ACAK (fp32, CPU), dibandingkan
        dgn implementasi ulang independen (kunci, center, clamp, batas spasial px) + offset_frozen = identitas raster.
        D3 G1 (mode k3_official): dibandingkan dgn modul DefMamba RESMI dari teks verbatim (forward & backward harus sama bitwise)."""
        import copy as _cp
        import torch.nn.functional as _F
        if spec["mode"] == "k3_official":
            import types as _ty
            import einops as _ein
            scans = [m for m in model.modules() if isinstance(m, DeformableScan)]
            d2 = [m for m in model.modules() if isinstance(m, DeformSS2D)]
            assert len(scans) == 10 and len(d2) == 10, f"G1: {len(scans)} scan / {len(d2)} DeformSS2D (harus 10)"
            assert all(getattr(m, "official", False) for m in scans), "G1: ada scan yg bukan DeformableScanG1"
            assert all(m.deform_mode == "k3_official" for m in d2), "G1: mode harus k3_official"
            _ks = [int(m.ksize_g1) for m in scans]
            assert _ks == [9, 7, 5, 5, 5, 3, 5, 7, 5, 3], f"G1: ksize per blok {_ks} (resmi: stride 4/8/16/32 -> 9/7/5/3)"
            assert all(m.conv_offset.out.bias is None and tuple(m.rpe_table.shape[1:]) == (7, 7) for m in scans), "G1: keluaran/rpe"
            assert resmi_src is not None, "G1: teks modul resmi tidak diberikan"
            R = _ty.ModuleType("defmamba_resmi")
            R.__dict__.update(torch=torch, nn=torch.nn, F=_F, einops=_ein, trunc_normal_=torch.nn.init.trunc_normal_)
            exec(compile(resmi_src, "defmamba_resmi_utils.py", "exec"), R.__dict__)
            s = _cp.deepcopy(scans[0]).float().cpu().train()
            g = torch.Generator().manual_seed(0)
            with torch.no_grad():
                s.conv_offset.out.weight.copy_(torch.randn(tuple(s.conv_offset.out.weight.shape), generator=g) * 2.0)
                s.rpe_table.copy_(torch.randn(tuple(s.rpe_table.shape), generator=g))
            C = s.conv_offset.out.weight.shape[1]
            o = R.DeformableLayer(index=0, embed_dim=C)          # index 0 -> ksize 9 = blok 0
            o.load_state_dict({k.replace("conv_offset.out.", "conv_offset.conv2."): v for k, v in s.state_dict().items()}, strict=True)
            x1 = torch.randn((2, C, 6, 9), generator=g).requires_grad_(True)
            x2 = x1.detach().clone().requires_grad_(True)
            y1, i1 = s(x1)
            y2, i2 = o(x2)
            go = torch.randn(tuple(y1.shape), generator=g)
            (y1 * go).sum().backward()
            (y2 * go).sum().backward()
            po = dict(o.named_parameters())
            ok_f = bool(torch.equal(i1, i2)) and bool(torch.equal(y1, y2))
            ok_b = bool(torch.equal(x1.grad, x2.grad)) and all(
                torch.equal(p.grad, po[n.replace("conv_offset.out.", "conv_offset.conv2.")].grad) for n, p in s.named_parameters())
            moved = float((i1 != torch.arange(54)).float().mean())
            assert ok_f and ok_b, f"G1: beda dgn modul resmi (forward {ok_f}, backward {ok_b})"
            assert moved > 0.5, f"G1: uji acak tidak menggeser urutan ({moved:.3f})"
            return dict(mode="k3_official", ksize=_ks, uji_resmi=dict(forward_sama=ok_f, backward_sama=ok_b, bergeser=round(moved, 3)),
                        keluaran_offset=dict(bias=False, init="default",
                                             maks_w=round(max(float(m.conv_offset.out.weight.detach().abs().max()) for m in scans), 6)),
                        rpe_sd=round(float(torch.stack([m.rpe_table.detach().float().std() for m in scans]).mean()), 5))
        want = dict(lock_spatial=False, lock_path=False, spatial_px=0.5, center_path=False, clamp_path=None, offset_lr_ratio=None,
                    offset_warmup_epochs=0, offset_frozen=False, offset_out_bias=True, offset_out_init="zero")
        want.update(spec["scan"])
        scans = [m for m in model.modules() if isinstance(m, DeformableScan)]
        d2 = [m for m in model.modules() if isinstance(m, DeformSS2D)]
        assert len(scans) == 10 and len(d2) == 10, f"D1: {len(scans)} scan / {len(d2)} DeformSS2D (harus 10)"
        for m in scans:
            for a, v in want.items():
                assert getattr(m, a) == v, f"D1: atribut {a} = {getattr(m, a)!r}, harus {v!r}"
        assert all(m.deform_mode == spec["mode"] for m in d2), f"D1: mode harus {spec['mode']}"
        # D2 (patch D-7): lapisan keluaran offset model yg baru dibangun: bias ada/tidak, init nol vs bawaan PyTorch
        import math as _m
        for m in scans:
            _o = m.conv_offset.out
            assert (_o.bias is not None) == want["offset_out_bias"], f"D1: bias keluaran offset ada={_o.bias is not None}"
            _wmax = float(_o.weight.detach().abs().max())
            if want["offset_out_init"] == "zero":
                assert _wmax == 0.0 and (_o.bias is None or float(_o.bias.detach().abs().max()) == 0.0), "D1: keluaran offset tidak nol"
            else:
                assert 0.5 / _m.sqrt(_o.in_channels) < _wmax <= 1.0 / _m.sqrt(_o.in_channels) + 1e-6, f"D1: init bawaan? maks|w| {_wmax}"
        out_init = dict(bias=want["offset_out_bias"], init=want["offset_out_init"],
                        maks_w=round(max(float(m.conv_offset.out.weight.detach().abs().max()) for m in scans), 6))
        s = _cp.deepcopy(scans[0]).float().cpu().train()
        g = torch.Generator().manual_seed(0)
        with torch.no_grad():
            s.conv_offset.out.weight.copy_(torch.randn(s.conv_offset.out.weight.shape, generator=g) * 2.0)
            if s.conv_offset.out.bias is not None:
                s.conv_offset.out.bias.copy_(torch.randn(3, generator=g) * 2.0)
        H, W = 6, 9
        x = torch.randn(2, s.conv_offset.out.weight.shape[1], H, W, generator=g)
        with torch.no_grad():
            y, idx = s(x)
            off = s.conv_offset(x)
            sp, pa = off[:, :2], off[:, 2:3]
            sp = torch.zeros_like(sp) if want["lock_spatial"] else sp
            if want["lock_path"]:
                pa = torch.zeros_like(pa)
            else:
                pa = pa - pa.mean(dim=(2, 3), keepdim=True) if want["center_path"] else pa
                pa = pa.clamp(-want["clamp_path"], want["clamp_path"]) if want["clamp_path"] is not None else pa
            ry, rx = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
            k = 2.0 * want["spatial_px"]
            gy = ry + sp[:, 0].tanh() * k / (H - 1)
            gx = rx + sp[:, 1].tanh() * k / (W - 1)
            samp = _F.grid_sample(x, torch.stack([gx, gy], -1), mode="bilinear", align_corners=True).flatten(2)
            e_idx = torch.argsort(pa.tanh().flatten(1) + torch.linspace(-1, 1, H * W)[None], dim=-1)
            e_y = torch.gather(samp, 2, e_idx.unsqueeze(1).expand(-1, samp.shape[1], -1))
            ar = torch.arange(H * W)
            ok_idx, ok_val = bool(torch.equal(idx, e_idx)), bool(torch.allclose(y, e_y, atol=1e-5))
            moved = float((idx != ar).float().mean())
            maxpx = 0.0 if want["lock_spatial"] else float(sp.tanh().abs().max()) * want["spatial_px"]
            s.offset_frozen = True
            yf, idf = s(x)
            ok_frz = bool(torch.equal(idf, ar.expand(2, -1))) and bool(torch.allclose(yf, x.flatten(2), atol=1e-5))
        assert ok_idx and ok_val, f"D1: perilaku scan != implementasi ulang (indeks {ok_idx}, nilai {ok_val})"
        assert ok_frz, "D1: offset_frozen tidak memberi identitas raster"
        assert (moved == 0.0) == want["lock_path"], f"D1: proporsi token bergeser {moved:.3f} tidak sesuai lock_path {want['lock_path']}"
        assert maxpx <= want["spatial_px"] + 1e-6 and (want["lock_spatial"] or maxpx > 0.5 * want["spatial_px"]), f"D1: px maks {maxpx}"
        return dict(atribut=want, mode=spec["mode"], keluaran_offset=out_init, uji_bobot_acak=dict(indeks=ok_idx, nilai=ok_val, frozen_identitas=ok_frz,
                    bergeser=round(moved, 3), spasial_px_maks=round(maxpx, 3)))

    def make_offset_warmup(DeformableScan):
        """on_train_epoch_start: offset dibekukan di nol (offset_frozen) selama epoch < offset_warmup_epochs, di model & EMA (D6-5)."""
        def on_train_epoch_start(trainer):
            ms = [trainer.model] + ([trainer.ema.ema] if getattr(trainer, "ema", None) is not None else [])
            n, frz = 0, None
            for mdl in ms:
                for m in mdl.modules():
                    if isinstance(m, DeformableScan) and getattr(m, "offset_warmup_epochs", 0) > 0:
                        m.offset_frozen = trainer.epoch < m.offset_warmup_epochs
                        n, frz = n + 1, m.offset_frozen
            if n:
                print(f"   warm-up offset ep {trainer.epoch + 1}: {'BEKU (offset = 0)' if frz else 'aktif'} ({n} scan model+EMA)", flush=True)
        return on_train_epoch_start

    def make_spatial_monitor(csv_path, DeformableScan):
        """on_fit_epoch_end: offset spasial efektif (px, setelah kunci/beku) per blok pd citra val pertama, EMA fp32 -> monitor_d1.csv."""
        import csv as _csvm
        from pathlib import Path as _P
        st = {"ep": None, "probe": None}
        csv_path = _P(csv_path)

        def on_fit_epoch_end(trainer):
            ep = trainer.epoch + 1
            if st["ep"] == ep:                         # final_eval memanggil lagi (epoch sama) -> lewati
                return
            st["ep"] = ep
            if st["probe"] is None:
                st["probe"] = (trainer.test_loader.dataset[0]["img"][None].float() / 255).cpu()
            ema = trainer.ema.ema
            scans = [m for m in ema.modules() if isinstance(m, DeformableScan)]
            outs, hooks = [], [s.conv_offset.register_forward_hook(lambda mm, i, o: outs.append(o[:, :2].detach().float())) for s in scans]
            try:
                with torch.no_grad():
                    p = next(ema.parameters())
                    ema.float().eval()(st["probe"].to(p.device, torch.float32))
            finally:
                for h in hooks:
                    h.remove()
            row = {"epoch": ep, "offset_frozen": int(any(getattr(s, "offset_frozen", False) for s in scans))}
            for j, (s, o) in enumerate(zip(scans, outs)):
                eff = 0.0 if (getattr(s, "lock_spatial", False) or getattr(s, "offset_frozen", False)) else 1.0
                px = o.tanh().abs() * getattr(s, "spatial_px", 0.5) * eff
                row[f"def{j}_spat_px_mean"], row[f"def{j}_spat_px_max"] = float(px.mean()), float(px.max())
            new = not csv_path.exists()
            with csv_path.open("a", newline="") as f:
                w = _csvm.DictWriter(f, fieldnames=list(row.keys()))
                if new:
                    w.writeheader()
                w.writerow(row)
        return on_fit_epoch_end
    return make_offset_warmup, make_spatial_monitor, verify_d1


@app.cell(hide_code=True)
def ket_preflight(mo):
    mo.md(r"""
    ## 9. Pre-flight

    = Sel 5 Fase 13: jumlah params **persis** target, jumlah DeformSS2D, ConvOffset tanpa proj (hanya P1-NoProj), regresi P1
    (5,930,869). Ditambah: uji perilaku grid-fix di GPU (offset nol = salinan persis urutan raster), dan perkiraan RAM utk cache
    dgn 8 worker (bila tidak cukup, latih tidak dimulai; pilihan `CACHE_RAM = False` di sel 1b, dicatat sebagai beda protokol).
    Bila semuanya benar, sel latih langsung berjalan. **Jangan menjalankan ulang sel mana pun di atas sel latih selama latih berjalan.**
    """)
    return


@app.cell
def preflight(
    CACHE_RAM,
    CONFIG_YAML,
    ConvOffset,
    DeformSS2D,
    DeformableScan,
    DetectionModel,
    EXPECTED_NDEF,
    EXPECTED_PARAMS,
    MODEL,
    REPO,
    RUN_NAME,
    STEEL_BASE,
    WORKERS,
    mo,
    os,
    pp,
    torch,
    verify_d1,
    verify_gridfix,
):
    import torch.nn as _nn

    def _count(yaml_name):
        _m = DetectionModel(str(REPO / "ultralytics/cfg/models/mamba-yolo" / yaml_name), ch=3, nc=8, verbose=False)
        _r = (sum(x.numel() for x in _m.parameters()), sum(1 for x in _m.modules() if isinstance(x, DeformSS2D)),
              sum(1 for x in _m.modules() if isinstance(x, ConvOffset) and isinstance(x.proj, _nn.Identity)),
              sum(1 for x in _m.modules() if isinstance(x, ConvOffset)))
        del _m
        return _r

    _np_, _nd, _nnp, _nco = _count(CONFIG_YAML)
    assert _np_ == EXPECTED_PARAMS, f"Params {_np_:,} != {EXPECTED_PARAMS:,}. STOP."
    assert _nd == EXPECTED_NDEF, f"Jumlah DeformSS2D {_nd} != {EXPECTED_NDEF}. STOP."
    if MODEL in ("P1-NoProj", "E3"):
        assert _nnp == _nco == 10, f"{MODEL} harus 10/10 ConvOffset tanpa proj, dapat {_nnp}/{_nco}"
    else:
        assert _nnp == 0, f"{MODEL} tidak boleh punya ConvOffset tanpa proj ({_nnp})"
    _p1 = _count("DeMamba-YOLO-T.yaml")
    assert _p1 == (5_930_869, 10, 0, 10), f"REGRESI P1 GAGAL: {_p1}"
    GRIDFIX_UJI = verify_gridfix(DeformableScan, device="cuda" if torch.cuda.is_available() else "cpu")
    D1_UJI = None
    if pp.MODEL_CONFIG[MODEL].get("d1"):              # D1: atribut tiap blok = D6-2/D6-5 + uji perilaku kunci/batas (bobot offset acak)
        _m = DetectionModel(str(REPO / "ultralytics/cfg/models/mamba-yolo" / CONFIG_YAML), ch=3, nc=8, verbose=False)
        D1_UJI = verify_d1(_m, pp.D1_SPEC[MODEL], DeformSS2D, DeformableScan, resmi_src=pp.OFFICIAL_DEFMAMBA_SRC)
        del _m
    torch.cuda.empty_cache() if torch.cuda.is_available() else None

    import multiprocessing as _mp
    import psutil as _ps
    _start = _mp.get_start_method(allow_none=True) or _mp.get_context().get_start_method()
    _ncpu = os.cpu_count() or 1
    _nw_tr = min(max(_ncpu, WORKERS), WORKERS)                 # dgn patch 7.1 bila CPU < 8
    _nw_va = min(max(_ncpu, WORKERS), 2 * WORKERS)              # loader val Ultralytics: workers x 2
    _btr, _ntr = pp.cache_bytes(STEEL_BASE, "train2021")
    _bva, _nva = pp.cache_bytes(STEEL_BASE, "val2021")
    _salin = _start != "fork"                                   # spawn/forkserver: dataset (termasuk cache) dipickle ke tiap worker
    _need = (_btr * (1 + _nw_tr) + _bva * (1 + _nw_va)) if _salin else (_btr + _bva)
    _need = int(_need * 1.15) + 6 * 2**30                       # +15% & 6 GiB proses utama/CUDA
    _avail = _ps.virtual_memory().available
    PREFLIGHT = dict(params=_np_, ndef=_nd, noproj=_nnp, regresi_p1=list(_p1), gridfix_uji=GRIDFIX_UJI, d1_uji=D1_UJI, start_method=_start,
                     cpu=_ncpu, worker_train=_nw_tr, worker_val=_nw_va, cache_gib=dict(train=round(_btr / 2**30, 2), val=round(_bva / 2**30, 2)),
                     ram_perlu_gib=round(_need / 2**30, 1), ram_tersedia_gib=round(_avail / 2**30, 1))
    _ram_ok = (not CACHE_RAM) or _need <= _avail
    mo.stop(not _ram_ok, mo.callout(mo.md(
        f"**RAM tidak cukup utk cache 8 worker** (perkiraan {PREFLIGHT['ram_perlu_gib']} GiB, tersedia {PREFLIGHT['ram_tersedia_gib']} GiB; "
        f"start method `{_start}`). Latih tidak dimulai. Pilihan: sesi molab dgn RAM lebih besar, atau `CACHE_RAM = False` di sel 1b "
        "(aliran augmentasi lalu BERBEDA dari Colab; nama run + `_nocache`; jangkar B2 harus memakai setelan yang sama). Kirim ke Claude bila ragu."), kind="danger"))
    mo.md(f"Pre-flight **LOLOS** · {RUN_NAME}: {_np_:,} params, {_nd} DeformSS2D, tanpa proj {_nnp}/{_nco} · regresi P1 OK · grid-fix "
          f"{GRIDFIX_UJI} · worker {_nw_tr} (val {_nw_va}), start `{_start}`, cache RAM {'ya' if CACHE_RAM else 'TIDAK'}: "
          f"perlu ±{PREFLIGHT['ram_perlu_gib']} / tersedia {PREFLIGHT['ram_tersedia_gib']} GiB")
    return (PREFLIGHT,)


@app.cell(hide_code=True)
def ket_latih(mo):
    mo.md(r"""
    ## 10. Latih

    Status folder run: **BARU** → latih dari awal (`YOLO(<yaml>).train(...)`, = Fase 13); **BELUM_SELESAI** → lanjut dari `last.pt`
    (lokal, atau dipulihkan dari Drive; `train(resume=True)`); **SELESAI** → tidak dilatih ulang, langsung evaluasi.
    Sebelum epoch 1 dicek jumlah worker dataloader latih = 8 (bila bukan, latih berhenti tanpa checkpoint). Keluaran: satu baris per
    epoch (loss, mAP, menit) + tanda batch 25/50/75%. Biarkan tab terbuka; sesi menganggur > 90 menit dimatikan molab.
    """)
    return


@app.cell
def latih(
    CACHE_RAM,
    CONFIG_YAML,
    DRIVE,
    DRIVE_SYNC_MENIT,
    DeformableScan,
    EPOCHS,
    EXTRA_ARGS,
    LR0,
    MODEL,
    OPTIMIZER,
    OUT,
    PREFLIGHT,
    REPO,
    RUN_DIR,
    RUN_MODE,
    RUN_NAME,
    SEED,
    STEEL_YAML,
    T0,
    TIME_BUDGET_H,
    TimeStop,
    WORKERS,
    YOLO,
    make_monitor,
    make_offset_warmup,
    make_spatial_monitor,
    mo,
    mu,
    pp,
    time,
    torch,
):
    mo.stop(RUN_MODE == "jalur", mo.md("RUN_MODE `jalur`: latih, evaluasi, dan kemas dilewati; lihat sel analisis jalur di bawah."))
    assert PREFLIGHT["params"] > 0
    print(f"{time.strftime('%H:%M:%S')} mulai: {RUN_NAME} · menyiapkan latih...", flush=True)
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    # = argumen model.train() Fase 13 (Sel 7) + workers eksplisit (= bawaan 8). Lainnya bawaan Ultralytics 8.2.29.
    BASE = dict(data=STEEL_YAML, epochs=EPOCHS, batch=8, imgsz=640, device=0, amp=True, seed=SEED, patience=0, cache=CACHE_RAM,
                optimizer=OPTIMIZER, cos_lr=False, lr0=LR0, workers=WORKERS, project=str(OUT), name=RUN_NAME, exist_ok=True)
    BASE.update(EXTRA_ARGS)                            # hanya D1 E4: momentum 0.9, warmup_bias_lr 0.0 (= pilihan auto di probe)
    _cfg = str(REPO / "ultralytics/cfg/models/mamba-yolo" / CONFIG_YAML)
    _last = RUN_DIR / "weights" / "last.pt"
    _drel = f"output/{RUN_NAME}"
    _di_drive = False
    if DRIVE is not None and not _last.exists():
        print(f"{time.strftime('%H:%M:%S')} Drive: cek salinan run {RUN_NAME}...", flush=True)
        try:
            _di_drive = DRIVE.exists(f"{_drel}/weights/last.pt")
        except Exception as _e:
            raise RuntimeError(f"Google Drive tidak bisa dicek ({type(_e).__name__}: {str(_e)[:150]}). Jalankan ulang sel latih setelah "
                               "koneksi pulih, atau jalankan ulang sel Drive tanpa koneksi utk latih tanpa Drive.") from _e
    if _di_drive:
        if RUN_DIR.exists():
            RUN_DIR.rename(RUN_DIR.with_name(RUN_DIR.name + time.strftime("_cacat_%Y%m%d_%H%M%S")))
        _got = DRIVE.get_tree(_drel, RUN_DIR)
        _ck = torch.load(_last, map_location="cpu", weights_only=False)
        if _ck["train_args"].get("save_dir") != str(RUN_DIR):
            print(f"save_dir checkpoint {_ck['train_args'].get('save_dir')} -> {RUN_DIR}", flush=True)
            _ck["train_args"].update(save_dir=str(RUN_DIR), project=str(OUT))
            torch.save(_ck, _last)
        del _ck
        print(f"Drive: run {RUN_NAME} dipulihkan ({len(_got)} berkas: {', '.join(_got)})", flush=True)
    if RUN_DIR.exists() and not _last.exists():
        _bak = RUN_DIR.with_name(RUN_DIR.name + time.strftime("_cacat_%Y%m%d_%H%M%S"))
        RUN_DIR.rename(_bak)
        print(f"folder run tanpa weights/last.pt dipindah ke {_bak.name}; mulai baru", flush=True)
    if not RUN_DIR.exists():
        RUN_STATUS = "BARU"
    else:
        _ck = torch.load(_last, map_location="cpu", weights_only=False)
        for _k in ("seed", "epochs", "lr0", "optimizer", "batch", "imgsz", "patience", "cos_lr", "workers", "cache", "amp", "name",
                   *EXTRA_ARGS):
            assert _ck["train_args"][_k] == BASE[_k], f"checkpoint tidak cocok: {_k} = {_ck['train_args'][_k]} vs {BASE[_k]}"
        RUN_STATUS = "SELESAI" if (_ck.get("optimizer") is None or _ck["epoch"] + 1 >= EPOCHS) else "BELUM_SELESAI"
        del _ck
    print("STATUS RUN:", RUN_STATUS, flush=True)

    TRAINER = None
    LATIH_INFO = {}
    if RUN_STATUS == "SELESAI":
        STATUS = "selesai"
    else:
        _mdl = YOLO(_cfg if RUN_STATUS == "BARU" else str(_last))
        if pp.MODEL_CONFIG[MODEL].get("d1"):            # sebelum make_monitor (yg bisa melempar TimeStop) agar epoch terakhir tercatat
            _mdl.add_callback("on_fit_epoch_end", make_spatial_monitor(f"{RUN_DIR}/monitor_d1.csv", DeformableScan))
            if pp.D1_SPEC[MODEL]["scan"].get("offset_warmup_epochs", 0) > 0:
                _mdl.add_callback("on_train_epoch_start", make_offset_warmup(DeformableScan))
        _mdl.add_callback("on_fit_epoch_end", make_monitor(f"{RUN_DIR}/monitor.csv", T0, budget_h=TIME_BUDGET_H))
        _prog = {"ep": None, "ep0": None, "t": time.time()}

        def _progress(tr):
            _ep = tr.epoch + 1
            if _prog["ep"] == _ep:
                return
            _prog["ep"] = _ep
            if _prog["ep0"] is None:
                _prog["ep0"] = _ep - 1
            _mt, _tl = tr.metrics or {}, [float(x) for x in tr.tloss] if tr.tloss is not None else [float("nan")] * 3
            _mins = (time.time() - _prog["t"]) / 60
            print(f"ep {_ep:3d}/{tr.epochs} | mAP50-95 {_mt.get('metrics/mAP50-95(B)', float('nan')):.4f} | "
                  f"mAP50 {_mt.get('metrics/mAP50(B)', float('nan')):.4f} | box/cls/dfl {_tl[0]:.3f}/{_tl[1]:.3f}/{_tl[2]:.3f} | "
                  f"{_mins:.0f} mnt (~{_mins / (_ep - _prog['ep0']) * (tr.epochs - _ep):.0f} mnt lagi)", flush=True)

        def _mulai(tr):                                # dataloader sudah dibuat: jumlah worker & cache yg BENAR-BENAR dipakai
            _nw = tr.train_loader.num_workers
            _ds = tr.train_loader.dataset
            _ncache = sum(_im is not None for _im in _ds.ims)
            LATIH_INFO.update(worker_latih=_nw, cache_dataset=_ds.cache, citra_di_cache=_ncache, citra_latih=_ds.ni,
                              buffer_mosaic=len(_ds.buffer))
            print(f"{time.strftime('%H:%M:%S')} data & model siap ({len(tr.train_loader)} batch/epoch, worker latih {_nw}, "
                  f"cache {_ds.cache} {_ncache}/{_ds.ni} citra, buffer mosaic {len(_ds.buffer)}) · latih dari epoch {tr.start_epoch + 1}", flush=True)
            if _nw != WORKERS:
                raise RuntimeError(f"dataloader latih memakai {_nw} worker, bukan {WORKERS} (aliran augmentasi akan berbeda dari Colab) -> STOP")
            if CACHE_RAM and (_ds.cache != "ram" or _ncache != _ds.ni):
                raise RuntimeError(f"cache RAM tidak terpasang penuh (cache={_ds.cache}, {_ncache}/{_ds.ni} citra; Ultralytics membatalkan "
                                   "cache bila RAM kurang) -> aliran augmentasi akan berbeda dari Colab -> STOP")

        _tahap = {}

        def _batch(tr):
            if _tahap.get("ep") != tr.epoch:
                _tahap.update(ep=tr.epoch, n=0)
            _tahap["n"] += 1
            _nb, _i = len(tr.train_loader), _tahap["n"]
            if _i in {round(_nb * q) for q in (0.25, 0.5, 0.75)}:
                print(f"   {time.strftime('%H:%M:%S')} ep {tr.epoch + 1}: batch {_i}/{_nb}", flush=True)

        _mdl.add_callback("on_fit_epoch_end", _progress)
        _mdl.add_callback("on_train_start", _mulai)
        _mdl.add_callback("on_train_batch_end", _batch)
        _dsync = mu.drive_run_sync(DRIVE, RUN_DIR, _drel, every_min=DRIVE_SYNC_MENIT) if DRIVE is not None else None
        if _dsync is not None:
            _mdl.add_callback("on_fit_epoch_end", _dsync)
        _d1sync = None
        if _dsync is not None and pp.MODEL_CONFIG[MODEL].get("d1"):
            # D1 (10 Des): monitor_d1.csv ikut ke Drive tiap kali sinkron utama berjalan, agar ikut dipulihkan bersama run.
            # Hanya menyalin berkas pemantau (deskriptif); latih tidak berubah. Galat Drive dicatat, latih jalan terus.
            _d1st = {"t": None, "sig": None}

            def _d1sync(tr=None, force=False):
                _p = RUN_DIR / "monitor_d1.csv"
                if not _p.exists() or (not force and _dsync.state["t"] == _d1st["t"]):
                    return
                _d1st["t"] = _dsync.state["t"]
                _sig = (_p.stat().st_size, _p.stat().st_mtime_ns)
                if _sig == _d1st["sig"]:
                    return
                try:
                    DRIVE.put(_p, _drel)
                    _d1st["sig"] = _sig
                except Exception as _e:
                    print(f"PERINGATAN Drive: monitor_d1.csv gagal disalin ({type(_e).__name__}: {str(_e)[:150]}); "
                          "dicoba lagi di sinkron berikutnya, latih jalan terus", flush=True)

            _mdl.add_callback("on_fit_epoch_end", _d1sync)
        print(f"{time.strftime('%H:%M:%S')} trainer dibuat; memuat citra ke RAM + cek AMP (beberapa menit, sebelum epoch pertama)...", flush=True)
        try:
            if RUN_STATUS == "BARU":
                _mdl.train(**BASE)
            else:
                _mdl.train(resume=True)                # = Fase 13: argumen diambil dari train_args checkpoint
            STATUS = "selesai"
        except TimeStop as _e:
            STATUS = "terpotong"
            print("⏸", _e, "-> lanjutkan di SESI MOLAB BARU: login Drive, MODEL/SEED/RUN_MODE sama, Run all (tanpa Drive: unduh "
                  "folder run dulu; batas waktu dihitung sejak sesi dibuka, jadi menjalankan ulang di sesi ini langsung berhenti lagi).")
        finally:
            if _dsync is not None:
                _dsync.sync(force=True)
            if _d1sync is not None:
                _d1sync(force=True)
        TRAINER = _mdl.trainer
    AMP_EFEKTIF = None if TRAINER is None else bool(getattr(TRAINER, "amp", False))
    if AMP_EFEKTIF is False:
        print("PERINGATAN: AMP dimatikan oleh check_amp Ultralytics (resep terkunci amp=True) -> dicatat di summary.json")
    print("STATUS:", STATUS)
    return AMP_EFEKTIF, LATIH_INFO, STATUS, TRAINER


@app.cell(hide_code=True)
def ket_evaluasi(mo):
    mo.md(r"""
    ## 11. Status kolaps (Sel 8b) + evaluasi `best.pt` per kelas (Sel 9)

    Status latih = kriteria final a+b+c (acuan (c) A100 0.5452, terkunci). `best.pt` divalidasi ulang pada val2021 (= Sel 9).
    Tersimpan: `per_class.csv` & `summary.json` di folder run; kumulatif `analysis/per_class_results_gridfix_molab.csv`
    (probe: `..._probe.csv`) dan `analysis/status_latih_gridfix_molab.csv` (dedup per dataset/model/seed/ulangan[/kelas]).
    Bila B2 molab seed yang sama sudah ada: Δ = run ini − B2 molab (informasi; analisis resmi dibuat sebagai `.py`).
    """)
    return


@app.cell
def evaluasi(
    AMP_EFEKTIF,
    ANALYS,
    B2_REF_TAG,
    EXTRA_ARGS,
    LATIH_INFO,
    B2_CLS140_A100,
    CACHE_RAM,
    CONFIG_YAML,
    CSV_TAG,
    DATA_INFO,
    DEFORM_SHA256,
    ENV,
    EPOCHS,
    LR0,
    MODEL,
    OPTIMIZER,
    OUT_CSV_NAME,
    PATCH_LOG,
    PREFLIGHT,
    RUN_DIR,
    RUN_MODE,
    RUN_NAME,
    SEED,
    STATUS,
    STATUS_CSV_NAME,
    STEEL_YAML,
    TRAINER,
    ULANG,
    WORK,
    YAML_SHA,
    YOLO,
    collapse_check,
    fit_info,
    json,
    mo,
    os,
    pp,
    val_flags,
):
    import pandas as pd
    SUMMARY = dict(run=RUN_NAME, model=MODEL, seed=SEED, run_mode=RUN_MODE, ulang=ULANG, config=CONFIG_YAML, status=STATUS,
                   amp_efektif=AMP_EFEKTIF, optimizer=OPTIMIZER, lr0=LR0, cache=CACHE_RAM, epochs=EPOCHS, env=ENV,
                   data={k: v for k, v in DATA_INFO.items()}, patch=PATCH_LOG, deform_sha256=DEFORM_SHA256,
                   yaml_sha256=YAML_SHA[CONFIG_YAML], preflight=PREFLIGHT, acuan_c_a100=B2_CLS140_A100, latih_sesi_ini=LATIH_INFO,
                   extra_args=EXTRA_ARGS, d1_spec=pp.D1_SPEC.get(MODEL))
    _res = f"{RUN_DIR}/results.csv"
    _row_status = None
    if os.path.exists(_res):
        SUMMARY.update(collapse_check(_res, b2_ref=B2_CLS140_A100))
        _r = pd.read_csv(_res)
        _r.columns = [c.strip() for c in _r.columns]
        _r = _r.apply(pd.to_numeric, errors="coerce").dropna(subset=["epoch"]).drop_duplicates("epoch", keep="last")
        _s = _r[_r.epoch <= 140]
        _cls140 = float(_s["train/cls_loss"].iloc[-1]) if len(_s) else float("nan")
        SUMMARY["cls_loss_ep140"] = round(_cls140, 4)
        _fi = fit_info(_res)
        if _fi is not None:
            SUMMARY.update(epoch_terakhir=_fi[0], epoch_terbaik=_fi[1])
        _st_csv = ANALYS / STATUS_CSV_NAME
        _old = pd.read_csv(_st_csv) if _st_csv.exists() else None
        if _old is not None and len(_old):             # U1 (usulan): rasio (c) thd rerata B2 molab s1-7 (informasi, status tidak berubah)
            _b2 = _old[(_old["model"] == "B2") & (_old["dataset"] == (B2_REF_TAG if RUN_MODE == "d1" else
                                                                     CSV_TAG.replace("_probe_adamw", "").replace("_probe_lr0.01", "")))
                       & (_old["ulang"] == 1) & (_old["seed"].isin([1, 2, 3, 4, 5, 6, 7]))].drop_duplicates("seed", keep="last")
            if len(_b2) == 7 and _b2["epoch_tercatat"].min() >= 140:
                SUMMARY["acuan_c_molab"] = round(float(_b2["cls_loss_ep140"].mean()), 4)
                SUMMARY["rasio_c_molab"] = round(_cls140 / SUMMARY["acuan_c_molab"], 3)
        _row_status = {"dataset": CSV_TAG, "model": MODEL, "seed": SEED, "ulang": ULANG, "run_name": RUN_NAME,
                       "status_latih": SUMMARY["status_latih"], "rasio_b_ep140": SUMMARY["rasio_b_ep140"],
                       "rasio_c_ep140": SUMMARY["rasio_c_ep140"], "rasio_c_molab": SUMMARY.get("rasio_c_molab"),
                       "cls_loss_ep140": SUMMARY["cls_loss_ep140"], "loss_nan": SUMMARY["loss_nan"],
                       "epoch_tercatat": SUMMARY["epoch_tercatat"], "epoch_ganda": SUMMARY["epoch_ganda"],
                       "best_epoch": SUMMARY.get("epoch_terbaik"), "deform_sha16": DEFORM_SHA256[:16], "gpu": ENV["gpu"],
                       "worker_latih": LATIH_INFO.get("worker_latih"), "cache": CACHE_RAM}
    if os.path.exists(f"{RUN_DIR}/monitor.csv"):
        SUMMARY.update(val_flags(f"{RUN_DIR}/monitor.csv"))
    PC = None
    _done = STATUS == "selesai" and SUMMARY.get("epoch_tercatat", 0) >= EPOCHS
    if STATUS == "selesai" and not _done:
        print(f"PERINGATAN: STATUS selesai tetapi results.csv baru sampai epoch {SUMMARY.get('epoch_tercatat')} -> tidak dievaluasi")
    if _done:
        _best = f"{RUN_DIR}/weights/best.pt"
        _mf = YOLO(_best).val(data=STEEL_YAML, split="val", verbose=False, plots=False,
                              project=str(WORK / "val"), name=RUN_NAME, exist_ok=True)   # = Sel 9 Fase 13
        _box = _mf.box
        _names = _mf.names
        _got = {int(_c): _j for _j, _c in enumerate(_box.ap_class_index)}
        _common = dict(dataset=CSV_TAG, model=MODEL, seed=SEED, ulang=ULANG, status_latih=SUMMARY["status_latih"],
                       deform_sha16=DEFORM_SHA256[:16], gpu=ENV["gpu"], platform="molab", ckpt_path=_best)
        _rows = [dict(_common, **{"class": "ALL", "class_naskah": "ALL"}, mAP50_95=float(_box.map), mAP50=float(_box.map50),
                      precision=float(_box.mp), recall=float(_box.mr))]
        for _c, _cn in _names.items():                 # tanpa deteksi benar: Ultralytics tidak mengisi metrik per kelas -> 0.0 (= Sel 9)
            _p, _rc, _ap50, _ap = _box.class_result(_got[_c]) if _c in _got else (0.0, 0.0, 0.0, 0.0)
            _rows.append(dict(_common, **{"class": _cn, "class_naskah": pp.STEEL_NAMES_NASKAH[pp.STEEL_NAMES.index(_cn)]},
                              mAP50_95=float(_ap), mAP50=float(_ap50), precision=float(_p), recall=float(_rc)))
        PC = pd.DataFrame(_rows)
        PC.to_csv(f"{RUN_DIR}/per_class.csv", index=False)
        _csv = ANALYS / OUT_CSV_NAME
        _key = ["dataset", "model", "seed", "ulang", "class"]
        _all = pd.concat([pd.read_csv(_csv), PC], ignore_index=True).drop_duplicates(_key, keep="last") if _csv.exists() else PC
        _all.to_csv(_csv, index=False)
        SUMMARY.update(mAP50_95=float(_box.map), mAP50=float(_box.map50), precision=float(_box.mp), recall=float(_box.mr))
        _fe = ((TRAINER.metrics if TRAINER is not None else None) or {}).get("metrics/mAP50-95(B)")
        if _fe is not None:
            SUMMARY["selisih_vs_final_eval"] = float(_box.map) - float(_fe)
        _ref = _all
        if RUN_MODE == "d1":                           # B2 molab ada di CSV utama, bukan CSV D1
            _cu = ANALYS / "per_class_results_gridfix_molab.csv"
            _ref = pd.read_csv(_cu) if _cu.exists() else _all.iloc[0:0]
        _b2 = _ref[(_ref["class"] == "ALL") & (_ref["model"] == "B2") & (_ref["seed"] == SEED) & (_ref["ulang"] == 1)
                   & (_ref["dataset"] == B2_REF_TAG)]
        if MODEL != "B2" and len(_b2):                 # U2 (usulan): Δ = run ini - B2 molab seed sama (positif = run ini lebih baik)
            SUMMARY["delta_vs_b2_molab"] = float(_box.map) - float(_b2["mAP50_95"].iloc[-1])
            SUMMARY["delta50_vs_b2_molab"] = float(_box.map50) - float(_b2["mAP50"].iloc[-1])
    if _row_status is not None:
        _row_status.update(mAP50_95=SUMMARY.get("mAP50_95"), mAP50=SUMMARY.get("mAP50"))
        _st_csv = ANALYS / STATUS_CSV_NAME
        _prev = pd.read_csv(_st_csv) if _st_csv.exists() else None
        if _row_status["worker_latih"] is None and _prev is not None:   # run SELESAI dievaluasi ulang: worker dari baris sebelumnya
            _pr = _prev[(_prev["dataset"] == CSV_TAG) & (_prev["model"] == MODEL) & (_prev["seed"] == SEED) & (_prev["ulang"] == ULANG)]
            if len(_pr) and _pr["worker_latih"].notna().any():
                _row_status["worker_latih"] = int(_pr["worker_latih"].dropna().iloc[-1])
        _st = pd.DataFrame([_row_status])
        if _prev is not None:
            _st = pd.concat([_prev, _st], ignore_index=True).drop_duplicates(["dataset", "model", "seed", "ulang"], keep="last")
        _st.to_csv(_st_csv, index=False)
    json.dump(SUMMARY, open(f"{RUN_DIR}/summary.json", "w"), indent=2, default=str)
    _txt = f"**{RUN_NAME}** · status {STATUS}"
    if "status_latih" in SUMMARY:
        _txt += (f" · status latih (a+b+c) **{SUMMARY['status_latih']}** (rasio b {SUMMARY['rasio_b_ep140']}, rasio c {SUMMARY['rasio_c_ep140']}"
                 + (f", rasio c thd B2 molab {SUMMARY['rasio_c_molab']} (informasi)" if "rasio_c_molab" in SUMMARY else "") + ")")
        if SUMMARY["status_latih"] == "KOLAPS":
            _txt += " · ⚠️ **KOLAPS: JANGAN diulang** (aturan no. 2); angka checkpoint pra-kolaps dicatat apa adanya"
    if "mAP50_95" in SUMMARY:
        _txt += f"\n\nmAP50-95 **{SUMMARY['mAP50_95']:.4f}** · mAP50 {SUMMARY['mAP50']:.4f} · P {SUMMARY['precision']:.3f} · R {SUMMARY['recall']:.3f}"
        if "epoch_terbaik" in SUMMARY:
            _txt += f" · best.pt epoch {SUMMARY['epoch_terbaik']}"
    if "delta_vs_b2_molab" in SUMMARY:
        _txt += (f"\n\nΔ vs B2 molab seed {SEED} (run ini − B2; informasi): mAP50-95 {SUMMARY['delta_vs_b2_molab']:+.4f} · "
                 f"mAP50 {SUMMARY['delta50_vs_b2_molab']:+.4f}")
    mo.vstack([mo.md(_txt)] + ([mo.ui.table(PC.round(4), selection=None)] if PC is not None else []))
    return (SUMMARY,)


@app.cell(hide_code=True)
def ket_kemas(mo):
    mo.md(r"""
    ## 12. Kemas & unduh hasil

    Zip kecil `p2gf_kirim_<run>.zip` (tanpa bobot) = berkas yang dikirim ke Claude: `summary.json`, `results.csv`, `args.yaml`,
    `monitor.csv`, `per_class.csv`, dan kedua CSV kumulatif. Bila Drive tersambung, semuanya juga disalin ke Drive (CSV kumulatif
    Drive digabung dulu agar run notebook lain tidak tertimpa). **Unduh sebelum sesi berakhir.**
    """)
    return


@app.cell
def kemas(ANALYS, DRIVE, DRIVE_DIR, KIRIM, OUT_CSV_NAME, RESULT_ROOT, RUN_DIR, RUN_NAME, STATUS_CSV_NAME, SUMMARY, mo, mu, zipfile):
    assert SUMMARY["run"] == RUN_NAME
    _gabung = []
    if DRIVE is not None:
        import pandas as _pd
        for _name, _key in ((OUT_CSV_NAME, ["dataset", "model", "seed", "ulang", "class"]),
                            (STATUS_CSV_NAME, ["dataset", "model", "seed", "ulang"])):
            _cum = ANALYS / _name
            if not _cum.exists():
                continue
            try:
                _tmp = ANALYS / f"_drive_{_name}"
                if _tmp.exists():
                    _tmp.unlink()
                if DRIVE.get_file(f"analysis/{_name}", _tmp):
                    _a, _b = _pd.read_csv(_cum), _pd.read_csv(_tmp)
                    if _name == STATUS_CSV_NAME and "epoch_tercatat" in _a.columns and "epoch_tercatat" in _b.columns:
                        # status latih: per kunci, epoch_tercatat terbanyak menang; seri -> lokal (run ini). Baris lokal basi
                        # (mis. run lain yg di-resume sesudah sesi ini mulai) tidak lagi menimpa baris Drive yg lebih baru.
                        _all = _pd.concat([_a.assign(_lok=1, _urut=range(len(_a))),
                                           _b.assign(_lok=0, _urut=range(len(_a), len(_a) + len(_b)))], ignore_index=True)
                        _all["_ep"] = _pd.to_numeric(_all["epoch_tercatat"], errors="coerce").fillna(-1)
                        _win = _all.sort_values(["_ep", "_lok"], kind="stable").drop_duplicates(_key, keep="last").sort_values("_urut")
                        _nbaru = int(((_win["_lok"] == 0) & ~_win.set_index(_key).index.isin(_a.set_index(_key).index)).sum())
                        _nganti = int((_win["_lok"] == 0).sum()) - _nbaru
                        if _nbaru or _nganti:
                            _win.drop(columns=["_lok", "_urut", "_ep"]).to_csv(_cum, index=False)
                        _gabung.append(f"{_name}: +{_nbaru}, diperbarui {_nganti}")
                    else:
                        _b = _b.merge(_a[_key].drop_duplicates(), on=_key, how="left", indicator=True)
                        _b = _b[_b["_merge"] == "left_only"].drop(columns="_merge")   # baris lokal (sesi ini) didahulukan
                        if len(_b):
                            _pd.concat([_a, _b], ignore_index=True).to_csv(_cum, index=False)
                        _gabung.append(f"{_name}: +{len(_b)}")
                    _tmp.unlink()
            except Exception as _e:
                _gabung.append(f"{_name}: gagal ({type(_e).__name__}: {str(_e)[:120]})")
    _z = KIRIM / f"p2gf_kirim_{RUN_NAME}.zip"
    with zipfile.ZipFile(_z, "w", zipfile.ZIP_DEFLATED) as _zf:
        for _x in ("summary.json", "monitor.csv", "monitor_d1.csv", "results.csv", "args.yaml", "per_class.csv"):
            if (RUN_DIR / _x).exists():
                _zf.write(RUN_DIR / _x, f"{RUN_NAME}/{_x}")
        for _x in (OUT_CSV_NAME, STATUS_CSV_NAME):
            if (ANALYS / _x).exists():
                _zf.write(ANALYS / _x, f"analysis/{_x}")
    _drive_ok = None
    if DRIVE is not None:
        try:
            _sinkron = mu.drive_run_sync(DRIVE, RUN_DIR, f"output/{RUN_NAME}")
            _sinkron.sync(force=True)
            assert not _sinkron.state["galat"], _sinkron.state["galat"]
            for _x in ("summary.json", "per_class.csv", "monitor_d1.csv"):   # monitor_d1.csv: hanya ada di run D1
                if (RUN_DIR / _x).exists():
                    DRIVE.put(RUN_DIR / _x, f"output/{RUN_NAME}")
            DRIVE.put(_z, "kirim")
            for _x in (OUT_CSV_NAME, STATUS_CSV_NAME):
                if (ANALYS / _x).exists():
                    DRIVE.put(ANALYS / _x, "analysis")
            _drive_ok = True
        except Exception as _e:
            _drive_ok = f"{type(_e).__name__}: {str(_e)[:200]}"
    _items = [mo.md(f"### Unduh hasil (sebelum sesi berakhir)\n`{_z.name}` ({_z.stat().st_size / 1024:.1f} KiB) = berkas yang dikirim ke Claude."),
              mo.download(data=_z.read_bytes(), filename=_z.name, label="Unduh zip hasil (kirim ke Claude)")]
    if _drive_ok is True:
        _items.insert(1, mo.callout(mo.md(f"Tersalin ke Google Drive: `My Drive/{DRIVE_DIR}/output/{RUN_NAME}/` (run + bobot) dan "
                                          f"`My Drive/{DRIVE_DIR}/kirim/{_z.name}`."), kind="success"))
    elif _drive_ok is not None:
        _items.insert(1, mo.callout(mo.md(f"**Salin ke Google Drive GAGAL** ({_drive_ok}). Unduh hasil lewat tombol di bawah, "
                                          "atau jalankan ulang sel ini."), kind="danger"))
    if _gabung:
        _items.insert(1, mo.callout(mo.md("CSV kumulatif Drive digabung: " + " · ".join(_gabung)), kind="info"))
    _best_pt = RUN_DIR / "weights" / "best.pt"
    if _best_pt.exists():
        _items.append(mo.download(data=lambda _p=_best_pt: _p.read_bytes(), filename=f"{RUN_NAME}_best.pt", label="Unduh best.pt (±25 MB)"))
    for _w in sorted((RESULT_ROOT / "kernel").glob("*.whl")) if (RESULT_ROOT / "kernel").exists() else []:
        _items.append(mo.download(data=lambda _w=_w: _w.read_bytes(), filename=_w.name,
                                  label=f"Unduh wheel kernel {_w.name} (unggah ke sidebar utk sesi berikutnya)"))
    mo.vstack(_items)
    return


@app.cell(hide_code=True)
def ket_jalur(mo):
    mo.md(r"""
    ## 13. Analisis jalur deformable (hanya `RUN_MODE = "jalur"`; pasca-hasil, deskriptif)

    Untuk tiap `best.pt` (`JALUR_MODELS` × seed 1..7; diambil dari folder lokal atau Drive `output/<run>/weights/`), semua citra val
    dibaca dengan dataset val yang sama dengan validasi latih (rect, batch 16, imgsz 640, = citra probe pemantau), lalu tiap blok
    deformable dicatat: urutan scan (indeks hasil `argsort` yang benar-benar dipakai forward) dibanding raster, perpindahan token dalam
    posisi dan dalam baris, |tanh(Δp)| efektif (setelah kunci/pusat/clamp, = kode patch D-2), offset spasial efektif (px), dan beda urutan
    fp16 vs fp32 (GPU). Tidak mengubah run apa pun. Keluaran `p2gf_kirim_jalur_d1.zip`; statistik dihitung di `analisis_d1_jalur.py`.
    """)
    return


@app.cell
def analisis_jalur(DRIVE, DeformableScan, JALUR_CITRA, JALUR_MODELS, KIRIM, OUT, PREFLIGHT, Path, RESULT_ROOT, RUN_MODE, STEEL_YAML, mo, time,
                   torch, zipfile):
    mo.stop(RUN_MODE != "jalur")
    import copy as _copy
    import csv as _csv
    import hashlib as _hl
    import json as _json
    from ultralytics.cfg import get_cfg as _get_cfg
    from ultralytics.data import build_yolo_dataset as _build_ds
    from ultralytics.data.utils import check_det_dataset as _cdd
    assert PREFLIGHT["params"] > 0
    _IMGSZ = 640                                      # = imgsz latih & validasi
    _dev = "cuda" if torch.cuda.is_available() else "cpu"
    _data = _cdd(STEEL_YAML)
    # = DetectionTrainer.get_dataloader('val') 8.2.29: build_yolo_dataset(args, val, batch*2=16, mode='val', rect=True, stride=32)
    _ds = _build_ds(_get_cfg(overrides=dict(imgsz=_IMGSZ, task="detect")), _data["val"], 16, _data, mode="val", rect=True, stride=32)
    _nimg = len(_ds) if JALUR_CITRA is None else min(JALUR_CITRA, len(_ds))
    _root = RESULT_ROOT / "jalur_d1"
    _tok_dir, _w_dir = _root / "per_citra", _root / "bobot"
    for _d in (_tok_dir, _w_dir):
        _d.mkdir(parents=True, exist_ok=True)
    _KOL = ["run", "model", "seed", "citra", "berkas", "blok", "H", "W", "N", "moved32", "moved16", "beda16v32",
            "disp_rerata", "disp_median", "disp_p95", "disp_maks", "disp_maks16", "frac_lintas_baris", "t_absmean", "t_absmaks",
            "spat_px_norm_rerata", "spat_px_norm_maks", "cek_argsort", "rpe_abs", "xs_abs", "rpe_rasio"]

    def _sha(p):
        _h = _hl.sha256()
        with open(p, "rb") as _f:
            for _b in iter(lambda: _f.read(1 << 20), b""):
                _h.update(_b)
        return _h.hexdigest()

    def _ambil(name, rel, dst):
        _lok = OUT / name / rel
        if _lok.exists():
            return _lok, "lokal"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if DRIVE is not None and DRIVE.get_file(f"output/{name}/{rel}", dst):
            return dst, "drive"
        return None, None

    def _efektif(s, raw):
        """Offset efektif per patch D-2 (deform_ss2d grid-fix + D1): -> (t = tanh(Δp) efektif (H,W), offset spasial px (2,H,W))."""
        _frz = getattr(s, "offset_frozen", False)
        _sp, _pa = raw[:2], raw[None, 2:3]           # _pa (1,1,H,W): bentuk & operasi = forward (reduksi sama)
        if getattr(s, "lock_path", False) or _frz:
            _t = torch.zeros_like(_pa)
        else:
            if getattr(s, "center_path", False):
                _pa = _pa - _pa.mean(dim=(2, 3), keepdim=True)
            if getattr(s, "clamp_path", None) is not None:
                _pa = _pa.clamp(-s.clamp_path, s.clamp_path)
            _t = _pa.tanh()
        _t = _t[0, 0]
        if getattr(s, "lock_spatial", False) or _frz:
            _px = torch.zeros_like(_sp)
        else:
            _px = torch.tanh(_sp) * float(getattr(s, "spatial_px", 0.5))   # off_range = 2*spatial_px/(H-1); 1 px = 2/(H-1)
        return _t, _px

    def _jalankan(model, img):
        _raw, _idx, _hs = [], [], []
        for _s in [m for m in model.modules() if isinstance(m, DeformableScan)]:
            _hs.append(_s.conv_offset.register_forward_hook(lambda m, i, o: _raw.append(o.detach()[0].float())))
            _hs.append(_s.register_forward_hook(lambda m, i, o: _idx.append(o[1].detach()[0])))
        try:
            with torch.no_grad():
                _p = next(model.parameters())
                model(img.to(_p.device, _p.dtype))
        finally:
            for _h in _hs:
                _h.remove()
        return _raw, _idx

    _runs, _ditulis, _t0 = [], [], time.time()
    for _m in JALUR_MODELS:
        for _seed in range(1, 8):
            _name = f"gfm_{_m.lower()}_seed{_seed}_150ep_" + ("adamw0.000833" if _m.startswith("E4") else "lr0.002")
            _info = dict(run=_name, model=_m, seed=_seed, ada=False, sumber="", sha256_best="", status_latih="", epoch_terbaik="",
                         mAP50_95="", n_citra=0, n_blok=0, detik=0.0, cek_argsort_gagal=0)
            _runs.append(_info)
            _out = _tok_dir / f"{_name}.csv"
            _wp, _src = _ambil(_name, "weights/best.pt", _w_dir / _name / "best.pt")
            _sj, _ = _ambil(_name, "summary.json", _w_dir / _name / "summary.json")
            if _sj is not None:
                _j = _json.loads(Path(_sj).read_text())
                _info.update(status_latih=_j.get("status_latih", ""), epoch_terbaik=_j.get("epoch_terbaik", ""),
                             mAP50_95=_j.get("mAP50_95", ""))
            if _wp is None:
                print(f"{time.strftime('%H:%M:%S')} {_name}: best.pt TIDAK ADA (lokal/Drive) -> dilewati", flush=True)
                continue
            _info.update(ada=True, sumber=_src, sha256_best=_sha(_wp))
            _ck = torch.load(_wp, map_location="cpu", weights_only=False)
            _model = (_ck["ema"] if _ck.get("ema") is not None else _ck["model"]).float().eval().to(_dev)
            del _ck
            _scans = [m for m in _model.modules() if isinstance(m, DeformableScan)]
            for _s in _scans:                     # D3 G1: rekam |bias rpe| dan |fitur hasil sampling| (hanya model fp32 ini)
                if getattr(_s, "official", False):
                    _s._rekam_rpe = True
            _m16 = _copy.deepcopy(_model).half().eval() if _dev == "cuda" else None
            for _s in ([m for m in _m16.modules() if isinstance(m, DeformableScan)] if _m16 is not None else []):
                _s._rekam_rpe = False
            _ts, _rows, _gagal = time.time(), [], 0
            for _i in range(_nimg):
                _it = _ds[_i]
                _img = _it["img"][None].float() / 255
                _raw, _idx = _jalankan(_model, _img)
                _rpe = [getattr(_s, "_rpe_stat", None) if getattr(_s, "official", False) else None for _s in _scans]   # D3-4 (fp32)
                _idx16 = _jalankan(_m16, _img)[1] if _m16 is not None else [None] * len(_idx)
                assert len(_raw) == len(_idx) == len(_scans), (len(_raw), len(_idx), len(_scans))
                for _b, (_s, _r, _ix, _ix16) in enumerate(zip(_scans, _raw, _idx, _idx16)):
                    _H, _W = int(_r.shape[1]), int(_r.shape[2])
                    _N = _H * _W
                    _t, _px = _efektif(_s, _r)
                    _ar = torch.arange(_N, device=_ix.device)
                    if getattr(_s, "official", False):   # D3 G1: topk(largest=False) atas tanh(Δp) + acuan jalur resmi (setengah sel)
                        _ok = bool(torch.equal(torch.topk(_t.flatten() + _s._get_path_ref_points(_N, 1, torch.float32, _t.device)[0],
                                                          k=_N, largest=False)[1], _ix))
                    else:
                        _ok = bool(torch.equal(torch.argsort(_t.flatten() + _s._path_ref(_N, 1, torch.float32, _t.device)[0]), _ix))
                    _gagal += (not _ok)
                    _d = (_ix - _ar).abs().float()
                    _pxn = _px.norm(dim=0)
                    _rows.append([_name, _m, _seed, _i, Path(_it["im_file"]).name, _b, _H, _W, _N,
                                  round(float((_d > 0).float().mean()), 6),
                                  "" if _ix16 is None else round(float((_ix16 != _ar).float().mean()), 6),
                                  "" if _ix16 is None else round(float((_ix16 != _ix).float().mean()), 6),
                                  round(float(_d.mean()), 4), float(_d.median()), float(torch.quantile(_d, 0.95)), int(_d.max()),
                                  "" if _ix16 is None else int((_ix16 - _ar).abs().max()),
                                  round(float((_d >= _W).float().mean()), 6),
                                  round(float(_t.abs().mean()), 7), round(float(_t.abs().max()), 6),
                                  round(float(_pxn.mean()), 6), round(float(_pxn.max()), 6), int(_ok)]
                                 + ([round(_rs[0], 7), round(_rs[1], 7), round(_rs[0] / max(_rs[1], 1e-12), 6)]
                                    if (_rs := _rpe[_b]) is not None else ["", "", ""]))
            with open(_out, "w", newline="") as _f:
                _w = _csv.writer(_f)
                _w.writerow(_KOL)
                _w.writerows(_rows)
            _ditulis.append(_out)
            _info.update(n_citra=_nimg, n_blok=len(_scans), detik=round(time.time() - _ts, 1), cek_argsort_gagal=_gagal)
            del _model, _m16
            torch.cuda.empty_cache() if _dev == "cuda" else None
            print(f"{time.strftime('%H:%M:%S')} {_name}: {_nimg} citra x {len(_scans)} blok, {_info['detik']} dtk, "
                  f"cek argsort gagal {_gagal}", flush=True)
    with open(_root / "jalur_d1_runs.csv", "w", newline="") as _f:
        _w = _csv.DictWriter(_f, fieldnames=list(_runs[0]))
        _w.writeheader()
        _w.writerows(_runs)
    (_root / "jalur_d1_info.json").write_text(_json.dumps(dict(
        imgsz=_IMGSZ, n_citra_val=len(_ds), n_citra_dipakai=_nimg, perangkat=_dev, gpu=torch.cuda.get_device_name(0) if _dev == "cuda" else "",
        data=str(_data["val"]), jalur_models=JALUR_MODELS, menit=round((time.time() - _t0) / 60, 1),
        catatan="best.pt Ultralytics menyimpan EMA dalam fp16; analisis fp32 = bobot fp16 itu di-.float()"), indent=1))
    _z = KIRIM / "p2gf_kirim_jalur_d1.zip"
    with zipfile.ZipFile(_z, "w", zipfile.ZIP_DEFLATED) as _zf:
        for _p in [_root / "jalur_d1_runs.csv", _root / "jalur_d1_info.json"] + _ditulis:      # hanya run sesi ini
            _zf.write(_p, f"jalur_d1/{_p.relative_to(_root)}")
    _drive_ok = None
    if DRIVE is not None:
        try:
            DRIVE.put(_z, "kirim")
            _drive_ok = True
        except Exception as _e:
            _drive_ok = f"{type(_e).__name__}: {str(_e)[:200]}"
    _ada = sum(r["ada"] for r in _runs)
    _gagal_tot = sum(r["cek_argsort_gagal"] for r in _runs)
    mo.vstack([
        mo.callout(mo.md(f"Analisis jalur selesai: **{_ada}/{len(_runs)} run** dianalisis, {_nimg} citra val, "
                         f"{round((time.time() - _t0) / 60, 1)} menit · cek argsort ulang gagal: **{_gagal_tot}** (harus 0)"
                         + ("" if _ada == len(_runs) else " · run tanpa best.pt tercatat di `jalur_d1_runs.csv`")),
                   kind="success" if _gagal_tot == 0 else "danger"),
        mo.md("" if _drive_ok is None else (f"Tersalin ke Drive `kirim/{_z.name}`." if _drive_ok is True else f"**Salin ke Drive GAGAL** ({_drive_ok}).")),
        mo.download(data=_z.read_bytes(), filename=_z.name, label="Unduh zip analisis jalur (kirim ke Claude)"),
    ])
    return


if __name__ == "__main__":
    app.run()
