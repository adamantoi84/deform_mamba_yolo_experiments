"""Bangun berkas data dashboard untuk D1 (E1 sampai E6, kontrol R1.1 dan ablasi R1.2; d1-kontrol-ablasi-protokol.md).

Pakai: python3 -I bangun_data_d1.py <folder_hasil_d1> <folder_keluar>
<folder_hasil_d1>: tiap subfolder = isi satu zip p2gf_kirim_gfm_<varian>_seed<N>_*.zip (RUN_MODE "d1").
Keluaran: d1_runs.csv (satu baris per run), d1_kurva.csv (per epoch).
Pembanding B2 dan P1 (set molab lr0 0,002, D6-4) tidak di sini: dashboard membacanya dari runs_molab.csv.
Kolom jalur aktif (D6-6, deskriptif): def0_moved_best = def0_moved_fp32 di baris epoch terbaik monitor.csv
(EMA epoch itu = bobot best.pt); jalur aktif bila < 0,90 sama dengan raster, yaitu def0_moved_best >= 0,10.
spat_px_maks = offset spasial efektif terbesar (px) di monitor_d1.csv atas semua blok dan epoch.
"""
import csv, json, math, sys
from pathlib import Path

hasil, keluar = map(Path, sys.argv[1:3])
keluar.mkdir(parents=True, exist_ok=True)


def tulis(nama, kolom, baris):
    with open(keluar / nama, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        w.writerows(baris)


def angka(v):
    try:
        x = float(str(v).strip())
    except ValueError:
        return None
    return x if math.isfinite(x) else None


runs, kurva, dilihat = [], [], {}
for sj in sorted(hasil.glob("*/*/summary.json")):
    s = json.loads(sj.read_text())
    if s.get("status") != "selesai" or s.get("run_mode") != "d1":
        continue
    key = (s["model"], s["seed"])
    if key in dilihat:
        raise SystemExit(f"run ganda {key}: {dilihat[key]} dan {sj}")
    dilihat[key] = sj
    d = sj.parent
    rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(d / "results.csv"))]
    nan_latih = [int(float(r["epoch"])) for r in rows
                 if any(angka(r[c]) is None for c in ("train/box_loss", "train/cls_loss", "train/dfl_loss"))]
    nan_val = [int(float(r["epoch"])) for r in rows
               if any(angka(r[c]) is None for c in ("val/box_loss", "val/cls_loss", "val/dfl_loss"))]
    mon = list(csv.DictReader(open(d / "monitor.csv")))
    menit = round(sum(float(r["epoch_min"]) for r in mon if r.get("epoch_min")), 1)
    best = s.get("epoch_terbaik")
    mrow = [r for r in mon if int(float(r["epoch"])) == best]
    moved_best = angka(mrow[0].get("def0_moved_fp32")) if mrow else None
    md1 = list(csv.DictReader(open(d / "monitor_d1.csv"))) if (d / "monitor_d1.csv").exists() else []
    spx = [angka(v) for r in md1 for k, v in r.items() if k.endswith("_spat_px_max")]
    spx = [v for v in spx if v is not None]
    rb, rc = s.get("rasio_b_ep140"), s.get("rasio_c_ep140")
    runs.append({
        "run": s["run"], "model": s["model"], "seed": s["seed"], "optimizer": s.get("optimizer"),
        "lr0": float(s["lr0"]), "status_latih": s["status_latih"],
        "rasio_b": rb if rb is not None and math.isfinite(rb) else None,
        "rasio_c": rc if rc is not None and math.isfinite(rc) else None,
        "nan_latih_ep_awal": min(nan_latih) if nan_latih else None,
        "nan_val_ep_awal": min(nan_val) if nan_val else None,
        "best_epoch": best, "epoch_tercatat": s.get("epoch_tercatat"),
        "mAP50_95": round(s["mAP50_95"], 6), "mAP50": round(s["mAP50"], 6),
        "precision": round(s["precision"], 6), "recall": round(s["recall"], 6),
        "val_ep150_mAP50_95": angka(rows[-1]["metrics/mAP50-95(B)"]) if rows else None,
        "def0_moved_best": moved_best, "spat_px_maks": max(spx) if spx else None,
        "params": s.get("preflight", {}).get("params"),
        "worker_latih": s.get("latih_sesi_ini", {}).get("worker_latih"),
        "deform_sha16": s["deform_sha256"][:16], "menit_latih": menit,
    })
    for r in rows:
        kurva.append({"run": s["run"], "model": s["model"], "seed": s["seed"],
                      "epoch": int(float(r["epoch"])), "train_cls": angka(r["train/cls_loss"]),
                      "val_mAP50_95": angka(r["metrics/mAP50-95(B)"]), "val_mAP50": angka(r["metrics/mAP50(B)"])})

if not runs:
    raise SystemExit("tidak ada run D1 selesai")
runs.sort(key=lambda r: (r["model"], r["seed"]))
tulis("d1_runs.csv", list(runs[0].keys()), runs)
tulis("d1_kurva.csv", list(kurva[0].keys()), kurva)
print(f"{len(runs)} run D1, {len(kurva)} baris kurva")
for r in runs:
    print(r["run"], r["status_latih"], r["mAP50_95"], "moved_best", r["def0_moved_best"], "spat_px_maks", r["spat_px_maks"], "menit", r["menit_latih"])
