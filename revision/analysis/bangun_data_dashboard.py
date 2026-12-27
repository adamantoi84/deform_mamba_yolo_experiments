"""Bangun berkas data dashboard pemantau run molab grid-fix (Paper 2).

Pakai: python3 -I bangun_data_dashboard.py <folder_hasil> <rilis_repo> <folder_keluar>
<folder_hasil>: tiap subfolder = isi satu zip p2gf_kirim_*.zip (berisi <run>/summary.json, results.csv, per_class.csv).
Keluaran: runs_molab.csv, kurva_molab.csv, kelas_molab.csv, rencana_molab.csv, b2_a100.csv.
"""
import csv, json, sys
from pathlib import Path

hasil, rilis, keluar = map(Path, sys.argv[1:4])
keluar.mkdir(parents=True, exist_ok=True)

VARIAN = ["BackboneOnly", "NeckOnly", "BB-Late", "BB-Early", "BB-Late-Alt"]
MODEL_URUT = ["B2", "P1"] + VARIAN
NAMA_KELAS = {"dense-gas-hole": "hollow-bead", "non-fusion": "overlap", "unfused-hole": "unfused"}

def tulis(nama, kolom, baris):
    with open(keluar / nama, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=kolom)
        w.writeheader()
        w.writerows(baris)

def bersih(r):
    return {k.strip(): v.strip() if isinstance(v, str) else v for k, v in r.items()}

# Rencana (aturan S7, 22 Nov 2026): 7 model x seed 1-7, plus ULANG 2/3 B2 & P1 seed 1 (U4).
rencana = [{"model": m, "seed": s, "ulang": 1, "jenis": "utama"} for m in MODEL_URUT for s in range(1, 8)]
rencana += [{"model": m, "seed": 1, "ulang": u, "jenis": "ulang seed 1"} for m in ("B2", "P1") for u in (2, 3)]
tulis("rencana_molab.csv", ["model", "seed", "ulang", "jenis"], rencana)

runs, kurva, kelas, dilihat = [], [], [], {}
for sj in sorted(hasil.glob("*/*/summary.json")):
    s = json.loads(sj.read_text())
    if s.get("status") != "selesai":
        continue
    d = sj.parent
    key = (s["model"], s["seed"], s.get("ulang", 1), s.get("run_mode", "utama"))
    if key in dilihat:
        raise SystemExit(f"run ganda {key}: {dilihat[key]} dan {sj}")
    dilihat[key] = sj
    rows = [bersih(r) for r in csv.DictReader(open(d / "results.csv"))]
    menit = None
    if (d / "monitor.csv").exists():
        mon = list(csv.DictReader(open(d / "monitor.csv")))
        menit = round(sum(float(r["epoch_min"]) for r in mon if r.get("epoch_min")), 1)
    runs.append({
        "run": s["run"], "model": s["model"], "seed": s["seed"], "ulang": s.get("ulang", 1),
        "run_mode": s.get("run_mode", "utama"), "status_latih": s["status_latih"],
        "rasio_b": s.get("rasio_b_ep140"), "rasio_c": s.get("rasio_c_ep140"),
        "cls_loss_ep140": s.get("cls_loss_ep140"), "best_epoch": s.get("epoch_terbaik"),
        "epoch_tercatat": s.get("epoch_tercatat"),
        "mAP50_95": round(s["mAP50_95"], 6), "mAP50": round(s["mAP50"], 6),
        "precision": round(s["precision"], 6), "recall": round(s["recall"], 6),
        "worker_latih": s.get("latih_sesi_ini", {}).get("worker_latih"),
        "cache_penuh": s.get("latih_sesi_ini", {}).get("citra_di_cache") == s.get("latih_sesi_ini", {}).get("citra_latih"),
        "deform_sha16": s["deform_sha256"][:16], "menit_latih": menit,
    })
    for r in rows:
        kurva.append({"run": s["run"], "model": s["model"], "seed": s["seed"], "ulang": s.get("ulang", 1),
                      "epoch": int(float(r["epoch"])), "train_cls": r["train/cls_loss"],
                      "val_mAP50_95": r["metrics/mAP50-95(B)"], "val_mAP50": r["metrics/mAP50(B)"]})
    for r in csv.DictReader(open(d / "per_class.csv")):
        c = r["class"]
        if c == "ALL":
            continue
        kelas.append({"run": s["run"], "model": s["model"], "seed": s["seed"], "ulang": s.get("ulang", 1),
                      "kelas": NAMA_KELAS.get(c, c), "mAP50_95": round(float(r["mAP50_95"]), 6),
                      "mAP50": round(float(r["mAP50"]), 6)})

urut = {m: i for i, m in enumerate(MODEL_URUT)}
runs.sort(key=lambda r: (urut.get(r["model"], 99), r["seed"], r["ulang"]))
tulis("runs_molab.csv", list(runs[0].keys()), runs)
tulis("kurva_molab.csv", list(kurva[0].keys()), kurva)
tulis("kelas_molab.csv", list(kelas[0].keys()), kelas)

# B2 A100 (naskah Table 1, 5 seed) dari rilis GitHub: per_class_results_PREFIX.csv, model B2, kelas ALL.
a100 = []
for r in csv.DictReader(open(rilis / "results/per_class/per_class_results_PREFIX.csv")):
    if r["model"] == "B2" and r["class"] == "ALL":
        a100.append({"model": "B2", "seed": int(r["seed"]), "mAP50_95": round(float(r["mAP50_95"]), 6),
                     "mAP50": round(float(r["mAP50"]), 6)})
a100.sort(key=lambda r: r["seed"])
tulis("b2_a100.csv", ["model", "seed", "mAP50_95", "mAP50"], a100)
print(f"{len(runs)} run, {len(kurva)} baris kurva, {len(kelas)} baris kelas, {len(a100)} B2 A100")
