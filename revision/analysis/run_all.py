#!/usr/bin/env python3
"""Recompute the statistics of the revised paper from the released runs and compare them with the stored values.

    python revision/analysis/run_all.py [--out DIR]     (default DIR: revision/output)

Needs numpy, scipy, pandas and matplotlib; no GPU, dataset or checkpoint. The analysis scripts expect the folder layout
in which the runs came off the training machine, so the released runs are first copied into that layout in a temporary
folder. Each script's printed output is saved as DIR/<name>.txt, its CSV files and figures beside it. At the end every
CSV that has a stored counterpart in revision/results/tests/ is compared with it; the exit code is 1 if one differs.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REV = HERE.parent
RES = REV / "results"
STEEL, SWRD = RES / "runs/steel-pipe", RES / "runs/swrd_windows"
SEEDS = range(1, 8)
PLACEMENT = ("b2", "p1", "backboneonly", "neckonly", "bb-late", "bb-early", "bb-late-alt")
CONTROLS = ("e1", "e2", "e3", "e4a", "e5", "e6", "f1", "g1")

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--out", type=Path, default=REV / "output")
OUT = ap.parse_args().out.resolve()
OUT.mkdir(parents=True, exist_ok=True)


def run(name, script, *args):
    """Run one analysis script in OUT and keep what it prints."""
    env = dict(os.environ, PYTHONUTF8="1", MPLBACKEND="Agg")
    p = subprocess.run([sys.executable, str(HERE / script), *map(str, args)], cwd=OUT, env=env,
                       capture_output=True, text=True, encoding="utf-8")
    (OUT / f"{name}.txt").write_text(p.stdout, encoding="utf-8")
    if p.returncode:
        sys.exit(f"{script} failed:\n{p.stdout[-1500:]}\n{p.stderr[-3000:]}")
    print(f"ran {script}")


def place(run_dir, *parents):
    for parent in parents:
        shutil.copytree(run_dir, parent / run_dir.name)


def steel(model, seed, lr="0.002"):
    return next(STEEL.glob(f"gfm_{model}_seed{seed}_150ep_*{'adamw0.000833' if model == 'e4a' else 'lr' + lr}"))


def per_run_table(path):
    """The placement scripts read a Markdown table; write it from the run summaries."""
    lines = []
    for m in PLACEMENT:
        for s in SEEDS:
            j = json.loads((steel(m, s) / "summary.json").read_text(encoding="utf-8"))
            lines.append(f"| | gfm_{m}_seed{s} | {j['status_latih']} | | {j['mAP50_95']} | {j['mAP50']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    main_, ctrl, lr_, base, final = (tmp / n for n in ("main", "controls", "lr", "base", "final"))
    for m in PLACEMENT:
        for s in SEEDS:
            place(steel(m, s), main_ / f"{m}{s}")
    for d in STEEL.glob("*_ulang*"):
        place(d, main_ / d.name)
    for m in CONTROLS:
        for s in SEEDS:
            place(steel(m, s), ctrl / f"{m}{s}")
    for m in ("b2", "p1"):
        for s in SEEDS:
            place(steel(m, s), base / f"{m}s{s}")
            for lr in ("0.005", "0.01"):
                place(steel(m, s, lr), lr_ / steel(m, s, lr).name)
    swrd = tmp / "swrd"
    for d in SWRD.glob("*_lr0.002_nocache"):
        place(d, swrd / d.name)
    (swrd / "all/analysis").mkdir(parents=True)
    shutil.copy(RES / "per_class/per_class_results_swrdv4_molab.csv", swrd / "all/analysis")
    for s in SEEDS:
        place(steel("g1", s), tmp / "official")
    per_run_table(tmp / "runs.md")
    shutil.copytree(RES / "latency", tmp / "latency_src/latensi_t4")
    shutil.make_archive(str(tmp / "latency"), "zip", tmp / "latency_src")
    order = RES / "scan_order/jalur_d1_per_citra.zip"
    with zipfile.ZipFile(order) as z, zipfile.ZipFile(tmp / "order_official.zip", "w") as o:
        for n in z.namelist():
            if "/per_citra/gfm_g1_" in n:
                o.writestr(n, z.read(n))

    run("runs", "bangun_data_dashboard.py", main_, REV.parent, OUT)
    run("runs_controls", "bangun_data_d1.py", ctrl, OUT)
    run("table_main", "analisis_tabel1_revisi.py", OUT / "runs_molab.csv", OUT / "d1_runs.csv", "tabel1_revisi_uji.csv")
    run("table_controls", "analisis_d1.py", base, ctrl)
    run("table_placement", "analisis_penempatan.py", tmp / "runs.md", "penempatan_revisi_uji.csv")
    run("table_perclass", "analisis_kelas_molab.py", RES / "per_class/per_class_results_gridfix_molab.csv",
        RES / "per_class/per_class_results_gridfix_molab_d1.csv", OUT / "tabel1_revisi_uji.csv", "kelas_molab_ringkas.csv")
    run("final_epoch", "analisis_epoch_terakhir.py", RES / "runs", "epoch_terakhir_per_run.csv")
    run("learning_rate_b2_p1", "analisis_e9.py", base, lr_)
    run("learning_rate_official", "analisis_e10_lr_g1.py", STEEL)
    run("swrd_b2_p1", "analisis_swrdv4_s1.py", swrd)
    run("swrd_perclass", "analisis_swrdv4_kelas.py", RES / "per_class/per_class_results_swrdv4_molab.csv")
    run("swrd_official", "analisis_swrdv4_g1.py", swrd, "--keluar", "analisis_swrdv4_g1")
    run("latency", "analisis_latensi_5c.py", tmp / "latency.zip", "latensi_t4_fase5c_run2.csv")
    run("latency_fit", "analisis_latensi_fit.py", RES / "latency/latensi_t4_utama.csv")
    run("latency_profile", "analisis_profil_operator.py", RES / "latency", "profil_operator.csv")
    run("scan_order", "analisis_d1_jalur.py", order, OUT, STEEL)
    run("scan_order_images", "analisis_variasi_antarcitra_g1.py", tmp / "order_official.zip")
    run("fig_latency", "gambar_latensi_revisi.py", RES / "latency/latensi_t4_utama.csv", OUT)
    run("fig_seeds", "gambar_per_seed.py", tmp / "runs.md", tmp / "official", "fig_seeds.pdf")
    run("fig_token_order", "gambar_urutan_token.py", "jalur_per_model_blok.csv", "fig_token_order.pdf")

bad = 0
for ref in sorted((RES / "tests").glob("*.csv")):
    a, b = pd.read_csv(ref), pd.read_csv(OUT / ref.name)
    same = a.shape == b.shape and set(a.columns) == set(b.columns)
    for c in a.columns if same else ():
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            same &= bool(np.allclose(a[c].astype(float), b[c].astype(float), rtol=1e-6, atol=1e-6, equal_nan=True))
        else:
            same &= a[c].fillna("").astype(str).equals(b[c].fillna("").astype(str))
    bad += not same
    print(("same      " if same else "DIFFERENT ") + ref.name)
sys.exit(1 if bad else 0)
