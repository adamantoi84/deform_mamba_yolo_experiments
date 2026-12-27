# Material for the revised paper

Everything added for the revision submitted to *IEEE Access* under the title "A Capacity-Matched Evaluation of
DefMamba-Style Deformable Scanning in Mamba-YOLO for Radiographic Weld Defect Detection". The rest of the repository
belongs to the original submission and is unchanged. The two sets of runs are not pooled: the revision uses seven seeds
per model, trained on one GPU type (NVIDIA RTX PRO 6000 Blackwell), and adds the official DefMamba module.

## Quick start

No GPU, dataset or checkpoint is needed. From the root of the repository:

```bash
pip install -r requirements-analysis.txt
python revision/analysis/run_all.py
```

This recomputes the statistics of the paper from the released runs, writes them to `revision/output/`, and compares the
CSV files with the stored ones in `revision/results/tests/`. It takes less than a minute.

## Contents

| Path | Content |
|---|---|
| `results/RUNS.csv` | Index of the 173 runs: configuration, seed, optimizer, learning rate, outcome, final metrics, parameters, checksums of the module and the model file |
| `results/runs/steel-pipe/`, `results/runs/swrd_windows/` | One folder per run: `args.yaml`, `results.csv` (training log), `per_class.csv` and `summary.json` (final validation of `best.pt`), `monitor.csv` and `monitor_d1.csv` (scan order and offsets per epoch, where recorded) |
| `results/per_class/` | The per-class files of all runs, joined |
| `results/latency/`, `results/memory/`, `results/flops_varian.csv` | T4 latency and operator profile, T4 peak memory, operation counts |
| `results/scan_order/jalur_d1_per_citra.zip` | Scan order of each deformable block on each of the 682 steel-pipe validation images, for the 63 runs of `P1`, `E1` to `E6`, `F1` and `G1` (one CSV file per run; the scripts read the zip file directly) |
| `results/audit_duplikat_steelpipe.csv` | Similarity of each steel-pipe validation image to the training split |
| `results/tests/` | Stored results of the analysis scripts |
| `code/paper2_patch.py` | Patch applied to Mamba-YOLO by every notebook: control and ablation variants and the copy of the official module |
| `code/configs/` | Model files of the variants added in the revision |
| `code/check_official_module.py` | Test that our copy of the official module matches the released code bit for bit |
| `analysis/` | Analysis and figure scripts, `run_all.py` |
| `notebooks/` | The notebooks that produced the runs and measurements |
| `swrd/` | Script that builds the SWRD windows and the list of the 11,604 windows with their split |
| `figures/fig_arch_revisi.tex` | Source of Fig. 1 |
| `SHA256SUMS` | Checksums of every file in this folder |

## Where each result comes from

Output names refer to `revision/output/`.

| Result | Data | Script | Output |
|---|---|---|---|
| Table 2 (main comparison) | runs `gfm_{b2,g1,p1}_*_lr0.002` | `analisis_tabel1_revisi.py` | `table_main.txt` |
| Table 3 (SWRD) | runs `v4m_{b2,g1,p1}_*_lr0.002_nocache` | `analisis_swrdv4_g1.py`, `analisis_swrdv4_s1.py`, `analisis_swrdv4_kelas.py` | `swrd_*.txt` |
| Table 4, Fig. 3 (scan order) | `results/scan_order/` | `analisis_d1_jalur.py`, `gambar_urutan_token.py`, `analisis_variasi_antarcitra_g1.py` | `scan_order.txt`, `scan_order_images.txt`, `fig_token_order.pdf` |
| Table 5 (controls and ablations), Supplementary comparison with the official output layer | runs `gfm_{e1,e2,e3,e4a,e5,e6,f1}_*` | `analisis_d1.py` | `table_controls.txt` |
| Table 6, Fig. 4 (placement, all seeds) | runs `gfm_{backboneonly,neckonly,bb-*}_*` | `analisis_penempatan.py`, `gambar_per_seed.py` | `table_placement.txt`, `fig_seeds.pdf` |
| Table 7, Fig. 5 (cost) | `results/latency/`, `results/memory/`, `results/flops_varian.csv` | `analisis_latensi_5c.py`, `analisis_latensi_fit.py`, `gambar_latensi_revisi.py`, `hitung_flops.py` | `latency*.txt`, `fig_latency.pdf` |
| Table 8 (operator profile) | `results/latency/latensi_t4_profil_operator.csv` | `analisis_profil_operator.py` | `latency_profile.txt` |
| Table 9 (learning rate) | runs `gfm_{b2,p1,g1}_*_lr{0.002,0.005,0.01}` | `analisis_e9.py`, `analisis_e10_lr_g1.py` | `learning_rate_*.txt` |
| Table 10 (other detectors) | see the README at the root of the repository | | |
| Fig. 2 (examples) | `results/dataset_figure/` | `gambar_dataset_revisi.py`, `pilih_contoh_swrd_v4.py` (need the images) | |
| Final epoch instead of best epoch (Table S6) | `results.csv` of the runs | `analisis_epoch_terakhir.py` | `final_epoch.txt` |
| Per-class results (Table S7) | `results/per_class/` | `analisis_kelas_molab.py` | `table_perclass.txt` |
| SWRD window statistics (Table S1) | `swrd/` | `geometri_swrd_v4.py` (needs the labels) | |
| Similarity between the steel-pipe splits | `results/audit_duplikat_steelpipe.csv` | `audit_duplikat_steelpipe.py` (needs the images) | |

## Model labels

| Label | Configuration in the paper |
|---|---|
| `B2` | SS2D baseline |
| `G1` | Official DefMamba scan |
| `P1` | DeformSS2D, our initial reimplementation, all ten blocks |
| `E1`, `E2`, `E3` | Fixed-path control (K = 3), vertical-preserving control (K = 4), additive control (K = 5) |
| `E4a` | Stabilized DeformSS2D (AdamW, learning rate 0.000833) |
| `E5`, `E6` | Ordering offsets only, spatial offsets only (2 px) |
| `F1` | DeformSS2D with the official output layer |
| `BB-Deep`, `BB-Early`, `BB-Late`, `BB-Late-Alt`, `NeckOnly`, `BackboneOnly` | Placement variants (`BB-Deep` was only timed) |

Runs ending in `_ulang2` or `_ulang3` are repeats of seed 1; they are reported and enter no comparison. The single run
`v4m_b2_seed1_150ep_lr0.01_nocache` is the diagnostic SWRD run described in the Supplementary Material.

## Indonesian terms in the files

Scripts, notebooks and column names are partly in Indonesian. The most frequent terms:

| Term | Meaning |
|---|---|
| `status_latih`: `sehat`, `sehat_ab`, `KOLAPS` | outcome of training: trained; trained by criteria (a) and (b), with criterion (c) not yet available when the run ended; collapsed |
| `ulang` | repeat number |
| `rasio_b`, `rasio_c` | ratios of collapse criteria (b) and (c) |
| `epoch_terbaik`, `akhir` | best epoch, final |
| `kelas`, `blok`, `baris`, `citra`, `jalur` | class, block, row, image, path |
| `rerata`, `sd`, `selisih` | mean, standard deviation, difference |
| `ITT`, `per-protokol` (`PP`) | all runs kept; only seeds at which both models trained |
| `uji`, `positif` | test; seeds with a positive difference |
| `puncak_MiB`, `lat_utama_ms` | peak memory; latency reported in the paper |

`RUNS.csv` gives the outcome in English, after criterion (c) was applied to every run.

## Checks that need Mamba-YOLO

These run on a CPU. They need torch, einops, timm and a clone of
[HZAI-ZJNU/Mamba-YOLO](https://github.com/HZAI-ZJNU/Mamba-YOLO) at commit 51f7be9; the clone is copied, not modified.

```bash
python revision/code/check_official_module.py Mamba-YOLO [--defmamba DefMamba]
python revision/analysis/cek_inti_ssm_g1_vs_b2.py Mamba-YOLO     # selective-scan core identical in B2 and G1
python revision/analysis/diag_gradien_dp_f1.py Mamba-YOLO        # gradient through the ordering offset, P1 and F1
python revision/analysis/hitung_flops.py Mamba-YOLO revision/code/paper2_patch.py code/deform_ss2d.py flops.csv
```

The first test compares outputs, scan indices and all gradients for four kernel sizes, three map sizes and two seeds with
`torch.equal`. With `--defmamba` it also compares our reference text with a clone of
[leiyeliu/DefMamba](https://github.com/leiyeliu/DefMamba) at commit 3088a34.

## Notebooks

File names of the molab (marimo) notebooks end in the date and the first characters of the SHA-256 of the file. They are
stored as they were run. The Colab notebooks (`*__dijalankan.ipynb`) keep their outputs; account metadata was removed.

| Notebook | Used for |
|---|---|
| `paper2_fase13_gridfix_molab__20261122_d11ac5e5.py` | `B2`, `P1`, placement variants, repeats of seed 1 |
| `..._20261203_bd0df5a2.py` | learning-rate search, `B2` and `P1` |
| `..._20261203_34b48ca0.py`, `..._20261210_cd382e92.py`, `..._20261211_24ee9395.py` | `E1` to `E6` (same training code; which file started a given run was not always recorded) |
| `..._20261217_242490ff.py` | scan order of the controls |
| `..._20261217_d37edcc7.py` | `F1` |
| `..._20261218_d7b61d9b.py` | `G1` and its scan order (`..._408c9a51_dijalankan.py` is the same notebook as saved after a run) |
| `paper2_e10_lr_g1_molab__20261222_3a7fe730.py` | learning-rate search, `G1` |
| `paper2_fase16_swrdv4_molab__20261129_7dd41c3f.py` | SWRD, `B2` and `P1` (`..._9341aea2_cache.py`: earlier version, its runs were stopped for lack of memory; `..._adbd7e26.py`: correction in how result files are joined) |
| `paper2_fase16g1_swrdv4_molab__20261221_9d9f680e.py` | SWRD, `G1` |
| `paper2_fase5c2_latensi_g1_t4__dijalankan.ipynb` | latency and operator profile |
| `paper2_memori_t4_v3__dijalankan.ipynb`, `paper2_memori_t4_kontrol__dijalankan.ipynb` | peak memory, and the memory controls |
| `paper2_fase5b_*`, `paper2_fase5c_latensi_*`, `paper2_memori_t4__*`, `paper2_memori_t4_v2__*` | earlier sessions that failed or did not meet the conditions fixed for the measurement; not used, kept for the record |

## Known limits

- Checkpoints and images are not included.
- `swrd/build_swrd_tiles_v4.py` needs the official SWRD release, `swrd/swrd_split_v1.csv`, and
  `swrd_audit2_crop_inventory.csv`, which `swrd/swrd_audit2.py` writes. It produces two splits of the same windows; the
  paper uses the random one (`_acak`), given in the column `split_acak` of `swrd/swrd_windows_manifest.csv`.
- Training is not bit-exactly reproducible, because the backward pass of `grid_sample` has no deterministic CUDA version.
