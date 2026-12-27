"""Table 1 revisi (Section V-A): B2, P1, G1 molab, steel-pipe, seed 1-7, ulang 1.

Sumber: runs_molab.csv (B2, P1; bangun_data_dashboard.py) dan d1_runs.csv (G1; bangun_data_d1.py).
Ukuran: mAP50-95 dan mAP50 val, checkpoint terbaik (best.pt). Kolaps = status_latih KOLAPS.
ITT = semua 7 seed (run kolaps memakai checkpoint terbaiknya); per-protokol = seed tempat kedua model sehat.
Uji: t berpasangan, Wilcoxon bertanda eksak (scipy, two-sided), CI95 t berpasangan, Fisher eksak untuk kolaps.
Pemakaian: python3 -I analisis_tabel1_revisi.py runs_molab.csv d1_runs.csv [keluaran.csv]
"""
import csv
import sys

import numpy as np
from scipy import stats

MODEL = ["B2", "P1", "G1"]
PASANGAN = [("G1", "B2"), ("P1", "B2"), ("G1", "P1")]
UKURAN = ["mAP50_95", "mAP50"]


def muat(path, model_diambil, syarat_ulang):
    d = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] not in model_diambil:
                continue
            if syarat_ulang and r.get("ulang", "1") != "1":
                continue
            if r.get("run_mode", "utama") != "utama":
                continue
            s = int(r["seed"])
            kunci = (r["model"], s)
            assert kunci not in d, f"ganda: {kunci}"
            assert r["epoch_tercatat"] == "150", r["run"]
            d[kunci] = {"kolaps": r["status_latih"] == "KOLAPS",
                        **{u: float(r[u]) for u in UKURAN}, "run": r["run"]}
    return d


def ringkas(x):
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1), len(x)


def uji(a, b):
    dlt = np.asarray(a) - np.asarray(b)
    n = len(dlt)
    m, sd = dlt.mean(), dlt.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    p_t = stats.ttest_rel(a, b).pvalue
    p_w = stats.wilcoxon(a, b, method="exact").pvalue
    return dict(n=n, delta=m, sd=sd, ci_lo=m - h, ci_hi=m + h, p_t=p_t, p_w=p_w,
                positif=int((dlt > 0).sum()))


def main():
    runs = muat(sys.argv[1], {"B2", "P1"}, True)
    runs.update(muat(sys.argv[2], {"G1"}, False))
    seeds = list(range(1, 8))
    for m in MODEL:
        for s in seeds:
            assert (m, s) in runs, (m, s)
    baris = []
    print("== Per model (ITT, 7 seed) ==")
    for m in MODEL:
        kol = [s for s in seeds if runs[(m, s)]["kolaps"]]
        out = {"bagian": "model", "model": m, "kolaps": len(kol), "seed_kolaps": " ".join(map(str, kol))}
        for u in UKURAN:
            mean, sd, n = ringkas([runs[(m, s)][u] for s in seeds])
            meanp, sdp, np_ = ringkas([runs[(m, s)][u] for s in seeds if s not in kol])
            out.update({f"{u}_itt_mean": mean, f"{u}_itt_sd": sd,
                        f"{u}_pp_mean": meanp, f"{u}_pp_sd": sdp, f"{u}_pp_n": np_})
        print(f"{m}: mAP50-95 {out['mAP50_95_itt_mean']:.4f} ± {out['mAP50_95_itt_sd']:.4f} "
              f"(sehat {out['mAP50_95_pp_mean']:.4f} ± {out['mAP50_95_pp_sd']:.4f}, n={out['mAP50_95_pp_n']}); "
              f"mAP50 {out['mAP50_itt_mean']:.4f} ± {out['mAP50_itt_sd']:.4f}; kolaps {len(kol)}/7 {kol}")
        print("   per seed mAP50-95:", " ".join(f"{runs[(m, s)]['mAP50_95']:.4f}" for s in seeds))
        baris.append(out)
    print("\n== Perbandingan berpasangan ==")
    for a, b in PASANGAN:
        ka = {s for s in seeds if runs[(a, s)]["kolaps"]}
        kb = {s for s in seeds if runs[(b, s)]["kolaps"]}
        fisher = stats.fisher_exact([[len(ka), 7 - len(ka)], [len(kb), 7 - len(kb)]]).pvalue
        for analisis, ss in (("ITT", seeds), ("PP", [s for s in seeds if s not in ka | kb])):
            for u in UKURAN:
                r = uji([runs[(a, s)][u] for s in ss], [runs[(b, s)][u] for s in ss])
                r.update({"bagian": "uji", "model": f"{a}-{b}", "analisis": analisis, "ukuran": u,
                          "fisher_kolaps": fisher})
                baris.append(r)
                print(f"{a}-{b} {analisis} {u}: n={r['n']} Δ {r['delta']:+.4f} (sd {r['sd']:.4f}) "
                      f"CI95 [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] t p={r['p_t']:.4f} "
                      f"W p={r['p_w']:.4f} positif {r['positif']}/{r['n']}"
                      + (f"; Fisher kolaps p={fisher:.4f}" if analisis == "ITT" and u == "mAP50_95" else ""))
    if len(sys.argv) > 3:
        kolom = sorted({k for r in baris for k in r})
        with open(sys.argv[3], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=kolom)
            w.writeheader()
            w.writerows(baris)
        print("tulis", sys.argv[3])


if __name__ == "__main__":
    main()
