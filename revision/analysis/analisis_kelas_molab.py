"""Tabel per kelas revisi (Section V-A): B2, G1, P1 molab, steel-pipe, seed 1-7, ulang 1. Deskriptif, tanpa uji.

Sumber (Drive demamba-yolowd/molab_paper2): per_class_results_gridfix_molab.csv (B2, P1) dan
per_class_results_gridfix_molab_d1.csv (G1). Checkpoint best.pt, split val resmi (682 citra).
Semua run = 7 seed, run kolaps memakai checkpoint terbaiknya; terlatih = tanpa run KOLAPS (P1 seed 4 dan 7).
Selisih berpasangan per seed. Pemeriksaan: rerata 8 kelas = baris ALL per run; rerata ALL = tabel1_revisi_uji.csv.
Pemakaian: python3 -I analisis_kelas_molab.py <molab.csv> <molab_d1.csv> <tabel1_revisi_uji.csv> [keluaran.csv]
"""
import csv
import statistics as st
import sys

KELAS = ["air-hole", "bite-edge", "broken-arc", "crack", "hollow-bead", "overlap", "slag-inclusion", "unfused"]
SEEDS = range(1, 8)
UKURAN = ("mAP50_95", "mAP50")


def muat(path, model):
    d, kolaps = {}, set()
    for r in csv.DictReader(open(path, newline="")):
        if r["model"] not in model or r["ulang"] != "1":
            continue
        assert "lr0.002" in r["ckpt_path"], r["ckpt_path"]
        k = (r["model"], int(r["seed"]), r["class_naskah"])
        assert k not in d, f"ganda: {k}"
        d[k] = {u: float(r[u]) for u in UKURAN}
        if r["status_latih"] == "KOLAPS":
            kolaps.add(k[:2])
    return d, kolaps


def main():
    d, kol = muat(sys.argv[1], {"B2", "P1"})
    d2, kol2 = muat(sys.argv[2], {"G1"})
    d.update(d2)
    kol |= kol2
    assert kol == {("P1", 4), ("P1", 7)}, kol
    assert len(d) == 3 * 7 * 9, len(d)
    for m in ("B2", "G1", "P1"):
        for s in SEEDS:
            for u in UKURAN:
                assert abs(st.mean(d[m, s, k][u] for k in KELAS) - d[m, s, "ALL"][u]) < 1e-6, (m, s, u)
    acuan = {r["model"]: r for r in csv.DictReader(open(sys.argv[3])) if r["bagian"] == "model"}
    for m in ("B2", "G1", "P1"):
        for u in UKURAN:
            x = [d[m, s, "ALL"][u] for s in SEEDS]
            assert abs(st.mean(x) - float(acuan[m][f"{u}_itt_mean"])) < 1e-5, (m, u)
            assert abs(st.stdev(x) - float(acuan[m][f"{u}_itt_sd"])) < 1e-5, (m, u)
    print("cek: 189 baris lengkap, rerata kelas = ALL, ALL = Table 1")

    sehat = [s for s in SEEDS if ("P1", s) not in kol]
    baris = []
    for u in UKURAN:
        print(f"\n== {u} ==")
        for k in KELAS + ["ALL"]:
            v = {m: [d[m, s, k][u] for s in SEEDS] for m in ("B2", "G1", "P1")}
            p5 = [d["P1", s, k][u] for s in sehat]
            r = {"ukuran": u, "kelas": k}
            for m in v:
                r[f"{m}_mean"], r[f"{m}_sd"] = st.mean(v[m]), st.stdev(v[m])
            r["P1_terlatih_mean"], r["P1_terlatih_sd"] = st.mean(p5), st.stdev(p5)
            for nama, a, b, ss in (("G1-B2", "G1", "B2", SEEDS), ("P1-B2", "P1", "B2", SEEDS),
                                   ("P1-B2_terlatih", "P1", "B2", sehat)):
                dl = [d[a, s, k][u] - d[b, s, k][u] for s in ss]
                r[f"{nama}_delta"], r[f"{nama}_sd"] = st.mean(dl), st.stdev(dl)
                r[f"{nama}_positif"] = sum(x > 0 for x in dl)
            baris.append(r)
            print(f"{k:15s} B2 {r['B2_mean']:.4f}±{r['B2_sd']:.4f} G1 {r['G1_mean']:.4f}±{r['G1_sd']:.4f} "
                  f"P1 {r['P1_mean']:.4f}±{r['P1_sd']:.4f} P1sehat {r['P1_terlatih_mean']:.4f}±{r['P1_terlatih_sd']:.4f} | "
                  f"G1-B2 {r['G1-B2_delta']:+.4f} (sd {r['G1-B2_sd']:.4f}) {r['G1-B2_positif']}/7 | "
                  f"P1-B2 {r['P1-B2_delta']:+.4f} {r['P1-B2_positif']}/7 | "
                  f"sehat {r['P1-B2_terlatih_delta']:+.4f} {r['P1-B2_terlatih_positif']}/5")
    if len(sys.argv) > 4:
        with open(sys.argv[4], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(baris[0]))
            w.writeheader()
            w.writerows(baris)


if __name__ == "__main__":
    main()
