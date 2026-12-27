"""Variasi urutan scan G1 antar-citra (Section V-B), deskriptif, pasca-hasil.

Sumber: p2gf_kirim_jalur_d1.zip mode jalur ["G1"] (Drive molab_paper2/kirim, 21 Des 2026), per_citra/*.csv.
Semua peta fitur blok 0 berukuran sama, jadi perpindahan rerata yang berbeda berarti urutannya berbeda.
Sebaliknya tidak berlaku, jadi jumlah nilai unik adalah batas bawah jumlah urutan yang berbeda.
Tidak menguji apakah urutan mengikuti isi citra. Pemakaian: python3 analisis_variasi_antarcitra_g1.py <zip>
"""
import csv
import io
import sys
import zipfile

z = zipfile.ZipFile(sys.argv[1])
berkas = sorted(n for n in z.namelist() if "/per_citra/" in n and n.endswith(".csv"))
assert len(berkas) == 7, berkas
for n in berkas:
    r = [x for x in csv.DictReader(io.TextIOWrapper(z.open(n))) if x["blok"] == "0"]
    assert len(r) == 682 and {x["model"] for x in r} == {"G1"}
    assert {(x["H"], x["W"]) for x in r} == {("120", "168")}
    b = [float(x["disp_rerata"]) / 168 for x in r]
    print(f"seed {r[0]['seed']}: nilai unik {len({x['disp_rerata'] for x in r})}/682, "
          f"baris min {min(b):.2f} maks {max(b):.2f}")
