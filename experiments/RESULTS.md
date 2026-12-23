# Hasil baseline yang dapat direproduksi

## Artefak final terverifikasi

Submission: `D:/TrafficFlowBench/artifacts/competition-solution/p0-v2/submission.csv`.
Ukuran 409.857.755 byte; jumlah baris 6.980.503, terdiri dari 6.735.795 state,
174.000 queue, dan 70.708 ODME. Seluruh nilai finite dan non-negatif; queue
binary. Semua key terisi dan urutan persis mengikuti sample submission. File
CSV telah dibaca ulang setelah ditulis; checksum readback cocok dengan packager.

SHA-256: `a0d76d418c4814177eef6c1ab8ea4865652d873f5ef2a808b7a1c418b254d586`.

Sembilan unit test lulus, termasuk cutoff fitting, urutan topologi, NNLS parity,
penolakan key hilang, dan pembacaan ulang CSV dengan urutan salah. Preflight
lulus pada Python 3.14. Submission belum diunggah ke Kaggle.

## Task 1: validasi terpisah dari fitting

Fitting menggunakan 214 hari train, 2030-06-01 sampai 2030-12-31. Pengujian
menggunakan 59 hari berikutnya: Januari dan Februari 2031, pada seluruh 10 panel.
Sebanyak 7.089.289 target dinilai memakai key template resmi, formula Task 1,
dan agregasi regime, panel, serta keluarga koridor dengan bobot setara.

| Bulan holdout | Historical mean | Temporal residual | Space-time residual |
|---|---:|---:|---:|
| Januari 2031 | 0.715867 | 0.903040 | 0.909553 |
| Februari 2031 | 0.730306 | 0.905393 | 0.911636 |

Parameter interpolasi ditetapkan sebelum hasil holdout terlihat: temporal scale
6 slot, spatial scale 3 posisi topologi, spatial strength 0.35. Perbaikan terhadap
historical mean terjadi pada seluruh 60 kombinasi panel-bulan-regime; kenaikan
terkecil 0.013586. Kedua bulan menggunakan cutoff fitting yang sama; ini blocked
holdout dua bulan, bukan dua rolling refit atau leave-family-out validation.

Perbaikan penting terhadap prototipe awal:

- Profil fitting tidak membaca hari holdout.
- Tetangga spasial mengikuti `order_index` pada topologi resmi.
- Residual flow diinterpolasi per lane, lalu dikembalikan menjadi total veh/h.
- Prediksi dibuat dari masked input; truth dibaca sesudah prediksi hanya untuk
  menghitung error.
- Hanya target template yang dikeluarkan, termasuk pengecualian buffer Task 2.

Baseline resmi pada seluruh train D12_I5_N menghasilkan 0.625461. Prototipe
pertama menghasilkan 0.891218 pada domain train yang sama, tetapi keduanya
memakai profil in-sample; prototipe juga memakai urutan ID untuk interpolasi.
Angka tersebut hanya smoke test dan tidak menjadi bukti generalisasi. Model
submission memakai implementasi yang telah diperbaiki.

Artefak detail: `D:/TrafficFlowBench/artifacts/competition-solution/holdout-v2/`.
File `metrics.csv` berisi hasil per regime; `fit_manifest.json` menyimpan batas
fitting setiap panel. Tidak ada pemilihan parameter berdasarkan public leaderboard.

## Task 4: ridge dengan count pada split yang tepat

Solver meminimalkan `||Af-c||^2 + 0.05 ||f-b||^2`, dengan `f >= 0`.
Setiap split menggunakan count dan weak prior milik split tersebut. Link tanpa
pengukuran tidak diubah menjadi count nol. Departure token mengikuti template.

Formulasi dual membutuhkan satu variabel per measured link, sehingga seluruh
20 kasus panel-split selesai dalam 6-8 iterasi. Relative projected-gradient KKT
di bawah 1e-14 pada run ini. Unit test membandingkan solusi dengan NNLS langsung
pada kasus kecil yang memiliki constraint non-negatif aktif.

Evaluator resmi memberikan:

| Split | S_link |
|---|---:|
| validation | 0.999939 |
| private | 0.999923 |

S_link hanya 25% dari skor Task 4. Nilai S_ODME penuh tidak diketahui; inverse
problem tetap underdetermined dan kecocokan count tidak membuktikan path-flow
accuracy. File solver yang berhenti dini (`odme.csv`, `odme_complete.csv`) adalah
artefak gagal dan tidak dipakai. Pipeline memakai `odme_dual.csv`.

## Cakupan pipeline

- Task 1: space-time residual interpolation untuk validation dan private.
- Task 2: persistence resmi, masing-masing split 87.000 baris; IoU lokal resmi
  tidak dapat dihitung karena queue labels tidak dirilis.
- Task 3: tidak ada output terpisah. Belum ada proyeksi konservasi atau bukti
  peningkatan skor physics; nilai lokal fallback tidak dipakai memilih model.
- Task 4: non-negative ridge, 35.354 path per split.
- Packaging: seluruh key harus terisi; domain nilai dan urutan sample submission
  diperiksa; checksum final dicatat dalam verification JSON.

Kode dan laporan berada pada branch `codex/competition-solution`, belum
di-commit. Provenance menyimpan hash source agar kondisi run dapat ditelusuri.
Pipeline memakai CPU dan dependency resmi yang sudah terpasang.

## Tindak lanjut

Eksperimen tersebut sudah dijalankan pada tahap berikutnya: lihat
`ADVANCED_RESULTS.md`. Dokumen ini mempertahankan hasil baseline pertama;
submission lanjutan berada di direktori artefak `advanced/`.
