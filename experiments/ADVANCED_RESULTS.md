# Hasil eksperimen lanjutan TrafficFlowBench

Catatan 11 Oktober 2026: Task 2 dan submission pada laporan ini adalah run V3
historis. Revisi terbaru beserta perbandingan window yang sama ada di
`TASK2_V4_RESULTS.md`; submission yang direkomendasikan sekarang berada di
`D:/TrafficFlowBench/artifacts/competition-solution/task2-v4/submission.csv`.
Hasil Task 1/3/4 di bawah tetap berlaku.

## Keputusan

Run: `D:/TrafficFlowBench/artifacts/competition-solution/advanced/`.
Branch: `codex/competition-solution`; baseline HEAD `c88cddf`, perubahan lokal
belum di-commit. Data release tidak diubah. Tidak ada upload Kaggle.

Submission final: `advanced/submission.csv`, ukuran 409.882.227 byte.
**6.980.503 baris**: state 6.735.795, queue 174.000, ODME 70.708. Semua key
lengkap, urutan sama persis dengan sample resmi, tidak ada nilai non-finite
atau negatif, queue binary. CSV dibaca ulang; checksum sama dengan packager.

SHA-256: `64f25ed496ed0219bc09bd611822fbbc0050953aa5f6cc95562ef7bb6e019b8e`.

Bukti: `submission.verification.json`, `submission.readback.json`,
`active_artifacts.json`, dan `advanced-package.provenance.json`. Enam belas
unit test lulus; seluruh 19 file Python solusi/test berhasil dikompilasi.
Tes meliputi cutoff fitting, urutan topologi, persamaan konservasi, target-only
projection, missing ramp, masked queue labels, macro panel weighting, KL,
NNLS parity, penolakan key hilang, serta readback dengan urutan salah.

- Task 1: residual LightGBM, dilanjutkan koreksi konservasi flow target saja.
- Task 2: dua GBDT untuk onset dan ongoing; threshold 0.30 dan 0.60.
- Task 3: memakai output Task 1; proxy fisik bukan skor resmi.
- Task 4: ridge non-negatif lambda 0.05 dipertahankan setelah delapan ablation.

Semua eksperimen inti yang direncanakan sudah dijalankan. Ini bukan klaim semua
arsitektur/paper telah diimplementasikan. LATC/GRIN, STGNN, diffusion, dan PINN
penuh tidak dijalankan: screening low-rank/TCN tidak melewati gate promosi,
sehingga pencarian arsitektur dihentikan sesuai stop condition workflow.

## Task 1: pemisahan fitting, pemilihan, dan pengujian

Profil historis hanya memakai Juni-September 2030. Residual GBDT awal dilatih
pada Oktober-November: 610.000 target sampel. Desember: 310.000 target untuk
memilih bobot blend dari 0, 0.5, 1; bobot 1 menang. Januari-Februari:
590.000 target sampel untuk pengujian. Total cache: 1.510.000 target,
1.000 per panel-hari, seed 2026. Fitur memakai masked input, bukan truth target.

Dua regressor LightGBM: 180 trees, 31 leaves, learning rate 0.05, minimum 100
samples/leaf, lambda 5. Flow dimodelkan per lane. Fitur mencakup interpolasi,
observasi sebelum/sesudah gap, jarak gap, tetangga topologi, waktu, kapasitas,
jumlah lane, panjang link, dan mask regime. Dua arah waktu sah untuk rekonstruksi
Task 1; Task 2 tetap hanya memakai history sebelum forecast origin.

| Pengujian sampel | Januari | Februari |
|---|---:|---:|
| Interpolasi, profil sebelum Oktober | 0.905183 | 0.905303 |
| GBDT statis | 0.927576 | 0.927718 |
| Rolling refit residual | 0.927960 | 0.928511 |
| Leave-family-out residual | 0.925321 | 0.925424 |
| Incident-like, interpolasi | 0.896294 | 0.894576 |
| Incident-like, GBDT | 0.920327 | 0.916418 |

GBDT statis meningkat pada 60/60 grup panel-bulan-regime; kenaikan minimum
0.008086. Rolling refit Januari memakai residual sebelum Januari; Februari
memakai residual sebelum Februari. Tidak ada baris bulan pengujian pada fitting
masing-masing model tersebut.

Leave-family-out mengecualikan seluruh sampel residual keluarga tersebut,
tetapi mempertahankan profil historis lokal sebelum Oktober. Jadi ini uji
transfer residual learner dengan kalibrasi lokal, **bukan zero-shot cold start**.
Incident-like berarti hari pada kuartil teratas proporsi kemacetan per panel;
truth dipakai hanya untuk mendefinisikan slice evaluasi, bukan fitur/seleksi.

Model output final di-refit pada seluruh sampel Oktober-Februari setelah
keputusan parameter. Skor holdout berasal dari model statis terpisah, bukan
model refit yang sudah melihat target Januari-Februari.

### Validasi seluruh target

Evaluasi lengkap selesai pada **7.089.289 target** template Januari-Februari,
bukan hanya sampel fitting. Formula Task 1 dan macro regime/panel digunakan;
lima keluarga masing-masing memiliki dua panel, sehingga macro panel setara
dengan macro keluarga pada run lengkap ini.

| Bulan | Interpolasi | GBDT + konservasi |
|---|---:|---:|
| Januari 2031 | 0.904234 | 0.926293 |
| Februari 2031 | 0.906247 | 0.928271 |

Seluruh 60 grup panel-bulan-regime meningkat; kenaikan minimum 0.008479.
RMSE pooled per target (berbeda agregasi dari S_state): speed Januari
3.248162 -> 2.249327 km/h, Februari 3.188968 -> 2.190484 km/h; flow/lane
Januari 41.666952 -> 38.193132 veh/h/lane, Februari 40.999718 -> 37.601183.

Hasil lengkap: `ensemble/evaluate_summary.csv`; detail per panel/bulan/regime:
`ensemble/evaluate_metrics.csv`.
Baseline pembanding lanjutan mempunyai cutoff profil sebelum Oktober;
baseline historis pada `RESULTS.md` mempunyai cutoff sebelum Januari, sehingga
angka baseline kedua laporan tidak boleh dianggap run yang sama.

## Low-rank dan koreksi fisik

Screening: tanggal 01, 08, 15, 22 pada Desember-Februari, sepuluh panel
(120 panel-hari). Desember saja memilih kandidat. Kandidat: soft fundamental
diagram projection, konservasi, rank-8 SVD blend 20%, serta kombinasi setelah
GBDT. SVD sederhana ini bukan implementasi LATC atau GRIN.

| Kandidat setelah GBDT, kalibrasi Desember | S_state | FD proxy | Conservation proxy |
|---|---:|---:|---:|
| GBDT | 0.929534 | 0.011724 | 0.016294 |
| GBDT + konservasi | 0.929564 | 0.011723 | 0.016142 |
| GBDT + rank-8 | 0.931821 | 0.011781 | 0.015906 |
| GBDT + rank-8 + konservasi | 0.931843 | 0.011781 | 0.015764 |

Gate: S_state tidak turun >0.005; kedua proxy fisik tidak memburuk >0.1%
terhadap GBDT. Low-rank meningkatkan S_state tetapi memperburuk FD proxy
sekitar 0.49%, jadi tidak dipromosikan. Konservasi dipilih; manfaat S_state
kecil, tujuan utamanya menurunkan residual tanpa merusak rekonstruksi.

Proyeksi memakai sparse least squares dengan regularisasi 0.1, perubahan flow
dibatasi 5%, hanya target boleh berubah. Transisi tanpa ramp yang dibutuhkan
diabaikan, bukan diisi ramp nol. Boundary flow diinferensikan dari state
tetangga; ini bukan boundary truth resmi. Karena itu tidak ada klaim kenaikan
S_physics resmi. Screening awal `physics/` memakai operator baseline untuk
ablation; gate final `ensemble/` membangun ulang operator per kandidat.
`physics/metrics.csv` juga mencatat low-flow share dan jumlah transisi valid.

## Task 2: pseudo-benchmark dan TCN

Window history 12 slot sebelum origin; horizon 6 slot sesudah origin. Pseudo
truth: rolling median terpusat 3 slot dari speed/free-speed, minimum dua
observasi; tidak masuk fitur history. Nilai future hilang dikeluarkan dari
loss/IoU; coverage window minimal 70%. History dengan pct_observed <75 menjadi
missing. Origin acak berseed dicari tiap dua hari, antar-window minimal 6 jam,
sesuai kondisi onset/ongoing dan adanya queue pada horizon.

1.106 fitting windows sebelum Desember (644 onset, 462 ongoing), 182 kalibrasi
Desember, 360 test Januari-Februari. Evaluasi: rerata window dalam grup
panel/kondisi, lalu bobot setara kondisi yang tersedia dan panel. Beberapa grup
tidak tersedia, termasuk ongoing D7_I10_W pada Januari; tidak diisi skor nol.
Skor ini tetap proxy, bukan reproduksi label/score resmi yang disembunyikan.

GBDT: 150 trees, 23 leaves, learning rate 0.05, minimum 80 samples/leaf, lambda
5. Fitur history ratio speed/flow, slope, missingness, tetangga, posisi, waktu,
kapasitas, free speed, horizon. Kalibrasi menguji threshold dan smoothing
spasial pada definisi queue 0.55/0.60/0.65. Raw decoding menang.

| Bulan / pseudo threshold | Persistence | GBDT |
|---|---:|---:|
| Januari / 0.55 | 0.309414 | 0.632092 |
| Januari / 0.60 | 0.257933 | 0.640415 |
| Januari / 0.65 | 0.258452 | 0.648194 |
| Februari / 0.55 | 0.290469 | 0.584386 |
| Februari / 0.60 | 0.263962 | 0.580764 |
| Februari / 0.65 | 0.266684 | 0.593556 |

Kenaikan bukan universal: ongoing D7_I10_W Februari sedikit turun pada rerata
threshold (0.137931 menjadi 0.114286); semua grup lainnya meningkat. Tidak
mengubah threshold berdasarkan kelemahan test tersebut. Final GBDT di-refit
pada seluruh pseudo windows; threshold tetap hasil Desember.

TCN kecil juga diuji: dua temporal convolution 24 channel, hidden head 32,
6 epoch per kondisi, masked BCE, seed 2026. Gate promosi: IoU kalibrasi melebihi
GBDT sekurangnya 0.02. Hasil dan keputusan berada di `tcn/selection.json`.
IoU kalibrasi TCN onset 0.019204 vs GBDT 0.502778; ongoing 0.658509 vs 0.706981.
Test TCN threshold pseudo 0.60: Januari 0.300934, Februari 0.298316.
Kedua kondisi ditolak; ini hasil satu screening terbatas, bukan kesimpulan
bahwa seluruh keluarga TCN selalu lebih buruk. Structured smoothing sudah
diuji dan ditolak; constraint shockwave eksplisit tidak diimplementasikan.

Cache `queue/` dan `queue-v2/` adalah prototipe superseded, bukan hasil final.
`queue-v3/queue_final.csv` adalah output aktif; `queue-v3/queue.csv` mendahului
perbaikan bobot evaluasi. Hanya file aktif masuk packager.

## Task 4: delapan regularizer

Train-only selection, sepuluh panel, tiga perturbasi count Gaussian dengan
std relatif 1%, seed 2026. Total 80 solusi nominal + 240 solusi perturbasi.
Semua metode menghasilkan solusi; gate promosi membutuhkan count error
<=baseline+1e-5 serta perbaikan stability minimal 20%.

| Metode | Relative count error | Relative flow instability |
|---|---:|---:|
| Ridge 0.005 | 0.0000065 | 0.040641 |
| Ridge 0.05 | 0.0000651 | 0.040472 |
| Ridge 0.5 | 0.0006221 | 0.038907 |
| Ridge 5 | 0.0048334 | 0.029465 |
| Weighted ridge | 0.0000651 | 0.040477 |
| KL prior | 0.0000106 | 0.037954 |
| Origin/destination marginal penalty | 0.0003100 | 0.035187 |
| Ridge/KL blend 50:50 | 0.0000373 | 0.038909 |

Tidak ada alternatif melewati kedua gate; ridge 0.05 tetap dipakai. Ridge 5
lebih stabil tetapi merusak count fit. KL memberi count fit lebih baik tetapi
kenaikan stabilitas belum mencapai batas promosi.

Output baru diperiksa evaluator resmi: S_link validation 0.999939, private
0.999923. S_link hanya 25% skor Task 4; S_ODME penuh tidak diketahui karena
path-flow truth disembunyikan. Prior deviation tersedia di `odme/summary.csv`.

## Reproduksi dan batas klaim

Jalankan `src/solution/run_advanced.py` pada folder baru, lihat `WORKFLOW.md`.
Dependency utama: LightGBM 4.6.0, scikit-learn 1.9.0; Torch 2.11.0+cu126 hanya
untuk TCN. Proses seleksi dan build tidak membaca hidden labels validation/
private. Input split tersebut dipakai hanya untuk menghasilkan prediksi.

Simpan provenance source/dependency dan checksum output. Hash source final
menandai implementasi final; jangan menafsirkannya sebagai snapshot perintah
prototipe terdahulu. Gunakan fresh output root untuk reproduksi seeded sampling;
melanjutkan cache preparation parsial tidak dijamin menghasilkan sampel identik.

Skor total dan ranking lomba belum diketahui. Angka lokal tidak dapat dijumlah
menjadi prediksi leaderboard karena label Task 2, boundary Task 3, dan truth
ODME tidak tersedia. Upload adalah langkah eksternal terpisah.
