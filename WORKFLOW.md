# Workflow Solusi TrafficFlowBench

Dokumen ini mencatat urutan eksperimen historis. Untuk hasil dan cara reproduksi
terakhir, mulai dari `README.md` dan `experiments/FINAL_V6.md`. Kontrak evaluator
resmi tetap menjadi sumber kebenaran.

## Implementasi dan hasil saat ini

Submission V6 yang dilaporkan tim memperoleh Public LB **0.86571**. Baseline
reproduksi public V20 sebelumnya memperoleh **0.86518**. Lihat
`experiments/FINAL_V6.md` untuk ruang lingkup revisi dan keterbatasannya.
Pembahasan V4/advanced di bawah adalah riwayat workflow.

Baseline dan eksperimen lanjutan telah diimplementasikan pada `src/solution/`.
Kandidat lanjutan: residual LightGBM + proyeksi konservasi Task 1, GBDT terpisah
onset/ongoing Task 2, dan non-negative ridge Task 4. Task 3 membaca output Task 1.
Lihat `experiments/ADVANCED_RESULTS.md` untuk hasil dan keputusan stage gate;
`experiments/RESULTS.md` menyimpan baseline historis.

Task 2 diperbarui setelah klarifikasi organizer: history mencakup `T-60` hingga
`T` (13 slot), dengan observasi tambahan dari mainline masked yang difilter
`timestamp <= T`. Onset hanya diprediksi pada `T+30`; lima horizon sebelumnya
nol. Runner memakai cache baru `queue-v4`, sehingga cache `queue-v3` tidak
digunakan kembali dengan fitur yang berbeda.

Hasil revisi dan lokasi submission terbaru: `experiments/TASK2_V4_RESULTS.md`.

Untuk mengulang revisi Task 2 saja, gunakan artifact root baru. Contoh berikut
menggunakan `task2-v4-new`; Task 1/4 diambil dari run `advanced` yang telah
diverifikasi. Perintah terakhir menghasilkan submission lengkap beserta audit
horizon, checksum input, provenance source, dan verifikasi pembacaan ulang.

```powershell
rtk py -3.14 src/solution/queue_learning.py --release-root D:/TrafficFlowBench/release/kaggle_public --output D:/TrafficFlowBench/artifacts/competition-solution/task2-v4-new/queue-v4 --stage prepare
rtk py -3.14 src/solution/queue_learning.py --release-root D:/TrafficFlowBench/release/kaggle_public --output D:/TrafficFlowBench/artifacts/competition-solution/task2-v4-new/queue-v4 --stage train --baseline-root D:/TrafficFlowBench/artifacts/competition-solution/advanced/queue-v3
rtk py -3.14 src/solution/queue_learning.py --release-root D:/TrafficFlowBench/release/kaggle_public --output D:/TrafficFlowBench/artifacts/competition-solution/task2-v4-new/queue-v4 --stage build --submission D:/TrafficFlowBench/artifacts/competition-solution/task2-v4-new/queue-v4/queue_final.csv
rtk py -3.14 src/solution/refresh_queue_submission.py --release-root D:/TrafficFlowBench/release/kaggle_public --previous-root D:/TrafficFlowBench/artifacts/competition-solution/advanced --artifact-root D:/TrafficFlowBench/artifacts/competition-solution/task2-v4-new
```

Pembanding memakai model holdout lama (`models.pkl`), bukan model final yang
sudah dilatih pada Januari-Februari. Semua kandidat dinilai pada window baru
yang sama. Nilai ini tetap pseudo-IoU; tidak setara dengan Public LB.

Reproduksi eksperimen lanjutan pada folder output baru:

```powershell
rtk py -3.14 -m pip install -r requirements-tcn.txt
rtk py -3.14 -m unittest discover -s tests -v
rtk py -3.14 src/solution/run_advanced.py `
  --release-root D:/TrafficFlowBench/release/kaggle_public `
  --artifact-root D:/TrafficFlowBench/artifacts/competition-solution/advanced-new
```

Torch hanya diperlukan untuk screening TCN; GBDT, proyeksi, ODME, dan packaging
cukup `requirements-advanced.txt`. Run tercatat memakai Torch 2.11.0+cu126 pada
RTX 3050; CPU juga didukung. Runner menyediakan stage `state`, `queue`, `physics`,
`odme`, `tcn`, `screen`, `evaluate`, `build`, `package`; default `all` berurutan.
Provenance stage dan output final menolak overwrite. Jika stage gagal, periksa
artefak parsial; gunakan folder baru untuk pengulangan penuh. Runner tidak
melakukan upload. Artefak run selesai berada di direktori `advanced/`.

Reproduksi pada folder output baru:

```powershell
py -3.14 -m unittest discover -s tests -v
py -3.14 src/solution/evaluate_holdout.py `
  --release-root D:/TrafficFlowBench/release/kaggle_public `
  --output D:/TrafficFlowBench/artifacts/competition-solution/holdout-new
py -3.14 src/solution/run_pipeline.py `
  --release-root D:/TrafficFlowBench/release/kaggle_public `
  --artifact-root D:/TrafficFlowBench/artifacts/competition-solution/run-new
```

Runner mendukung `--stage state|queue|odme|package|all` dan menolak overwrite
artefak final. Artefak provenance menyimpan hash source, versi dependency, Git
HEAD, dan status perubahan. Upload Kaggle merupakan tindakan terpisah.

## Keputusan tetap

- Data dibaca dari `D:\TrafficFlowBench\release\kaggle_public` dan tidak diubah.
- Artefak besar ditulis ke `D:\TrafficFlowBench\artifacts\competition-solution`,
  bukan ke Git.
- Pengembangan memakai `train`; `validation` dan `private` hanya untuk membuat
  submission. Task 1 divalidasi dengan holdout hari dari `train`.
- Urutan investasi: Task 1+3, Task 4, lalu Task 2.
- Nilai kosong ramp berarti tidak tersedia, bukan nol.
- Prediksi hanya mengganti sel target yang tercantum pada template resmi.
- Skor Task 3 lokal tidak dipakai untuk memilih model karena boundary truth
  tidak dirilis.

Bobot total mendukung urutan itu: Task 1 dan Task 3 memakai output yang sama dan
bernilai 0.50, Task 4 bernilai 0.20 dan memiliki solver convex kuat, sedangkan
Task 2 bernilai 0.30 tetapi membutuhkan pseudo-label lokal.

## Worktree

```text
D:\TrafficFlowBench\worktrees\competition-solution
|-- WORKFLOW.md                  rencana dan stage gate
|-- config/
|   |-- solution_plan.json       keputusan eksperimen yang stabil
|   `-- solution.local.json      override lokal, diabaikan Git
|-- docs/                        spesifikasi resmi
|-- experiments/
|   |-- README.md                aturan pencatatan eksperimen
|   `-- ledger.csv               indeks hasil kecil, dilacak Git
|-- scripts/
|   `-- preflight.ps1            cek data dan environment
`-- src/
    |-- task1/ ... task4/        baseline/evaluator resmi
    `-- solution/                predictor, eksperimen, validasi, packaging
```

Folder `src/solution/` berisi predictor Task 1, evaluator holdout, solver Task 4,
packager ketat, dan runner pipeline. Unit test berada di `tests/`.

## Stage 0 - reproduksi baseline

Jalankan pemeriksaan awal:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/preflight.ps1
```

Smoke test Task 1 pada satu koridor:

```powershell
$rel = 'D:\TrafficFlowBench\release\kaggle_public'
$out = 'D:\TrafficFlowBench\artifacts\competition-solution\baseline-smoke'
$python = 'py'
New-Item -ItemType Directory -Force -Path $out | Out-Null

& $python -3.14 src/task1/build_task1_baseline_submission.py `
  --release-root $rel --split train --panel D12_I5_N `
  --output "$out\state_train_D12_I5_N.csv"

& $python -3.14 src/task1/score_task1.py `
  --submission "$out\state_train_D12_I5_N.csv" `
  --release-root $rel --split train --panel D12_I5_N `
  --output "$out\task1_score.csv"
```

Gate: command selesai, jumlah target lengkap, dan skor mendekati baseline resmi
`S_state = 0.6252` untuk `D12_I5_N`. Selisih harus dijelaskan sebelum lanjut.

## Stage 1 - Task 1 dan fondasi Task 3

Bangun kandidat secara bertahap:

1. Historical median per `weekday x time-of-day x link`.
2. Interpolasi temporal dua arah dan fitur upstream/downstream.
3. LightGBM atau CatBoost untuk memprediksi residual speed dan flow per lane.
4. Blend berdasarkan error out-of-fold per `mask regime x gap length x congestion`.
5. Clip fisik ringan: speed masuk akal, flow non-negatif dan capacity-aware.

Validasi wajib berbasis hari, bukan baris:

- rolling-month holdout;
- incident-like-day holdout;
- leave-one-corridor-family-out sebagai cek transfer.

Catat `S_state`, RMSE speed, RMSE flow/lane, hasil per R1/R2/R3, subset macet,
dan residual konservasi. Gate P0: mengalahkan historical mean pada rerata koridor
dan tidak menurunkan satu regime secara besar. Setelah P0 stabil, uji LATC/GRIN
sebagai model kedua. ImputeFormer, diffusion, dan PINN penuh tetap P2/P3.

## Stage 2 - koreksi fisik Task 1/3

Tambahkan fundamental diagram dan konservasi sebagai fitur, loss, atau proyeksi
pascaprediksi. Perubahan harus minimal terhadap prediksi Stage 1.

Dashboard lokal:

- pelanggaran fundamental diagram per link dan regime;
- residual konservasi pada transisi dengan komponen tersedia;
- proporsi flow di bawah low-flow guard;
- perubahan `S_state` sesudah proyeksi.

Gate: proxy fisik membaik konsisten dan `S_state` tidak turun lebih dari toleransi
yang ditetapkan di `config/solution_plan.json`. Jangan mengoptimalkan angka
`score_task3.py` lokal.

## Stage 3 - Task 4

Mulai dari ridge-NNLS resmi. Lalu sweep regularisasi untuk:

1. weighted NNLS/QP;
2. penalti KL/entropi terhadap weak prior;
3. penalti marginal origin/destination;
4. blend dua solusi convex bila count fit dan stability saling melengkapi.

Pilih konfigurasi memakai count residual, prior deviation, destination marginal,
dan stabilitas terhadap perturbasi count. Karena nullity besar, count fit saja
tidak cukup. Gate: `S_link` tidak memburuk dan solusi tetap stabil/non-negatif.

## Stage 4 - Task 2

Buat pseudo-benchmark dari `train`: ambil origin paling awal yang valid per hari
dan kondisi, setiap dua hari. Jadi origin dalam kondisi yang sama terpisah
lebih dari enam jam. Pisahkan model `queue_onset` dan `queue_ongoing`. Untuk
onset, pastikan queue pertama di horizon muncul tepat pada `T+30`, lalu latih
hanya target horizon keenam. History fitur hanya memakai data rilis hingga `T`;
rolling median terpusat hanya boleh digunakan sebagai pseudo-label.

Urutan kandidat:

1. persistence resmi;
2. GBDT memakai speed ratio, slope, durasi queue, posisi link, ramp, dan tetangga;
3. TCN/STGCN/Graph WaveNet hanya bila GBDT sudah stabil;
4. threshold per kondisi dan horizon, lalu structured decoding dengan batas
   propagasi shockwave dan kontinuitas spasial.

Gate: IoU per-window meningkat pada beberapa definisi pseudo-label, bukan hanya
satu public leaderboard submission.

## Stage 5 - ensemble dan submission

Bekukan kode dan parameter sebelum membuat output `validation` dan `private`.
Bangun kedua split untuk Task 1, Task 2, dan Task 4, gabungkan per task, lalu pakai
`src/merge_submissions.py`. Verifikasi:

- semua key persis sama dengan `submission_key.csv`;
- tidak ada duplikat, NaN, infinite, atau flow negatif;
- nilai observed non-target tidak ikut ditulis;
- baris akhir berjumlah 6,980,503;
- commit SHA, config, seed, dan checksum submission masuk ledger.

Submission Kaggle hanya dilakukan setelah gate lokal lolos. Public leaderboard
dipakai sebagai cek generalisasi, bukan sebagai target tuning berulang.

## Stop condition

Hentikan eksperimen model bila tidak mengalahkan kandidat aktif pada minimal dua
skema holdout atau bila kenaikan hanya berasal dari satu koridor. Prioritaskan
reproduksibilitas submission dibanding menambah keluarga model baru.
