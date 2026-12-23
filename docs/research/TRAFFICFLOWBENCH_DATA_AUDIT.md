# Audit Data TrafficFlowBench

Release root: `D:\TrafficFlowBench\release\kaggle_public`

Audit membuka dan mendekode setiap record batch Parquet serta membaca setiap CSV secara chunked. Pemeriksaan ini mencakup seluruh payload, bukan hanya nama file atau metadata arsip.

## Ringkasan integritas

- File: 9,688
- Ukuran: 11.54 GiB
- Parquet: 9,434
- CSV: 240
- File gagal dibaca: 0

## Kelompok data

| Kelompok | File | Ukuran | Baris decoded | Schema |
|---|---:|---:|---:|---:|
| `mainline_masked/private/R1` | 103 | 129.33 MiB | 4,777,056 | 1 |
| `mainline_masked/private/R2` | 113 | 127.53 MiB | 5,253,408 | 1 |
| `mainline_masked/private/R3` | 84 | 68.19 MiB | 3,646,656 | 1 |
| `mainline_masked/train/R1` | 874 | 1.09 GiB | 40,694,112 | 1 |
| `mainline_masked/train/R2` | 938 | 1.00 GiB | 41,735,520 | 1 |
| `mainline_masked/train/R3` | 918 | 794.96 MiB | 42,032,160 | 1 |
| `mainline_masked/validation/R1` | 103 | 135.70 MiB | 4,983,552 | 1 |
| `mainline_masked/validation/R2` | 105 | 120.29 MiB | 4,985,280 | 1 |
| `mainline_masked/validation/R3` | 102 | 78.33 MiB | 4,164,192 | 1 |
| `mainline_truth/train` | 2,730 | 4.05 GiB | 124,461,792 | 1 |
| `network/fd_parameters.csv` | 10 | 88.86 KiB | 1,583 | 2 |
| `network/links.csv` | 10 | 51.78 KiB | 1,583 | 2 |
| `network/lwr_mainline_topology.csv` | 10 | 225.63 KiB | 1,583 | 1 |
| `network/path_link_incidence.csv` | 10 | 71.98 MiB | 3,915,981 | 1 |
| `network/path_set.csv` | 10 | 34.96 MiB | 35,354 | 1 |
| `network/ramp_attachment_map.csv` | 10 | 34.60 KiB | 972 | 1 |
| `network/synthetic_ramp_attachment_map.csv` | 10 | 34.60 KiB | 972 | 1 |
| `ramp_states/private` | 300 | 73.79 MiB | 8,398,080 | 1 |
| `ramp_states/train` | 2,730 | 670.53 MiB | 76,422,528 | 1 |
| `ramp_states/validation` | 310 | 76.26 MiB | 8,678,016 | 1 |
| `root/sample_submission.csv` | 1 | 145.33 MiB | 6,980,503 | 1 |
| `root/submission_key.csv` | 1 | 612.97 MiB | 6,980,503 | 1 |
| `task1/private/sample_submission_state.csv` | 10 | 199.87 MiB | 3,284,419 | 1 |
| `task1/train/sample_submission_state.csv` | 10 | 1.89 GiB | 31,783,763 | 1 |
| `task1/validation/sample_submission_state.csv` | 10 | 209.80 MiB | 3,451,376 | 1 |
| `task2/private/sample_submission_queue.csv` | 8 | 4.72 MiB | 87,000 | 1 |
| `task2/private/window_history.parquet` | 8 | 4.24 MiB | 174,000 | 1 |
| `task2/private/window_index.csv` | 8 | 15.97 KiB | 80 | 1 |
| `task2/train/sample_submission_queue.csv` | 8 | 4.56 MiB | 87,000 | 1 |
| `task2/train/window_history.parquet` | 8 | 4.23 MiB | 174,000 | 1 |
| `task2/train/window_index.csv` | 8 | 15.65 KiB | 80 | 1 |
| `task2/validation/sample_submission_queue.csv` | 8 | 4.97 MiB | 87,000 | 1 |
| `task2/validation/window_history.parquet` | 8 | 4.24 MiB | 174,000 | 1 |
| `task2/validation/window_index.csv` | 8 | 16.44 KiB | 80 | 1 |
| `task4/private/sample_submission_path_flow.csv` | 10 | 1.53 MiB | 35,354 | 1 |
| `task4/private/synthetic_link_counts.csv` | 10 | 55.63 KiB | 1,531 | 1 |
| `task4/private/synthetic_weak_prior.csv` | 10 | 2.01 MiB | 35,354 | 1 |
| `task4/train/sample_submission_path_flow.csv` | 10 | 1.46 MiB | 35,354 | 1 |
| `task4/train/synthetic_link_counts.csv` | 10 | 55.63 KiB | 1,531 | 1 |
| `task4/train/synthetic_weak_prior.csv` | 10 | 1.95 MiB | 35,354 | 1 |
| `task4/validation/sample_submission_path_flow.csv` | 10 | 1.63 MiB | 35,354 | 1 |
| `task4/validation/synthetic_link_counts.csv` | 10 | 55.60 KiB | 1,531 | 1 |
| `task4/validation/synthetic_weak_prior.csv` | 10 | 2.11 MiB | 35,354 | 1 |

## Panel

| Panel | File | Ukuran | Baris decoded |
|---|---:|---:|---:|
| `D12_I405_N` | 960 | 627.49 MiB | 22,987,842 |
| `D12_I405_S` | 960 | 329.53 MiB | 13,390,548 |
| `D12_I5_N` | 969 | 1.70 GiB | 62,719,781 |
| `D12_I5_S` | 969 | 720.78 MiB | 30,859,229 |
| `D7_I10_E` | 969 | 1.01 GiB | 40,670,711 |
| `D7_I10_W` | 969 | 789.93 MiB | 33,020,206 |
| `D7_I210_E` | 969 | 1.99 GiB | 69,099,036 |
| `D7_I210_W` | 969 | 615.70 MiB | 26,822,886 |
| `D7_I405_N` | 969 | 2.30 GiB | 80,849,928 |
| `D7_I405_S` | 969 | 811.47 MiB | 33,289,728 |

## Temuan otomatis

- Semua Parquet dan CSV berhasil dibaca penuh.
- Pelanggaran rentang dasar: 0.
- Nilai numerik non-finite: 0.

### Pelanggaran rentang


### Non-finite


## Catatan interpretasi

Null pada layer masked adalah bagian dari desain Task 1. Null ramp berarti observasi tidak tersedia dan tidak boleh diubah menjadi nol. Pemeriksaan statistik task-specific dilanjutkan terpisah setelah audit integritas ini.
