# Revisi Task 2 setelah audit Discussion

Run 11 Oktober 2026: `D:/TrafficFlowBench/artifacts/competition-solution/task2-v4`.
Model dan submission lama disimpan sebagai pembanding. Hasil Task 1 dan Task 4
dipakai kembali dari `advanced`; Task 3 tetap membaca prediksi Task 1.

## Perubahan

- Fitur mencakup 13 slot `T-60` hingga `T`, bukan 12 slot sampai `T-5`.
  `window_history` diprioritaskan, lalu sel kosong diisi dari observasi mainline
  masked dengan timestamp `<= T` dan `pct_observed >= 75`. Data setelah `T`
  difilter sebelum pembentukan fitur; tidak ada interpolasi dari masa depan.
- Pseudo-window memakai origin valid paling awal per hari dan kondisi.
  Onset mensyaratkan lima horizon pertama kosong pada definisi pseudo-label
  0.60 dan queue pada horizon keenam. Loss onset hanya memakai horizon keenam;
  decoding selalu menetapkan lima horizon pertama nol. Ongoing tetap enam horizon.
- Cache baru `queue-v4` mencegah penggunaan ulang fitur lama yang tidak cocok.
  TCN helper dan runner diperbarui untuk dimensi history baru; TCN tidak dilatih
  ulang atau dipromosikan pada revisi ini.

Dasar resmi: [batas input hingga T](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/discussion/742068)
dan [onset hanya di T+30](https://www.kaggle.com/competitions/2026-ieee-big-data-traffic-flow-bench/discussion/742350).
Keduanya diperiksa kembali pada saat implementasi.

## Pengujian lokal

1.927 pseudo-window pada delapan koridor: 1.289 fitting sebelum Desember,
214 kalibrasi Desember, dan 424 holdout Januari-Februari. Final model di-refit
pada seluruh window setelah parameter dibekukan. Parameter lain tetap sama
dengan GBDT lama; threshold hasil kalibrasi adalah onset 0.15 dan ongoing 0.45,
keduanya tanpa smoothing spasial.

Semua angka berikut memakai window uji baru yang identik dan pseudo-label
speed/free-speed <= 0.60. Agregasi memberi bobot sama pada panel dan kondisi.
Model lama menggunakan `models.pkl`, bukan `final_models.pkl` yang sudah melihat
Januari-Februari. Angka ini tidak boleh dibandingkan langsung dengan tabel
queue-v3 historis karena distribusi origin uji sudah diperbaiki.

| Kandidat | Januari | Februari |
|---|---:|---:|
| V3 tanpa perubahan | 0.368134 | 0.369361 |
| V3 dengan lima horizon onset dinolkan | 0.508451 | 0.530410 |
| V4 dengan retraining dan observasi T | 0.715726 | 0.686109 |

V4 meningkat terhadap V3 tanpa perubahan pada 32/32 grup panel-bulan-kondisi;
kenaikan minimum 0.104085. Terhadap V3 yang hanya dikoreksi onset: 30 grup naik,
satu seri, dan satu turun. Penurunan terjadi pada onset D12_I5_S Februari:
0.500992 menjadi 0.424206. Tidak ada tuning berdasarkan pengecualian holdout itu.
Hasil ini tidak memisahkan kontribusi observasi T dari perubahan sampling dan
retraining; yang dibandingkan adalah keseluruhan revisi.

## Artefak dan verifikasi

Submission baru: `D:/TrafficFlowBench/artifacts/competition-solution/task2-v4/submission.csv`.
SHA-256: `ebfb4527815763eaba1eb7ce1707fd9bb8e97a84537a43442405f6fa50bbdd30`.
Jumlah 6.980.503 baris: state 6.735.795, queue 174.000, ODME 70.708.
Packager memverifikasi kelengkapan key, urutan sample, domain numerik dan queue
binary. `submission.readback.json` mencatat pemeriksaan file hasil serialisasi;
`active_artifacts.json` menyimpan checksum sumber prediksi/model dan submission.

Output queue baru mempunyai nol positif pada seluruh 72.500 sel onset sebelum
T+30, dibanding 678 positif pada file lama. Total positif queue baru: 11.006.
Audit per kondisi/horizon disimpan di `queue_horizons.csv`.

20 unit test lulus. Tes baru mencakup observasi T, invariansi terhadap perubahan
data setelah T, penolakan history masa depan, penyaringan kualitas, earliest
onset, constrained decoding, dimensi input TCN, dan metadata hasil training
yang tetap dapat digunakan pada build. Packaging penuh menjadi tes integrasi.

Reproduksi: lihat perintah revisi Task 2 di `WORKFLOW.md`. Source/dependency
provenance final ada pada `queue-refresh-package.provenance.json`; snapshot
`queue-v4.provenance.json` dibuat sebelum koreksi metadata seleksi dan bukan
snapshot kode final. Data rilis tidak diubah.

Pseudo-label memakai rolling median observasi, sehingga skor lokal ini bukan
S_queue resmi. Belum ada upload atau Public LB untuk submission V4.
