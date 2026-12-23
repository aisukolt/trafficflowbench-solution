# Experiment ledger

Satu baris `ledger.csv` untuk setiap hasil yang dipakai mengambil keputusan.
Artefak besar disimpan di luar Git pada folder yang tercatat di `artifact_dir`.

Aturan minimum:

- `run_id`: `YYYYMMDD-HHMM-task-model`;
- satu snapshot kode dan satu config untuk satu run; ketika belum di-commit,
  simpan hash source dan tandai `git_sha` sebagai `HEAD+dirty`;
- split lokal dibentuk per hari, tidak acak per baris;
- simpan semua metric yang menentukan gate, bukan hanya metric terbaik;
- run gagal tetap dicatat dengan status `failed` dan alasan singkat;
- submission mencatat SHA-256 file final pada kolom `notes`.

Folder `experiments/runs/` tersedia untuk config snapshot lokal dan diabaikan Git.
