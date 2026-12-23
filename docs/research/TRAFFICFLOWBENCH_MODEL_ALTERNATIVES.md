# Alternatif model TrafficFlowBench

Riset sumber primer, 11 Oktober 2026. Ini rekomendasi eksperimen, bukan hasil benchmark baru pada kompetisi. Tidak ada bukti bahwa mengganti CatBoost otomatis menghasilkan Public LB >0,90.

## Kandidat dan prioritas

| Kandidat | Bukti arsitektur | Usulan untuk lomba |
|---|---|---|
| **GRIN — prioritas neural untuk state** | Imputasi deret waktu jaringan sensor; recurrent GNN dua arah menggabungkan informasi temporal dan tetangga. [Repositori penulis](https://github.com/Graph-Machine-Learning-Group/grin), [paper ICLR 2022](https://openreview.net/forum?id=kOu3-S3wJ7). | Rekonstruksi speed/flow hilang dengan graf konektivitas jalan dan missingness mask. Secara jenis tugas lebih tepat daripada langsung memakai model forecasting. Uji sebagai residual/pelengkap CatBoost. |
| **Graph WaveNet — kandidat queue** | Graf adaptif dari embedding node dan dilated temporal convolution mempelajari ketergantungan ruang-waktu. Paper mengevaluasi forecasting pada METR-LA/PEMS-BAY. [Paper](https://arxiv.org/abs/1906.00121), [kode penulis](https://github.com/nnzhan/Graph-WaveNet). | Adaptasi head menjadi probabilitas queue per link/horizon; input hanya sejarah yang tersedia saat origin. Ini modifikasi klasifikasi, bukan kemampuan queue yang sudah dibuktikan paper. |
| **LightGBM — pembanding hemat integrasi** | GBDT dengan teknik GOSS/EFB untuk efisiensi pada data tabular. [Paper NeurIPS 2017](https://papers.nips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html). | Sudah digunakan pipeline queue kita; jadi bukan metode baru untuk seluruh pipeline. Uji fitur spasial/lag yang sama sebagai baseline terkontrol. Kecepatan relatif terhadap CatBoost pada data kita harus diukur. |
| **SAITS — alternatif state tanpa graf eksplisit** | Imputasi berbasis dua blok diagonally-masked self-attention, dengan objective masked imputation dan reconstruction. [Paper](https://arxiv.org/abs/2202.08516), [kode penulis](https://github.com/WenjieDu/SAITS). | Kandidat jika konstruksi graf kurang andal. Pola masking training perlu mendekati gap kompetisi; paper berfokus pada missing completely at random, sehingga transfer ke gap panjang perlu diuji. |

Cadangan: [DCRNN](https://arxiv.org/abs/1707.01926) memakai difusi pada graf terarah dan recurrent encoder-decoder untuk forecasting. Cocok secara hipotesis bagi propagasi kemacetan, tetapi perlu adaptasi klasifikasi seperti Graph WaveNet. Tidak perlu menjalankan keduanya sekaligus sebagai eksperimen pertama.

## Safeguard dan keputusan

- Fakta lokal dari pemeriksaan main agent: baseline sudah hibrida CatBoost state + LightGBM/CatBoost queue + exact NNLS ODME; GPU RTX 3050 Laptop 6 GB; panel 44–352 link. Angka sumber bukan janji waktu training/kelayakan memori model baru.
- **Queue:** potong semua input, imputasi, normalisasi berbasis sampel, dan rekayasa fitur pada waktu origin. Jangan mengisi sejarah dari observasi setelah origin. GRIN bidirectional atau SAITS diagonal mask tidak otomatis menjamin kausalitas. Bidirectional di dalam sejarah yang seluruhnya <= origin bisa aman; memakai seluruh panel yang memuat masa depan tidak aman.
- **State:** rekonstruksi dan forecasting berbeda. Konteks dua arah hanya dipakai bila aturan task dan data yang dirilis mengizinkannya; label target yang disembunyikan tetap tidak boleh menjadi input.
- Usulan eksperimen: pilot kecil GRIN state terlebih dahulu; ukur skor holdout, VRAM puncak, waktu training/inferensi. Lalu uji apakah blend dengan CatBoost memperbaiki holdout yang sama. Satu temporal TCN lama yang gagal bukan bukti bahwa spatial GNN pasti gagal/berhasil.
- Queue lokal memakai label surrogate: perbaikan lokal tidak dapat dianggap estimasi pasti skor official. Pilih threshold/blend tanpa menyesuaikannya berulang-ulang ke Public LB.
- Pertahankan NNLS ODME; model neural di atas tidak menggantikan solver inverse-problem itu secara langsung.

**Kesimpulan:** GRIN paling tepat sebagai arah arsitektur baru untuk state; Graph WaveNet layak untuk eksperimen queue berikutnya. Untuk efisiensi pekerjaan sekarang, tetap pertahankan tree baseline dan tambah satu model yang benar-benar memberi perbaikan holdout. Belum ada training atau submission baru dalam riset ini.
