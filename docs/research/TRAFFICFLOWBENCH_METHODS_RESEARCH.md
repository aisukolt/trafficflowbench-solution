# Tinjauan Literatur Metode untuk 2026 IEEE Big Data TrafficFlowBench

**Tanggal penelusuran:** 10 Oktober 2026  
**Tujuan:** memetakan metode dari paper asli dan buku akademik yang paling relevan untuk keempat task TrafficFlowBench, lalu menerjemahkannya menjadi agenda eksperimen yang realistis.  
**Status dokumen:** tinjauan terkurasi, bukan klaim bahwa seluruh publikasi lalu lintas yang pernah terbit telah tercakup.

## Ringkasan keputusan

Jika waktu tim terbatas, urutan riset yang paling rasional adalah:

1. Bangun baseline Task 1 yang menggabungkan profil historis, interpolasi dua arah, fitur tetangga koridor, dan LightGBM/CatBoost. Ini murah, kuat, dan menjadi pembanding yang sulit dikalahkan secara jujur.
2. Tambahkan model low-rank tensor atau ImputeFormer/GRIN sebagai model kedua. Ensemble hanya pada sel yang benar-benar menjadi target.
3. Jadikan konservasi kendaraan dan fundamental diagram sebagai *loss*, fitur, atau proyeksi pascaprediksi Task 1. Jangan memperlakukan Task 3 sebagai model terpisah karena evaluator memang membaca output Task 1.
4. Untuk Task 2, mulai dari dua model terpisah untuk `queue_onset` dan `queue_ongoing`: GBDT sebagai baseline, lalu Graph WaveNet/STGCN/TCN dengan keluaran probabilitas enam horizon. Optimalkan ambang per kondisi terhadap IoU pada pseudo-label berbasis data train.
5. Untuk Task 4, gunakan convex non-negative, prior-regularized least squares/QP sebagai jangkar. Uji pembobotan GLS, penalti KL/entropi, dan regularisasi marginal destinasi. Bilevel traffic assignment tidak menjadi prioritas karena matriks insidensi lintasan `A` sudah diberikan dan tetap.
6. Diffusion, PINN penuh, neural ODE, dan bilevel menjadi eksperimen tahap akhir. Secara ilmiah menarik, tetapi risiko implementasi, waktu komputasi, dan ketidakselarasan dengan metrik lebih tinggi.

Prioritas di dokumen ini menggunakan label berikut:

- **P0:** wajib dibuat; rasio nilai terhadap waktu tertinggi.
- **P1:** kandidat utama setelah baseline sehat.
- **P2:** eksperimen bernilai, tetapi hanya setelah P0–P1 terukur.
- **P3:** riset spekulatif atau mahal; hentikan bila tidak memberi kenaikan validasi lintas hari/insiden.

## 1. Fakta benchmark yang menentukan pilihan metode

Bagian ini adalah fakta dari sumber resmi, bukan rekomendasi penulis.

TrafficFlowBench memiliki sepuluh koridor arah pada resolusi lima menit. Data train mencakup 273 hari dan memiliki observasi tak termasking; validation 31 hari dan private 30 hari dibuat secara independen, dengan lima insiden pada validation dan tujuh pada private. Data yang dirilis bersifat sintetis, tetapi parameter fisik, pola permintaan, noise, dan ketersediaan sensor dikalibrasi dari data detektor freeway nyata. Paket yang diekstrak berukuran sekitar 13 GB. Semua rincian ini dinyatakan di [README resmi](https://github.com/jacky850/trafficflowbench-public/blob/main/README.md) dan [spesifikasi data resmi](https://github.com/jacky850/trafficflowbench-public/blob/main/docs/DATA.md).

Skor total adalah:

\[
S_{total}=0.35S_{state}+0.30S_{queue}+0.15S_{physics}+0.20S_{ODME}.
\]

Task 1 menilai RMSE kecepatan dan flow per lane pada tiga rezim mask R1/R2/R3. Task 2 menilai IoU ruang–waktu untuk enam langkah lima menit. Task 3 menghitung validitas fundamental diagram dan residual konservasi dari prediksi Task 1. Task 4 menilai kesalahan path flow, reproduksi link count, besar deviasi dari prior, dan distribusi attraction destinasi. Rumus normatif terdapat pada [SCORING_SPEC resmi](https://github.com/jacky850/trafficflowbench-public/blob/main/docs/SCORING_SPEC.md).

Konsekuensi penting dari aturan resmi:

- Hanya `speed_kmh` dan `flow_vph` yang dinilai pada Task 1; flow dinilai setelah dibagi jumlah lane.
- Satu hari hanya muncul dalam satu rezim mask, dan tiga rezim dirata-ratakan sama besar walaupun jumlah harinya berbeda. Target harus dibaca dari template, bukan dari semua nilai null. Lihat [MASK_SPEC](https://github.com/jacky850/trafficflowbench-public/blob/main/docs/MASK_SPEC.md).
- Task 2 terdiri dari kondisi `queue_onset` dan `queue_ongoing`, masing-masing lima window per koridor dan split. Riwayatnya 60 menit dan horizon 30 menit. Queue didefinisikan oleh keadaan laten `speed <= 0.60 × free_speed`, bukan langsung oleh observasi bernoise.
- Label `queue_true` tidak dirilis untuk split mana pun. Train yang tak termasking dapat dipakai untuk membuat label pendekatan dari observasi, tetapi itu tetap bukan label laten resmi.
- Task 3 tidak memiliki file prediksi sendiri. Density dihitung evaluator sebagai `k=q/v`, akumulasi sebagai `N=kL`, dan residual konservasi memakai boundary flow milik organizer serta ramp observation. Skor lokal Task 3 tidak dapat mereproduksi skor leaderboard karena boundary flow organizer dirahasiakan.
- Semua koridor memakai coverage mode A untuk Task 3; konservasi ramp-anchored dinilai pada setiap transisi valid. Ramp yang hilang adalah bukti yang tidak tersedia, bukan nol. Lihat [TASK3_LWR_COVERAGE_MODES](https://github.com/jacky850/trafficflowbench-public/blob/main/docs/TASK3_LWR_COVERAGE_MODES.md).
- Task 4 memberikan `A`, link count `c`, dan weak prior `b`; output harus finite dan non-negatif.

Baseline resmi adalah historical mean untuk Task 1, persistence untuk Task 2, dan prior-regularized non-negative least squares untuk Task 4. Baseline Task 4 menyelesaikan

\[
\min_{f\ge 0}\;\|Af-c\|_2^2+\lambda\|f-b\|_2^2,
\]

dengan `lambda=0.05`. Deskripsi dan angka baseline tersedia di [BASELINES resmi](https://github.com/jacky850/trafficflowbench-public/blob/main/docs/BASELINES.md).

## 2. Metode penelusuran literatur

Penelusuran memakai empat lapis sumber:

1. dokumen dan kode resmi kompetisi;
2. halaman penerbit atau prosiding resmi untuk paper asli;
3. arXiv/OpenReview resmi bila halaman penerbit tidak memuat isi yang cukup;
4. halaman penerbit buku atau monograf.

Kata kunci dikelompokkan menjadi `traffic state reconstruction/imputation`, `matrix/tensor completion`, `state-space/Kalman traffic estimation`, `spatiotemporal kriging/Gaussian process`, `traffic forecasting STGNN/Transformer/diffusion`, `LWR/CTM/shockwave/queue`, `physics-informed traffic state estimation`, dan `OD/path-flow estimation GLS/Bayesian/entropy/bilevel/NNLS`.

Paper survei hanya dipakai untuk menemukan paper asli, tidak sebagai dasar utama klaim metode. Paper dimasukkan bila prinsipnya dapat dipetakan ke data dan metrik benchmark. Paper yang hanya membahas trajectory kendaraan individual, citra lalu lintas, atau signal control tanpa jalur adaptasi yang jelas dikeluarkan.

Istilah “seminal” di sini berarti sumber awal yang mendefinisikan keluarga metode; “modern” berarti contoh representatif yang lebih dekat dengan data spatiotemporal atau lalu lintas. Daftar ini sengaja terkurasi. Mencakup semua paper dan buku secara literal tidak mungkin dan tidak berguna untuk strategi kompetisi.

## 3. Peta metode lintas task

| Keluarga | Prinsip inti | Task utama | Data/komputasi | Risiko utama | Prioritas |
|---|---|---|---|---|---|
| Profil historis, interpolasi, ARIMA | Pola harian/mingguan dan kedekatan waktu | 1, 2 | CPU rendah | Menghapus insiden dan shock | P0 sebagai baseline/fitur |
| Matrix/tensor/low-rank | Struktur sensor × waktu × hari memiliki rank efektif kecil | 1 | CPU–GPU sedang | Rank rendah menghaluskan queue | P1 |
| Kalman/state-space | Prediksi dinamis lalu koreksi dengan observasi | 1, 2, 4 dinamis | CPU sedang | Salah spesifikasi model/noise | P1 |
| Kriging/GP/kernel graph | Kovariansi ruang–waktu menghasilkan interpolasi dan uncertainty | 1 | CPU sedang–tinggi | Skala kubik, kernel isotropik keliru | P2 |
| GBDT | Belajar nonlinier dari lag, kalender, tetangga, geometri | 1, 2 | CPU/GPU rendah–sedang | Leakage fitur dan output tidak koheren | P0 |
| RNN/TCN/CNN | Model lokal urutan atau grid/koridor | 1, 2 | Satu GPU | Error rollout dan oversmoothing | P1 |
| GNN/STGNN | Message passing pada topology jalan dan waktu | 1, 2 | Satu GPU | Graph salah, arah/ramp diabaikan | P1 |
| Transformer | Attention lintas waktu/link dan multi-horizon | 1, 2 | GPU sedang–tinggi | Data efektif kecil, biaya kuadratik | P2 |
| Diffusion/generative | Belajar distribusi kondisional, bukan hanya titik | 1, 2 | GPU tinggi; inferensi lambat | Metrik point RMSE/IoU tidak otomatis naik | P3 |
| Neural ODE/PINN/hybrid physics | Dinamika kontinu atau residual PDE sebagai kendala | 1–3 | GPU tinggi/optimasi sulit | Shock membuat PINN sulit; physics salah dapat membias | P1 untuk hybrid loss, P3 untuk PINN penuh |
| LWR/CTM/shockwave/Newell | Konservasi, fundamental diagram, propagasi queue | 1–3 | CPU rendah–sedang | Kalibrasi boundary/ramp/incident | P0–P1 |
| NNLS/QP/GLS | Invers linear non-negatif dengan prior dan covariance | 4 | CPU rendah | Ill-conditioning dan λ | P0 |
| Bayesian/entropy | Posterior atau solusi minimum-information dekat prior | 4 | CPU sedang–tinggi | Prior misspecification | P1–P2 |
| Bilevel assignment | OD dan assignment saling memengaruhi | 4 | Tinggi | Tidak perlu bila `A` sudah tetap | P3 |

## 4. Task 1 — rekonstruksi speed dan flow

### 4.1 Profil historis, interpolasi, dan model statistik klasik

**Prinsip.** Bentuk prediksi dari median/mean per link × hari-dalam-minggu × waktu-dalam-hari, kemudian koreksi dengan konteks hari yang sedang direkonstruksi. Interpolasi dua arah memakai titik sebelum dan sesudah gap; ARIMA/SARIMA memodelkan autokorelasi dan musiman. Kerangka Box–Jenkins dibahas dalam buku [*Time Series Analysis: Forecasting and Control*](https://doi.org/10.1002/9781118619193). ST-MVL secara khusus menggabungkan empat pandangan: kedekatan spasial, smoothing temporal, collaborative filtering spasial, dan collaborative filtering temporal ([Yi et al., IJCAI 2016](https://www.ijcai.org/Proceedings/16/Papers/384.pdf)).

Adaptive Smoothing Method memakai filter ruang–waktu anisotropik: informasi bergerak downstream pada free flow dan upstream pada congestion. Metode ini memang dirancang untuk merekonstruksi dinamika freeway dari detektor stasioner yang jarang dan dilaporkan tetap robust ketika hingga 65% detektor diabaikan ([Treiber & Helbing, 2002](https://www.mtreiber.de/publications/Reconstructing_the_spatio-temporal_traffic_dynamic.pdf)). Ini menjadi baseline traffic-specific penting di antara interpolasi biasa dan model learned.

**Kecocokan.** Sangat cocok sebagai baseline karena train panjang, interval tetap, dan pola komuter kuat. Interpolasi dua arah sah untuk Task 1 karena konteks masa depan dalam hari yang sama tersedia di luar sel mask. Metode ini juga menghasilkan fitur residual untuk GBDT/deep model.

**Data dan komputasi.** Cukup CPU dan memori tabular. Profil robust median dapat dihitung per koridor tanpa GPU. ARIMA per link lebih mahal tetapi masih dapat diparalelkan.

**Risiko.** Mean historis dan spline cenderung menghapus penurunan speed tajam, menggeser front queue, dan melanggar konservasi. Linear interpolation juga buruk pada blok gap panjang atau saat onset incident berada di dalam gap.

**Prioritas: P0.** Implementasikan sebagai tiga prediktor berbeda, bukan satu: historical median; interpolasi temporal dua arah; dan analog-day/k-nearest-day. Ensemble berbobot berdasarkan panjang gap, mask regime, dan indikator perubahan lalu lintas.

### 4.2 Matrix completion, tensor completion, dan factorization

**Prinsip.** Matrix completion menganggap matriks sensor × waktu memiliki rank efektif kecil; Soft-Impute memakai penalti nuclear norm dan iterasi SVD thresholding ([Mazumder, Hastie, Tibshirani, JMLR 2010](https://www.jmlr.org/papers/v11/mazumder10a.html)). Tensor completion mempertahankan lebih dari dua sumbu; teori awal trace-norm tensor completion dicontohkan oleh [Liu et al., IEEE TPAMI 2013](https://doi.org/10.1109/TPAMI.2012.39). Untuk traffic, bentuk paling natural adalah link/station × time-of-day × day.

TRMF menambahkan regularisasi temporal yang dipelajari pada matrix factorization dan dirancang untuk time series berdimensi tinggi dengan missing values ([Yu, Rao, Dhillon, NeurIPS 2016](https://proceedings.neurips.cc/paper/2016/hash/85422afb467e9456013a2a51d4dff702-Abstract.html)). LATC menggabungkan tensor rank rendah dengan autoregressive norm untuk pola global dan tren lokal; versi traffic diuji pada freeway speed/volume ([Chen et al., IEEE T-ITS](https://doi.org/10.1109/TITS.2021.3113608)). LSTC-Tubal memecah tensor besar melalui transformasi unitary agar lebih scalable ([Chen et al., TR-C 2021](https://doi.org/10.1016/j.trc.2021.103226)). Bayesian Temporal Factorization memberi posterior dan menangani missing values sambil memodelkan dinamika temporal ([Chen & Sun, IEEE TPAMI](https://doi.org/10.1109/TPAMI.2021.3066551)).

Dua pembanding Bayesian traffic-specific lain layak dimasukkan: BGCP memperluas probabilistic matrix factorization ke tensor dan diuji pada korupsi temporal yang berkorelasi ([Chen, He, Sun, TR-C 2019](https://doi.org/10.1016/j.trc.2018.11.003)); BATF menambahkan bias dan domain knowledge dengan inferensi variational Bayes ([Chen et al., TR-C 2019](https://doi.org/10.1016/j.trc.2019.03.003)).

**Kecocokan.** Sangat tinggi untuk mask acak 20–50%, pola harian, dan banyak link yang bergerak bersama. Tensor harian juga cocok dengan fakta bahwa satu hari hanya ada pada satu rezim mask.

**Data dan komputasi.** LATC/LSTC dapat berjalan CPU untuk tiap koridor atau GPU melalui CuPy. Kebutuhan memori turun bila tensor diproses per koridor dan per channel. Speed dan flow sebaiknya dimodelkan bersama hanya jika skala dinormalisasi; alternatif aman adalah dua model dengan latent factors yang dibagikan.

**Risiko.** Asumsi low-rank paling lemah saat insiden unik. Nuclear norm yang kuat menghaluskan shockwave dan menghasilkan flow-speed yang tampak baik per sel tetapi tidak konservatif. Rank dan λ yang dipilih dari random cell split akan terlalu optimistis.

**Prioritas: P1.** LATC atau LSTC-Tubal adalah kandidat klasik terkuat. Gunakan sebagai anggota ensemble dan residual corrector, bukan satu-satunya model. Validasi harus menyisihkan hari/incident, bukan sel acak.

### 4.3 Kalman filter, smoother, dan state-space traffic model

**Prinsip.** Kalman filter melakukan prediksi state melalui model transisi, lalu mengoreksi state dengan pengamatan dan covariance noise. Sumber seminal adalah [Kalman, 1960](https://doi.org/10.1115/1.3662552). Karena Task 1 merupakan smoothing offline—observasi sebelum dan sesudah gap tersedia—Rauch–Tung–Striebel atau forward-backward smoother lebih relevan daripada filter satu arah.

Dalam traffic, Wang dan Papageorgiou menyusun model macroscopic freeway dalam state-space dan memakai EKF untuk mengestimasi state lengkap, termasuk boundary dan parameter tak diketahui ([Transportation Research B 2005](https://doi.org/10.1016/j.trb.2004.03.003)). Estimasi gabungan state/parameter berbasis Newell dan Kalman juga telah dipakai dengan data Eulerian/Lagrangian ([Seo et al., TR-B 2017](https://doi.org/10.1016/j.trb.2017.06.012)).

**Kecocokan.** Tinggi untuk smoothing noise, gap pendek, dan penggabungan model konservasi dengan detector observation. Model struktural per link yang ada di repo resmi adalah titik awal, tetapi state harus diperluas agar link bertetangga, ramp, dan rezim congestion berinteraksi.

**Data dan komputasi.** CPU cukup untuk model linear per koridor. EKF/UKF/EnKF meningkat biayanya bersama dimensi state; state sparse block-tridiagonal atau ensemble kecil menjaga biaya wajar.

**Risiko.** Fundamental diagram dan parameter noise yang salah menimbulkan bias sistematik. EKF dapat buruk di sekitar shock/discontinuity. Filter satu arah membuang informasi masa depan yang sebenarnya boleh digunakan pada Task 1.

**Prioritas: P1.** Terapkan dua versi: smoother statistik tanpa physics sebagai baseline, lalu constrained/CTM-aware smoother. Gunakan uncertainty posterior untuk menentukan bobot ensemble.

### 4.4 Kriging, Gaussian process, dan kernel graph

**Prinsip.** Kriging/GP mendefinisikan covariance ruang–waktu; posterior mean menjadi imputasi dan posterior variance memberi uncertainty. Fondasi praktis tersedia dalam [Cressie, *Statistics for Spatial Data*](https://doi.org/10.1002/9781119115151), [Rasmussen & Williams, *Gaussian Processes for Machine Learning*](https://doi.org/10.7551/mitpress/3206.001.0001), serta monograf spatiotemporal [Montero, Fernández-Avilés, Mateu](https://doi.org/10.1002/9781118762387).

Untuk jaringan jalan, kernel seharusnya mengikuti arah graph, bukan jarak Euclidean. Paper kernel terbaru menunjukkan rekonstruksi graph signal speed/volume dengan directed random-walk Laplacian dan kernel ridge regression ([Martínez Márquez & Patanè, Applied Network Science 2026](https://doi.org/10.1007/s41109-026-00775-6)).

**Kecocokan.** Baik pada koridor kecil dan gap lokal. Covariance separable `K_link ⊗ K_time-of-day ⊗ K_day` dapat memanfaatkan periodicity. Posterior variance berguna untuk gating ensemble.

**Data dan komputasi.** GP penuh berskala kubik terhadap jumlah observasi dan tidak realistis untuk 13 GB. Gunakan inducing points, state-space GP, Kronecker structure, atau kernel ridge per slice waktu.

**Risiko.** Kernel isotropik membuat pengaruh downstream/upstream simetris, padahal shockwave berarah. Kernel terlalu halus akan menghapus incident. Hyperparameter yang dioptimalkan pada seluruh validation berisiko LB overfit.

**Prioritas: P2.** Layak sebagai model uncertainty atau korektor lokal, bukan pipeline utama.

### 4.5 Gradient boosting dan random forest

**Prinsip.** Tree ensemble memodelkan interaksi nonlinear dari lag, rolling statistics, link geometry, time-of-day, day-of-week, mask pattern, ramp flow, dan neighbor state. Referensi utama: [Random Forest](https://doi.org/10.1023/A:1010933404324), [XGBoost](https://doi.org/10.1145/2939672.2939785), [LightGBM](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html), dan [CatBoost](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html).

**Kecocokan.** Sangat tinggi sebagai baseline kompetisi. Data lima menit dapat diubah menjadi contoh supervised dengan mensimulasikan mask resmi pada train. Model per target atau multi-model speed/flow dapat belajar koreksi terhadap historical profile.

Fitur yang relevan:

- nilai dan delta pada `t±1, ±2, ±3, ±6, ±12`, dengan indikator apakah lag tersedia;
- neighbor upstream/downstream pada waktu sama dan lagged menurut perkiraan wave speed;
- rolling median/min/max/slope dan residual terhadap profil historis;
- free speed, capacity, jam density, lane count, link length, ramp attachment;
- indikator congestion, mask regime, panjang run gap, posisi link dalam koridor;
- interaksi flow per lane, `q/v`, dan rasio terhadap capacity.

**Data dan komputasi.** LightGBM pada sampel terstratifikasi per hari dan target dapat dilatih CPU/GPU dalam hitungan menit–jam. Tidak perlu memasukkan setiap observed cell; sampling hari dan bobot regime lebih berguna.

**Risiko.** Leakage terjadi bila lag masa depan yang sebenarnya juga target termasking diisi memakai ground truth saat training. Semua fitur harus dibangun setelah mask sintetis diterapkan. Prediksi sel-independen juga dapat melanggar konservasi dan menghasilkan spatial flicker.

**Prioritas: P0.** LightGBM/CatBoost residual model adalah kandidat nilai-waktu terbaik. Tambahkan post-processing fisik dan blending berbasis uncertainty.

### 4.6 RNN, TCN, dan CNN

**Prinsip.** LSTM dirancang untuk mempertahankan informasi jangka panjang lewat gated memory ([Hochreiter & Schmidhuber, 1997](https://doi.org/10.1162/neco.1997.9.8.1735)). BRITS memakai recurrent dynamics bidirectional dan memperlakukan nilai imputasi sebagai variabel dalam graph komputasi ([Cao et al., NeurIPS 2018](https://proceedings.neurips.cc/paper_files/paper/2018/hash/734e6bfcd358e25ac1db0a4241b95651-Abstract.html)). TCN memakai causal/dilated convolution dengan receptive field panjang dan sering lebih mudah diparalelkan daripada RNN ([Bai, Kolter, Koltun, 2018](https://arxiv.org/abs/1803.01271)). CNN/residual spatiotemporal memisahkan closeness, period, dan trend, sebagaimana ST-ResNet ([Zhang et al., AAAI 2017](https://doi.org/10.1609/aaai.v31i1.10735)).

**Kecocokan.** BRITS cocok langsung untuk imputasi bidirectional. Untuk koridor linear, 2D convolution pada dimensi link × waktu lebih alami daripada grid kota. TCN cocok untuk Task 2 karena horizon hanya enam langkah.

**Data dan komputasi.** Satu GPU cukup. Window training dapat diambil dari train dengan masking on-the-fly agar distribusi gap menyerupai R1/R2/R3.

**Risiko.** Model sequence yang hanya melihat satu link membuang topologi; CNN fixed-order sensitif pada panjang koridor dan spacing link; autoregressive rollout mengakumulasi error. BRITS tidak otomatis menjaga flow balance.

**Prioritas: P1.** TCN/BRITS adalah pembanding deep yang lebih murah daripada Transformer. Gunakan direct multi-horizon, bukan recursive rollout, untuk Task 2.

### 4.7 GNN dan spatiotemporal GNN

**Prinsip.** GNN menyebarkan informasi antar-link melalui graph. DCRNN memodelkan traffic sebagai diffusion process pada directed graph dan memakai encoder-decoder recurrent ([Li et al., ICLR 2018](https://arxiv.org/abs/1707.01926)). STGCN memakai graph convolution dan temporal convolution penuh ([Yu, Yin, Zhu, IJCAI 2018](https://doi.org/10.24963/ijcai.2018/505)). Graph WaveNet mempelajari adjacency adaptif dan memakai dilated temporal convolution ([Wu et al., IJCAI 2019](https://doi.org/10.24963/ijcai.2019/264)). AGCRN mempelajari graph dan parameter spesifik node ([Bai et al., NeurIPS 2020](https://proceedings.neurips.cc/paper_files/paper/2020/hash/ce1aad92b939420fc17005e5461e6f48-Abstract.html)). GRIN adalah GNN bidirectional yang dirancang khusus untuk multivariate time-series imputation ([Cini, Marisca, Alippi, ICLR 2022](https://openreview.net/forum?id=kOu3-S3wJ7)).

**Kecocokan.** Sangat tinggi. Topologi, arah, dan ramp map sudah dirilis. GRIN paling langsung untuk Task 1; Graph WaveNet/STGCN/AGCRN lebih langsung untuk Task 2. Graph harus berupa link-as-node dengan edge upstream→downstream dan reverse edge terpisah; ramp sebaiknya menjadi exogenous edge/input.

**Data dan komputasi.** Sepuluh koridor relatif kecil; satu GPU memadai. Batch per hari/window, adjacency sparse, dan shared weights lintas koridor mengurangi overfit.

**Risiko.** Learned adjacency dapat menemukan korelasi kalender yang bukan hubungan kausal dan gagal pada incident private. Undirected graph menyebarkan sinyal secara keliru. Terlalu banyak message-passing layer menyebabkan oversmoothing dan menghilangkan front queue.

**Prioritas: P1.** GRIN untuk Task 1 dan Graph WaveNet atau STGCN untuk Task 2 adalah eksperimen deep utama. Batasi kedalaman spasial, pertahankan edge direction, dan tambahkan delay-aware neighbor features.

### 4.8 Transformer untuk imputasi dan forecasting

**Prinsip.** Attention memberi hubungan langsung antar waktu/link. TFT menggabungkan recurrent local processing, variable selection, gating, dan interpretable self-attention untuk multi-horizon forecasting ([Lim et al., International Journal of Forecasting 2021](https://doi.org/10.1016/j.ijforecast.2021.03.012)). PatchTST mengurangi panjang sequence melalui patch dan memakai channel independence ([Nie et al., ICLR 2023](https://openreview.net/forum?id=Jbdc0vTOcol)).

Model traffic yang lebih spesifik meliputi GMAN dengan spatiotemporal attention encoder-decoder ([Zheng et al., AAAI 2020](https://doi.org/10.1609/aaai.v34i01.5477)); PDFormer yang memodelkan dynamic long-range relation dan propagation delay ([Jiang et al., AAAI 2023](https://doi.org/10.1609/aaai.v37i4.25556)); serta STAEformer yang menunjukkan bahwa embedding spatiotemporal adaptif dapat membuat vanilla Transformer kompetitif ([Liu et al., CIKM 2023](https://doi.org/10.1145/3583780.3615160)). ImputeFormer menggabungkan prior low-rank dengan Transformer untuk imputasi spatiotemporal dan diuji pada traffic flow ([Nie et al., KDD 2024](https://doi.org/10.1145/3637528.3671751)).

**Kecocokan.** ImputeFormer cocok untuk Task 1; PDFormer atau STAEformer cocok untuk Task 2. Karena history Task 2 hanya 12 langkah, keuntungan attention temporal panjang terbatas; manfaat utamanya adalah interaksi spasial dan direct multi-horizon output.

**Data dan komputasi.** Satu GPU dengan mixed precision cukup untuk model kecil. Masked autoencoding pada train dapat menambah contoh tanpa label Task 2.

**Risiko.** Model mudah terlalu besar dibanding hanya 273 hari dan sedikit event incident. Attention kuadratik tidak memberi manfaat besar pada 12 langkah. Node embedding bebas dapat menghafal koridor dan validation month.

**Prioritas: P2.** Uji setelah GBDT dan STGNN. Pilih ImputeFormer/PDFormer kecil, bukan Transformer generik besar.

### 4.9 Diffusion dan model generatif

**Prinsip.** Diffusion belajar membalik proses penambahan noise dan menghasilkan sampel dari distribusi kondisional. CSDI dikondisikan pada bagian time series yang teramati dan dilatih self-supervised untuk imputasi ([Tashiro et al., NeurIPS 2021](https://proceedings.neurips.cc/paper_files/paper/2021/hash/cfe8504bda37b575c70ee1a8276f3486-Abstract.html)). PriSTI menambah prior spatiotemporal dan geographic relation untuk imputasi ([Liu et al., IEEE ICDE 2023](https://doi.org/10.1109/ICDE55515.2023.00150)). TimeGrad melakukan probabilistic autoregressive forecasting ([Rasul et al., ICML 2021](https://proceedings.mlr.press/v139/rasul21a.html)); DiffSTG membawa diffusion ke graph spatiotemporal ([Wen et al., SIGSPATIAL 2023](https://arxiv.org/abs/2301.13629)).

Keluarga generatif non-diffusion juga ada: GAIN memakai generator untuk mengisi nilai hilang dan discriminator untuk menebak komponen observed versus imputed, dengan hint mechanism untuk identifiability ([Yoon, Jordon, van der Schaar, ICML 2018](https://proceedings.mlr.press/v80/yoon18a.html)). Untuk benchmark ini GAIN tabular merupakan pembanding, tetapi tanpa graph dan physics ia lebih lemah secara induktif daripada GRIN/PriSTI.

**Kecocokan.** Berguna ketika missing rate R3 tinggi atau prediksi incident multimodal. Beberapa sampel dapat dirata-ratakan untuk RMSE atau dikonversi menjadi probabilitas queue.

**Data dan komputasi.** Training dan terutama sampling jauh lebih mahal daripada GBDT/STGNN. Accelerated samplers dan sedikit diffusion steps diperlukan untuk jutaan baris submission.

**Risiko.** Benchmark menilai point RMSE dan binary IoU, bukan likelihood/CRPS. Sampel yang realistis belum tentu memberi mean terbaik. Diffusion juga dapat menghasilkan state plausible tetapi melanggar konservasi jika physics tidak dimasukkan.

**Prioritas: P3.** Gunakan hanya jika ensemble P0–P2 telah stabil. Manfaat paling mungkin adalah uncertainty/gating, bukan model submission tunggal.

### 4.10 Physics-informed, neural ODE, dan hybrid model

**Prinsip.** PINN menambahkan residual PDE dan kondisi awal/batas ke objective neural network ([Raissi, Perdikaris, Karniadakis, JCP 2019](https://doi.org/10.1016/j.jcp.2018.10.045)). Neural ODE memparameterisasi turunan hidden state dengan neural network dan mengintegrasikannya memakai ODE solver ([Chen et al., NeurIPS 2018](https://proceedings.neurips.cc/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html)). STGODE menerapkan graph ODE pada traffic forecasting ([Fang et al., KDD 2021](https://doi.org/10.1145/3447548.3467430)).

Untuk traffic state estimation, physics-informed deep learning telah menggabungkan LWR/CTM dengan data detector yang jarang. Contoh penting adalah hybrid second-order traffic model [Shi, Mo, Di, AAAI 2021](https://doi.org/10.1609/aaai.v35i1.16132), [Huang & Agarwal, IEEE OJITS 2022](https://doi.org/10.1109/OJITS.2022.3182925), dan computational-graph PIDL [Zhang et al., Information Fusion 2024](https://doi.org/10.1016/j.inffus.2023.101971). Literatur juga memperingatkan bahwa PINN sulit pada first-order hyperbolic conservation law dan shock ([Huang & Agarwal, IEEE OJITS 2023](https://doi.org/10.1109/OJITS.2023.3268026)).

**Kecocokan.** Sangat tinggi secara konsep karena Task 3 secara eksplisit menguji fundamental diagram dan LWR conservation. Namun implementasi paling aman bukan PINN PDE penuh, melainkan hybrid objective atau differentiable projection pada grid link × lima menit yang sama dengan evaluator.

Objective praktis:

\[
\mathcal L = \mathcal L_{obs/mask}
+\alpha\mathcal L_{FD}
+\beta\mathcal L_{conservation}
+\gamma\mathcal L_{smooth,regime},
\]

dengan `L_conservation` memakai total flow, link length, ramp validity mask, dan `dt=5/60` jam. Penalti smooth harus anisotropik: kecil sepanjang characteristic wave, tidak sekadar sepanjang waktu.

**Data dan komputasi.** Hybrid loss pada STGNN/Transformer menambah biaya kecil. PINN penuh memerlukan collocation sampling, automatic differentiation, dan tuning loss weight yang sering mahal.

**Risiko.** Evaluator memakai boundary flow organizer yang tidak dirilis, sehingga residual lokal hanyalah proxy. Fundamental diagram juga bervariasi per link dan measurement noise nyata; hard projection yang berlebihan dapat meningkatkan physics sambil merusak RMSE. Shock discontinuity membuat residual diferensial pointwise tidak stabil.

**Prioritas: P1 untuk hybrid loss/projection; P3 untuk PINN atau neural ODE penuh.**

### 4.11 Rekomendasi pipeline Task 1

Pipeline yang disarankan adalah:

1. Bentuk panel per koridor dengan speed, total flow, flow/lane, ramp flow, geometry, dan validity mask.
2. Rekonstruksi kandidat dari historical median, linear/PCHIP temporal, upstream/downstream propagation, LightGBM residual, dan LATC/GRIN.
3. Gunakan out-of-fold errors per `regime × gap_length × congestion_state` untuk belajar bobot blending tanpa validation leaderboard.
4. Proyeksikan ringan hasil ensemble ke domain fisik: non-negatif, speed masuk akal, capacity-aware flow, lalu minimisasi perubahan prediksi sambil mengurangi residual konservasi.
5. Jangan mengganti nilai observed yang bukan target. Jangan menganggap ramp missing sebagai nol.

Prioritas model final Task 1: **ensemble GBDT + LATC/GRIN + physics-aware correction**.

## 5. Task 2 — queue forecasting sebagai segmentasi ruang–waktu

### 5.1 Formulasi yang tepat

Task 2 bukan regresi speed biasa. Targetnya adalah mask biner berukuran `link × 6 horizon` dan metriknya IoU per window. Karena setiap window mengandung queue di horizon, model harus memprediksi bentuk dan propagasi queue, bukan sekadar probabilitas marginal per sel.

Perlakukan keluaran sebagai segmentasi satu dimensi dalam ruang dan enam langkah dalam waktu. Gunakan output probabilitas `p(link,horizon)`; binary threshold dipilih untuk memaksimalkan mean IoU pada validation internal. Lovász extension menyediakan surrogate differentiable untuk Jaccard/IoU ([Berman, Rannen Triki, Blaschko, CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Berman_The_LovaSz-Softmax_Loss_CVPR_2018_paper.html)). Kombinasi BCE/focal loss dengan soft-IoU atau Lovász lebih selaras daripada BCE saja.

### 5.2 Queue onset dan ongoing harus dipisahkan

Fakta resmi menyatakan kondisi window diketahui dari history yang terlihat. Ini memberi peluang mixture-of-experts:

- **ongoing expert** melacak upstream tail dan downstream head dari queue yang sudah ada;
- **onset expert** mendeteksi precursors: flow mendekati capacity, speed turun, occupancy/density proxy naik, ramp inflow, dan bottleneck downstream.

Satu model bersama tetap dapat dipakai, tetapi condition token dan loss calibration per kondisi wajib diuji. Ambang IoU juga sebaiknya berbeda per kondisi dan horizon.

Model regime-switching memberi pembanding klasik: hidden Markov/semi-Markov state mewakili `free`, `breakdown`, `queued`, dan `recovery`, sementara durasi state mencegah indikator berkelip. Dasar HMM dan forward–backward/Viterbi dirangkum oleh [Rabiner, Proceedings of the IEEE 1989](https://doi.org/10.1109/5.18626). Untuk onset, survival/hazard model memprediksi waktu sampai breakdown; proportional hazards berasal dari [Cox, 1972](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x). Adaptasi ke kompetisi adalah inferensi: hazard enam interval diubah menjadi probabilitas queue per horizon, sedangkan semi-Markov decoder menjaga durasi dan transisi. **Prioritas P1 sebagai fitur/kalibrator; P2 sebagai model tunggal**, karena dependensi spasial tetap perlu model graph atau shockwave.

### 5.3 Baseline tabular dan boosting

**Prinsip.** Untuk setiap calon link-horizon, buat fitur dari 12 langkah history, slope, minimum speed, rasio speed/free-speed, flow/capacity, spatial run-length queue, jarak ke bottleneck/ramp, serta neighbor histories. Latih LightGBM/CatBoost binary classifier atau model probabilitas per horizon.

**Kecocokan.** Tinggi sebagai P0. GBDT dapat menangkap sinyal onset tanpa training deep dan mudah diaudit. Model direct enam horizon menghindari error rollout.

**Kendala label.** Label laten resmi tidak tersedia. Buat pseudo-label train dari observed speed setelah denoising/hysteresis dan threshold `0.60 × free_speed`. Karena observasi bernoise berbeda dari ground truth laten, lakukan label smoothing dan abaikan sel berdekatan dengan threshold atau berkualitas rendah. Alternatif lebih kuat adalah membuat label dari rekonstruksi Task 1 train yang di-cross-fit agar tidak leakage.

**Risiko.** Model sel-independen menghasilkan pulau queue yang tidak kontigu. Tambahkan structured post-processing: connected-component minimum size, persistence temporal, dan batas kecepatan propagasi.

**Prioritas: P0.**

### 5.4 Shockwave, LWR, Newell, dan CTM

LWR memodelkan traffic sebagai conservation law dengan hubungan flow-density. Sumber seminalnya adalah [Lighthill & Whitham, 1955](https://doi.org/10.1098/rspa.1955.0089) dan [Richards, 1956](https://doi.org/10.1287/opre.4.1.42). Newell menyederhanakan kinematic-wave solution memakai cumulative counts; Part II secara khusus membahas queue pada freeway bottleneck dengan triangular fundamental diagram ([Newell, TR-B 1993](https://doi.org/10.1016/0191-2615(93)90039-D)). CTM adalah diskretisasi jaringan yang konsisten dengan hydrodynamic theory ([Daganzo, TR-B 1994](https://doi.org/10.1016/0191-2615(94)90002-7)). Buku [Treiber & Kesting, *Traffic Flow Dynamics*](https://doi.org/10.1007/978-3-642-32460-4) menyatukan fundamental diagram, continuity, shockwave, stability, dan state estimation.

**Kecocokan.** Sangat tinggi untuk horizon 30 menit, khususnya queue ongoing. Dengan triangular FD, kecepatan front queue kira-kira

\[
w_s=\frac{q_2-q_1}{k_2-k_1},
\]

sehingga tail queue dapat diproyeksikan upstream. CTM memakai sending/receiving flow dan kapasitas tiap link untuk rollout enam langkah.

**Data dan komputasi.** CPU cukup. Parameter free speed, capacity, jam density, topology, dan ramp attachment sudah disediakan. State awal density dapat dihitung dari `q/v`, tetapi perlu regularisasi ketika speed sangat kecil.

**Risiko.** Boundary demand dan incident capacity tidak diketahui tepat. CTM deterministik dapat gagal pada onset stochastic. Kalibrasi parameter memakai validation leaderboard akan overfit incident month.

**Prioritas: P0 sebagai fitur/constraint, P1 sebagai model ensemble.** CTM murni sebaiknya tidak menjadi satu-satunya prediktor; kombinasikan dengan residual ML.

### 5.5 RNN/TCN/CNN untuk queue

TCN pada sequence per link plus spatial convolution pada urutan link merupakan baseline deep yang ringan. Encoder membaca tensor `[time=12, link, feature]`; decoder langsung mengeluarkan `[horizon=6, link]`. Dilated convolution menangkap slope dan pola onset tanpa recurrence. LSTM/GRU dapat dipakai, tetapi direct decoder lebih aman daripada autoregressive decoder.

**Data/compute:** satu GPU; masking dan pseudo-label dibuat on-the-fly.  
**Risiko:** urutan link antar-koridor berbeda panjang, sehingga padding/mask harus benar; fixed convolution tidak merepresentasikan ramp branch dengan baik.  
**Prioritas:** **P1**, terutama sebagai pembanding STGNN.

### 5.6 STGNN untuk queue propagation

DCRNN, STGCN, Graph WaveNet, dan AGCRN dari Bagian 4.7 semuanya relevan. Graph WaveNet menarik karena temporal dilation dan adjacency adaptif; STGCN lebih sederhana dan mudah dituning; DCRNN menghormati directed diffusion tetapi decoder recurrent lebih lambat. Gunakan adjacency fisik dan adaptive adjacency secara paralel, bukan mengganti graph fisik.

Tambahkan edge feature berupa link length, jumlah lane, ramp type, dan travel/propagation delay. Pesan upstream→downstream dan downstream→upstream sebaiknya berbeda karena kendaraan dan queue shock bergerak dalam arah berbeda.

**Data/compute:** satu GPU, model kecil shared across corridors.  
**Risiko:** oversmoothing menghapus batas queue; learned graph dapat menghafal korelasi historis yang gagal saat incident baru.  
**Prioritas:** **P1 dan kandidat model utama Task 2**.

### 5.7 Transformer dan diffusion untuk queue

GMAN menghindari recursive error melalui transform attention dari history ke future. PDFormer eksplisit memodelkan propagation delay, sehingga secara konseptual sangat cocok. STAEformer lebih sederhana dan dapat menjadi pembanding arsitektur. Namun history hanya 12 langkah; model besar tidak dibutuhkan.

DiffSTG/TimeGrad dapat menghasilkan distribusi future traffic state. Untuk IoU, konversi sampel menjadi probabilitas queue lalu threshold. Metode ini bernilai bila onset multimodal, tetapi sampling mahal dan label resmi tidak tersedia.

**Prioritas:** Transformer kecil **P2**; diffusion **P3**.

### 5.8 Structured decoding dan kalibrasi IoU

Setelah probabilitas diperoleh:

1. cari threshold per `condition × horizon`, tetapi regularisasikan agar tidak ekstrem;
2. larang queue berpindah lebih cepat dari rentang shock speed yang masuk akal;
3. pertahankan komponen spasial kontigu, kecuali topology/ramp mendukung dua bottleneck;
4. gunakan Viterbi/CRF kecil atau dynamic programming untuk onset/clearance state;
5. ukur IoU per window dan rata-rata kondisi sama besar, persis seperti evaluator.

Ini adalah inferensi praktis dari metrik resmi dan teori shockwave; bukan metode yang diwajibkan organizer.

## 6. Task 3 — physical consistency

### 6.1 Fondasi fisika

Hubungan dasar adalah `q=k·v`, fundamental diagram `q=Q(k)`, dan conservation law

\[
N_{t+1}-N_t=\Delta t(q_{in}+r_{on}-q_{out}-r_{off}).
\]

LWR, Newell, CTM, dan buku Treiber–Kesting adalah sumber utama. Dalam benchmark, density tidak diprediksi bebas; evaluator menghitung `k=q/v`. Akibatnya, manipulasi density tidak dapat menaikkan skor.

### 6.2 Tiga strategi implementasi

#### A. Soft physics loss — P1

Tambahkan penalti fundamental diagram dan conservation ke training GNN/Transformer. Hanya transisi dengan ramp valid yang diberi loss. Normalize residual dengan skala RHS agar sejalan secara kasar dengan evaluator. Pakai Huber/absolute loss karena evaluator memakai absolute residual dan shock menghasilkan outlier.

Kelebihan: end-to-end dan murah. Kekurangan: bobot `α,β` sensitif; local proxy tidak sama dengan boundary organizer.

#### B. Constrained projection — P1

Setelah prediksi Task 1, selesaikan QP kecil per hari/koridor:

\[
\min_{\tilde v,\tilde q}
\|\tilde v-\hat v\|_{W_v}^2+
\|\tilde q-\hat q\|_{W_q}^2+
\beta\|R_{cons}(\tilde v,\tilde q)\|_1
\]

dengan bounds non-negatif, speed/capacity wajar, dan nilai observed dikunci. Mulai dari flow-only correction karena conservation terutama bergantung pada flow dan accumulation `qL/v`.

Kelebihan: dapat diterapkan pada model apa pun. Kekurangan: optimasi nonlinear karena `q/v`; linearize iteratif di sekitar prediksi.

#### C. PINN/PIDL penuh — P3

Latih neural field `k(x,t), v(x,t), q(x,t)` dengan residual LWR dan data loss. Secara ilmiah kuat, tetapi link diskret, ramp source terms, incident discontinuity, dan hidden organizer boundary membuatnya berisiko. Literatur traffic PIDL menunjukkan potensi pada data sparse, tetapi literatur limitation memperingatkan shock hyperbolic.

### 6.3 Praktik aman

- Jangan memaksa satu fundamental diagram global. Gunakan parameter per link yang dirilis.
- Jangan memakai ramp missing sebagai zero.
- Jangan melakukan smoothing simetris melewati queue front.
- Jangan mengoptimalkan skor FD dengan flow mendekati nol; official low-flow guard akan menggagalkannya.
- Catat trade-off `Task1 RMSE vs conservation proxy`. Pilih titik Pareto, bukan residual minimum semata.

## 7. Task 4 — OD dan path-flow estimation

Task 4 adalah inverse problem tetap:

\[
c \approx Af,
\]

dengan `f≥0`, weak prior `b`, dan umumnya jumlah path lebih besar daripada rank informasi count. Karena evaluator juga menilai kedekatan ke reference path flow dan attraction distribution, fit count sempurna bukan tujuan tunggal.

### 7.1 NNLS dan Tikhonov/ridge regularization

**Prinsip.** Non-negative least squares mencari `f≥0` yang meminimalkan residual. Referensi algoritmik klasik adalah [Lawson & Hanson, *Solving Least Squares Problems*](https://doi.org/10.1137/1.9781611971217). Regularisasi masalah ill-posed dikembangkan dalam monograf [Tikhonov & Arsenin, *Solutions of Ill-Posed Problems*](https://books.google.com/books?id=ECrvAAAAMAAJ).

Objective baseline resmi sudah tepat secara struktur:

\[
\min_{f\ge0}\;(Af-c)^TW_c(Af-c)+\lambda(f-b)^TW_b(f-b).
\]

**Kecocokan.** Sangat tinggi karena `A` telah diberikan. `W_c` dapat memakai inverse variance/count scale; `W_b` dapat membedakan path/OD yang priornya lebih dapat dipercaya.

**Data/compute.** CPU, solver NNLS/QP sparse, detik–menit per koridor.

**Risiko.** `A` collinear menyebabkan banyak solusi dengan link fit sama. λ kecil menghasilkan path flow liar; λ besar mengembalikan prior. Normal equations memperburuk conditioning; gunakan QR/LSQR/QP sparse.

**Prioritas: P0.** Ini anchor final, bukan sekadar baseline buangan.

### 7.2 Generalized least squares

Cascetta mengusulkan GLS yang menggabungkan prior/survey OD dan traffic counts serta secara eksplisit memodelkan measurement error dan time variability ([Cascetta, TR-B 1984](https://doi.org/10.1016/0191-2615(84)90012-2)). Buku [*Transportation Systems Analysis*](https://doi.org/10.1007/978-0-387-75857-2) memberi perlakuan terpadu demand, assignment, dan estimation.

**Adaptasi.** Estimasikan covariance count dari train/day variability atau synthetic noise contract. Whitening residual sebelum NNLS memberi bobot lebih kecil pada link count yang tidak stabil. Tambahkan covariance prior bila prior path saling terkait dalam OD yang sama.

**Data/compute:** CPU sedang.  
**Risiko:** covariance sample tidak stabil dan dapat singular; shrink ke diagonal.  
**Prioritas:** **P1**.

### 7.3 Maximum entropy dan minimum information

Van Zuylen dan Willumsen memperkenalkan estimasi trip matrix dari counts dengan information minimization/entropy maximization dan prior matrix ([TR-B 1980](https://doi.org/10.1016/0191-2615(80)90008-9)). Buku [Ortúzar & Willumsen, *Modelling Transport*](https://doi.org/10.1002/9781119993308) adalah referensi menyeluruh untuk demand dan assignment.

Objective modern yang cocok adalah penalti KL terhadap prior:

\[
\min_{f\ge0}\;(Af-c)^TW_c(Af-c)+\lambda\sum_p
\left[f_p\log\frac{f_p+\epsilon}{b_p+\epsilon}-f_p+b_p\right].
\]

**Kecocokan.** KL lebih natural daripada L2 saat flow bersifat non-negatif dan beda skala antar-path besar. Ia menjaga rasio relatif prior dan mencegah path kecil menjadi negatif.

**Risiko.** Prior nol memerlukan smoothing ε; prior yang bias dapat terlalu dominan.  
**Prioritas:** **P1** sebagai alternatif ridge.

### 7.4 Bayesian OD/path-flow estimation

Maher merumuskan inferensi Bayesian dari link volume dan menunjukkan fleksibilitas dalam tingkat kepercayaan terhadap bagian berbeda dari prior, sekaligus menghasilkan interval kepercayaan ([TR-B 1983](https://doi.org/10.1016/0191-2615(83)90030-9)).

Tebaldi dan West kemudian memformulasikan inferensi Bayesian network traffic dari link counts dan menekankan non-identifiability sumber–tujuan yang tidak dapat dihilangkan hanya dengan loading matrix ([JASA 1998](https://doi.org/10.1080/01621459.1998.10473707)). Ini mendukung shrinkage lebih kuat pada arah null-space `A`, bukan penalti seragam untuk semua path.

Pilihan likelihood/prior:

- Gaussian count likelihood + truncated Gaussian/lognormal prior;
- Poisson/negative-binomial likelihood bila count variance mengikuti mean/overdispersion;
- hierarchical prior per OD dan path share;
- posterior Laplace approximation atau variational inference, bukan MCMC penuh.

**Kecocokan.** Uncertainty posterior membantu mendeteksi path yang tidak teridentifikasi oleh `A`, lalu shrink lebih kuat ke `b` hanya untuk path tersebut.

**Data/compute.** Laplace/VI sedang; MCMC tinggi.

**Risiko.** Benchmark meminta satu point estimate. Posterior mean dapat memperbaiki L2 tetapi skor memakai L1; posterior median lebih sesuai untuk `S_od` tetapi constraints menghubungkan path. Prior family salah dapat lebih buruk dari ridge.

**Prioritas: P2**, setelah GLS/KL.

### 7.5 Bilevel dan equilibrium-based OD estimation

Pada jaringan congested, OD memengaruhi travel time dan route choice, sehingga assignment matrix juga berubah. Yang, Sasaki, Iida, dan Asakura mengintegrasikan GLS dengan equilibrium assignment sebagai convex bilevel problem ([TR-B 1992](https://doi.org/10.1016/0191-2615(92)90008-K)). Untuk dynamic OD, Ashok dan Ben-Akiva memakai state-space model pada deviasi OD/departure rate dan shares ([Transportation Science 2000](https://doi.org/10.1287/trsc.34.1.21.12282)).

**Kecocokan benchmark.** Rendah untuk release saat ini karena path set dan path-link incidence `A` sudah diberikan untuk satu period. Mengulang route assignment menambahkan asumsi yang tidak diminta dan dapat membuat solusi menjauh dari reference yang dibangun memakai `A` resmi.

**Prioritas: P3.** Gunakan hanya jika inspeksi kode/data menunjukkan `A` tidak merepresentasikan loading yang dinilai—belum ada bukti resmi untuk itu.

### 7.6 Regularisasi struktur yang langsung menyasar skor

Tambahkan dua struktur ringan:

1. **OD group regularization:** total flow semua path dalam OD dijaga dekat prior, sementara distribusi antar-path boleh menyesuaikan count.
2. **Destination attraction regularization:** penalti selisih marginal destinasi terhadap prior atau estimasi lintas koridor, karena `S_attr` dinilai eksplisit.

Objective kandidat:

\[
\min_{f\ge0}
\|W_c(Af-c)\|_2^2+\lambda_pD(f,b)
+\lambda_{od}\|G_{od}f-G_{od}b\|_2^2
+\lambda_a\|G_{dest}f-a_0\|_2^2.
\]

`D` dapat berupa L2 atau KL. Ini adalah inferensi dari fungsi skor resmi, bukan formula organizer.

### 7.7 Rekomendasi pipeline Task 4

1. Audit rank, condition number, identical/near-identical columns `A`, dan path observability.
2. Jalankan prior-only, NNLS-only, ridge-NNLS resmi, weighted GLS-NNLS, dan KL-regularized solver.
3. Sweep λ pada skala log dan nilai empat proxy: count residual L1, prior deviation L1, destination marginal, serta stability terhadap bootstrap/noise count.
4. Ensemble dua solusi convex bila satu unggul count fit dan yang lain unggul stability. Karena `A` linear, convex combination tetap non-negatif dan count residual berubah mulus.
5. Pilih λ berdasarkan cross-corridor stability dan synthetic perturbation, bukan hanya satu public score.

Prioritas final Task 4: **weighted NNLS/QP + KL atau group/marginal regularization**.

## 8. Validasi yang meniru kompetisi

### 8.1 Task 1

Gunakan unmasked train sebagai truth. Bagi data berdasarkan hari, bukan baris. Minimal tiga skema:

- rolling month holdout untuk distribution shift;
- incident-like days holdout, dipilih dari penurunan speed/kapasitas yang ekstrem;
- leave-one-corridor-family-out untuk transfer.

Terapkan exact stable mask resmi pada fold holdout. Bangun semua feature setelah masking. Hitung skor per corridor, per regime, lalu rata-rata sama besar seperti evaluator. Laporkan RMSE speed, RMSE flow/lane, queue-regime subset, dan conservation proxy.

### 8.2 Task 2

Karena label resmi tidak dirilis, buat pseudo-benchmark dari train:

1. pilih forecast origin yang berjauhan minimal enam jam;
2. pisahkan `onset` dan `ongoing` dari history yang terlihat;
3. bentuk latent-label surrogate dengan denoised speed/free-speed dan hysteresis;
4. simulasikan penghapusan horizon dan buffer seperti release;
5. nilai IoU per window dan equal-weight per condition.

Semua angka ini hanya proxy. Perubahan kecil public LB tidak cukup bukti; butuh konsistensi lintas pseudo-label definition dan hari.

### 8.3 Task 3

Jangan memakai angka local `score_task3.py` sebagai objective utama karena README resmi menjelaskan boundary fallback membuat `S_LWR` tidak informatif. Gunakan dashboard internal:

- FD violation per link/regime;
- conservation residual L1 pada transisi yang memiliki seluruh komponen;
- low-flow guard rate;
- perubahan Task 1 RMSE setelah physics correction.

Public leaderboard hanya dipakai sebagai validasi eksternal jarang, bukan loop hyperparameter.

### 8.4 Task 4

Karena local reference lebih memeriksa solver daripada rank kompetisi, fokus pada inverse-problem diagnostics: condition number, null-space sensitivity, count bootstrap stability, prior perturbation, dan marginal attraction. Jika ada beberapa synthetic periods dalam train assets, lakukan leave-period/corridor-out.

## 9. Desain ensemble dan ablation

### 9.1 Ensemble Task 1

Gunakan out-of-fold prediction untuk melatih gating ringan:

\[
\hat y=w_1y_{hist}+w_2y_{interp}+w_3y_{GBDT}+w_4y_{LATC/GRIN},
\quad w_i\ge0,\ \sum_iw_i=1.
\]

Bobot boleh bergantung pada regime, panjang gap, queue indicator, distance to observed cell, dan model uncertainty. Hindari unconstrained stacking besar karena jumlah incident days terbatas.

### 9.2 Ensemble Task 2

Gabungkan probabilitas GBDT, STGNN, dan CTM/shockwave:

- GBDT memberi onset score;
- STGNN memberi pola nonlinier ruang–waktu;
- CTM memberi prior propagasi dan membatasi bentuk.

Lakukan calibration dan threshold setelah blending, bukan sebelum.

### 9.3 Ablation wajib

Untuk setiap model, ukur kontribusi:

- tanpa future context Task 1;
- tanpa neighbors/topology;
- tanpa ramp;
- tanpa calendar/historical profile;
- tanpa physics loss/projection;
- adjacency fisik saja vs adaptive saja vs keduanya;
- satu model queue vs experts onset/ongoing;
- ridge vs KL vs attraction regularization Task 4.

Hentikan cabang metode jika tidak meningkatkan sedikitnya dua skema holdout atau memperbaiki satu komponen sambil merusak skor total proxy.

## 10. Estimasi kebutuhan komputasi

| Eksperimen | Perangkat praktis | Waktu relatif | Catatan |
|---|---|---:|---|
| Profil/interpolasi/analog day | CPU, 16–32 GB RAM | sangat rendah | Streaming Parquet |
| LightGBM/CatBoost | CPU 16 core atau 1 GPU | rendah | Sampling contoh membantu |
| LATC/LSTC | CPU/GPU, 32 GB RAM | sedang | Per koridor/channel |
| Kalman smoother/CTM | CPU | rendah–sedang | Sparse state penting |
| GP penuh | tidak disarankan | sangat tinggi | Gunakan sparse/Kronecker |
| BRITS/TCN/STGCN/Graph WaveNet | 1 GPU 12–24 GB | sedang | Model kecil cukup |
| ImputeFormer/PDFormer | 1 GPU 24 GB | sedang–tinggi | Patch/sparse attention |
| Diffusion | 1–4 GPU | tinggi | Sampling submission mahal |
| PINN penuh | 1 GPU, tuning panjang | tinggi/tidak stabil | Shock dan loss balancing |
| Task 4 NNLS/QP/GLS | CPU | sangat rendah | Gunakan sparse solver |
| Task 4 Bayesian MCMC/bilevel | CPU/GPU | tinggi | Nilai praktis belum jelas |

Angka absolut bergantung jumlah link dan format preprocessing; tabel ini adalah perbandingan relatif, bukan benchmark runtime.

## 11. Agenda implementasi bertahap

### Fase A — fondasi yang wajib

1. Reproduksi seluruh baseline resmi dan evaluator lokal.
2. Buat exact train masking dan fold berbasis hari.
3. Task 1: historical median, bidirectional interpolation, LightGBM residual.
4. Task 2: pseudo-label generator, persistence, GBDT direct six-horizon, IoU threshold search.
5. Task 4: ridge-NNLS resmi, λ sweep, rank/conditioning audit.
6. Buat satu validator submission terhadap schema resmi.

### Fase B — model utama

1. Task 1: LATC atau GRIN; ensemble dengan GBDT.
2. Task 1/3: conservation proxy dan soft/QP projection.
3. Task 2: STGCN atau Graph WaveNet; onset/ongoing experts; structured decoding.
4. Task 4: weighted GLS dan KL/group attraction regularization.

### Fase C — peningkatan berisiko

1. ImputeFormer untuk Task 1.
2. PDFormer kecil untuk Task 2.
3. Kalman/CTM hybrid residual model.
4. CSDI/PriSTI atau DiffSTG hanya bila uncertainty memberi gating yang jelas.
5. PINN penuh atau bilevel hanya sebagai riset tambahan.

## 12. Hipotesis eksperimen yang dapat dipalsukan

| ID | Hipotesis | Uji | Kondisi berhenti |
|---|---|---|---|
| H1 | Residual GBDT di atas historical/interpolation lebih baik dari direct GBDT | Fold hari × regime | Tidak konsisten pada ≥2 fold |
| H2 | LATC unggul pada R3, GBDT unggul pada incident | Error per regime/event | Tidak ada complementarity untuk ensemble |
| H3 | Directed graph lebih baik dari undirected | GRIN/STGCN adjacency ablation | Kenaikan di bawah noise seed |
| H4 | Physics projection menaikkan skor gabungan 1+3 | RMSE dan conservation Pareto | RMSE memburuk lebih besar dari gain proxy |
| H5 | Onset/ongoing experts mengalahkan satu queue model | Equal-condition IoU | Salah satu condition turun stabil |
| H6 | Lovász/soft-IoU membantu dibanding BCE | Same architecture/seeds | Mean window IoU tidak naik |
| H7 | CTM features membantu onset incident | Incident-like holdout | Hanya naik pada random days |
| H8 | GLS weighting lebih stabil dari unweighted NNLS | Bootstrap counts | Count fit dan stability tidak membaik |
| H9 | KL prior lebih baik daripada L2 untuk path kecil | Synthetic perturbation/corridor | Attraction atau count residual memburuk |

## 13. Rekomendasi final per task

### Task 1

Pilihan utama: **historical/interpolation features → LightGBM residual + LATC/GRIN ensemble → physics-aware projection**. Ini menggabungkan bias periodik, nonlinear local context, low-rank global structure, topology, dan conservation tanpa bergantung pada satu arsitektur besar.

### Task 2

Pilihan utama: **GBDT + Graph WaveNet/STGCN direct multi-horizon**, dipisah atau diberi condition token untuk onset/ongoing, dengan CTM/shockwave features dan structured IoU decoding. Transformer kecil menjadi challenger; diffusion bukan prioritas awal.

### Task 3

Pilihan utama: **soft conservation loss dan proyeksi pascaprediksi yang konservatif**. Pantau Pareto dengan Task 1. Hindari PINN penuh sampai semua baseline terukur.

### Task 4

Pilihan utama: **sparse weighted NNLS/QP dengan ridge/KL prior dan attraction regularization**. Bayesian dipakai terutama untuk uncertainty/identifiability. Bilevel tidak cocok sebagai default ketika `A` sudah fixed.

## 14. Pemisahan fakta sumber dan inferensi rekomendasi

### Fakta yang langsung didukung sumber

- Struktur data, split, mask, eligibility, target, metrik, dan baseline berasal dari repo resmi TrafficFlowBench.
- Prinsip dan kontribusi setiap metode berasal dari paper atau buku yang ditautkan dekat klaim.
- LWR, Newell, dan CTM memodelkan conservation dan propagasi kinematic wave.
- GRIN dirancang untuk multivariate time-series imputation; DCRNN/STGCN/Graph WaveNet/AGCRN untuk traffic graph forecasting; ImputeFormer untuk spatiotemporal imputation; PDFormer untuk propagation-delay-aware traffic forecasting.
- GLS, entropy, Bayesian, NNLS, dan bilevel adalah keluarga mapan dalam OD estimation.

### Inferensi kompetisi dalam dokumen ini

- Penetapan P0–P3.
- Pilihan ensemble GBDT + LATC/GRIN dan STGNN + CTM.
- Penggunaan pseudo-label/hysteresis untuk Task 2.
- Formulasi soft loss/projection Task 3.
- Penggunaan attraction/group regularization Task 4.
- Estimasi kebutuhan komputasi dan kondisi berhenti eksperimen.

Inferensi tersebut belum menjadi fakta leaderboard. Semua harus diuji dengan protokol pada Bagian 8.

## 15. Bibliografi inti terstruktur

### Dokumentasi benchmark

- TrafficFlowBench organizers. [README dan overview resmi](https://github.com/jacky850/trafficflowbench-public/blob/main/README.md).
- TrafficFlowBench organizers. [Data specification](https://github.com/jacky850/trafficflowbench-public/blob/main/docs/DATA.md).
- TrafficFlowBench organizers. [Scoring specification](https://github.com/jacky850/trafficflowbench-public/blob/main/docs/SCORING_SPEC.md).
- TrafficFlowBench organizers. [Mask specification](https://github.com/jacky850/trafficflowbench-public/blob/main/docs/MASK_SPEC.md).
- TrafficFlowBench organizers. [Baselines](https://github.com/jacky850/trafficflowbench-public/blob/main/docs/BASELINES.md).
- TrafficFlowBench organizers. [Submission schemas](https://github.com/jacky850/trafficflowbench-public/blob/main/docs/SUBMISSION_SCHEMAS.md).

### Traffic-flow theory dan state estimation

- Lighthill, M. J., Whitham, G. B. (1955). [On kinematic waves II: A theory of traffic flow on long crowded roads](https://doi.org/10.1098/rspa.1955.0089).
- Richards, P. I. (1956). [Shock Waves on the Highway](https://doi.org/10.1287/opre.4.1.42).
- Newell, G. F. (1993). [A simplified theory of kinematic waves, Part I](https://doi.org/10.1016/0191-2615(93)90038-C) dan [Part II: Queueing at freeway bottlenecks](https://doi.org/10.1016/0191-2615(93)90039-D).
- Daganzo, C. F. (1994). [The cell transmission model](https://doi.org/10.1016/0191-2615(94)90002-7).
- Treiber, M., Kesting, A. (2013). [*Traffic Flow Dynamics: Data, Models and Simulation*](https://doi.org/10.1007/978-3-642-32460-4).
- Treiber, M., Helbing, D. (2002). [Reconstructing the spatio-temporal traffic dynamics from stationary detector data](https://www.mtreiber.de/publications/Reconstructing_the_spatio-temporal_traffic_dynamic.pdf).
- Wang, Y., Papageorgiou, M. (2005). [Real-time freeway traffic state estimation based on extended Kalman filter](https://doi.org/10.1016/j.trb.2004.03.003).

### Statistik, low-rank, dan imputasi

- Kalman, R. E. (1960). [A New Approach to Linear Filtering and Prediction Problems](https://doi.org/10.1115/1.3662552).
- Box, G. E. P., Jenkins, G. M., Reinsel, G. C. (2008). [*Time Series Analysis*](https://doi.org/10.1002/9781118619193).
- Little, R. J. A., Rubin, D. B. (2019). [*Statistical Analysis with Missing Data*](https://doi.org/10.1002/9781119482260).
- Durbin, J., Koopman, S. J. (2012). [*Time Series Analysis by State Space Methods*](https://doi.org/10.1093/acprof:oso/9780199641178.001.0001).
- Cressie, N. (1993). [*Statistics for Spatial Data*](https://doi.org/10.1002/9781119115151).
- Rasmussen, C. E., Williams, C. K. I. (2006). [*Gaussian Processes for Machine Learning*](https://doi.org/10.7551/mitpress/3206.001.0001).
- Mazumder, R., Hastie, T., Tibshirani, R. (2010). [Spectral Regularization Algorithms for Learning Large Incomplete Matrices](https://www.jmlr.org/papers/v11/mazumder10a.html).
- Yu, H.-F., Rao, N., Dhillon, I. S. (2016). [Temporal Regularized Matrix Factorization](https://proceedings.neurips.cc/paper/2016/hash/85422afb467e9456013a2a51d4dff702-Abstract.html).
- Chen, X., Lei, M., Saunier, N., Sun, L. (2022). [Low-Rank Autoregressive Tensor Completion for Spatiotemporal Traffic Data Imputation](https://doi.org/10.1109/TITS.2021.3113608).
- Chen, X., Chen, Y., Saunier, N., Sun, L. (2021). [Scalable low-rank tensor learning for spatiotemporal traffic data imputation](https://doi.org/10.1016/j.trc.2021.103226).
- Chen, X., He, Z., Sun, L. (2019). [Bayesian tensor decomposition for spatiotemporal traffic data imputation](https://doi.org/10.1016/j.trc.2018.11.003).
- Chen, X. et al. (2019). [Bayesian augmented tensor factorization for traffic imputation](https://doi.org/10.1016/j.trc.2019.03.003).
- Cao, W. et al. (2018). [BRITS](https://proceedings.neurips.cc/paper_files/paper/2018/hash/734e6bfcd358e25ac1db0a4241b95651-Abstract.html).
- Cini, A., Marisca, I., Alippi, C. (2022). [GRIN](https://openreview.net/forum?id=kOu3-S3wJ7).
- Nie, T. et al. (2024). [ImputeFormer](https://doi.org/10.1145/3637528.3671751).
- Yoon, J., Jordon, J., van der Schaar, M. (2018). [GAIN](https://proceedings.mlr.press/v80/yoon18a.html).

### Machine learning dan traffic forecasting

- Chen, T., Guestrin, C. (2016). [XGBoost](https://doi.org/10.1145/2939672.2939785).
- Ke, G. et al. (2017). [LightGBM](https://proceedings.neurips.cc/paper_files/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html).
- Prokhorenkova, L. et al. (2018). [CatBoost](https://proceedings.neurips.cc/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html).
- Li, Y. et al. (2018). [DCRNN](https://arxiv.org/abs/1707.01926).
- Yu, B., Yin, H., Zhu, Z. (2018). [STGCN](https://doi.org/10.24963/ijcai.2018/505).
- Wu, Z. et al. (2019). [Graph WaveNet](https://doi.org/10.24963/ijcai.2019/264).
- Bai, L. et al. (2020). [AGCRN](https://proceedings.neurips.cc/paper_files/paper/2020/hash/ce1aad92b939420fc17005e5461e6f48-Abstract.html).
- Zheng, C. et al. (2020). [GMAN](https://doi.org/10.1609/aaai.v34i01.5477).
- Jiang, J. et al. (2023). [PDFormer](https://doi.org/10.1609/aaai.v37i4.25556).
- Liu, H. et al. (2023). [STAEformer](https://doi.org/10.1145/3583780.3615160).
- Lim, B. et al. (2021). [Temporal Fusion Transformer](https://doi.org/10.1016/j.ijforecast.2021.03.012).
- Nie, Y. et al. (2023). [PatchTST](https://openreview.net/forum?id=Jbdc0vTOcol).
- Rabiner, L. R. (1989). [A tutorial on hidden Markov models](https://doi.org/10.1109/5.18626).
- Cox, D. R. (1972). [Regression Models and Life-Tables](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x).

### Diffusion dan physics-informed learning

- Tashiro, Y. et al. (2021). [CSDI](https://proceedings.neurips.cc/paper_files/paper/2021/hash/cfe8504bda37b575c70ee1a8276f3486-Abstract.html).
- Liu, M. et al. (2023). [PriSTI](https://doi.org/10.1109/ICDE55515.2023.00150).
- Rasul, K. et al. (2021). [TimeGrad](https://proceedings.mlr.press/v139/rasul21a.html).
- Wen, H. et al. (2023). [DiffSTG](https://arxiv.org/abs/2301.13629).
- Raissi, M., Perdikaris, P., Karniadakis, G. E. (2019). [Physics-Informed Neural Networks](https://doi.org/10.1016/j.jcp.2018.10.045).
- Chen, R. T. Q. et al. (2018). [Neural Ordinary Differential Equations](https://proceedings.neurips.cc/paper/2018/hash/69386f6bb1dfed68692a24c8686939b9-Abstract.html).
- Huang, A. J., Agarwal, S. (2022). [Physics-Informed Deep Learning for Traffic State Estimation: Illustrations with LWR and CTM](https://doi.org/10.1109/OJITS.2022.3182925).

### OD/path-flow estimation dan inverse problems

- Van Zuylen, H. J., Willumsen, L. G. (1980). [The Most Likely Trip Matrix Estimated from Traffic Counts](https://doi.org/10.1016/0191-2615(80)90008-9).
- Maher, M. J. (1983). [Bayesian inference on trip matrices from link volumes](https://doi.org/10.1016/0191-2615(83)90030-9).
- Cascetta, E. (1984). [GLS estimation of trip matrices from counts and survey data](https://doi.org/10.1016/0191-2615(84)90012-2).
- Tebaldi, C., West, M. (1998). [Bayesian Inference on Network Traffic Using Link Count Data](https://doi.org/10.1080/01621459.1998.10473707).
- Yang, H., Sasaki, T., Iida, Y., Asakura, Y. (1992). [OD estimation from link counts on congested networks](https://doi.org/10.1016/0191-2615(92)90008-K).
- Ashok, K., Ben-Akiva, M. E. (2000). [Real-time estimation and prediction of time-dependent OD flows](https://doi.org/10.1287/trsc.34.1.21.12282).
- Lawson, C. L., Hanson, R. J. (1995). [*Solving Least Squares Problems*](https://doi.org/10.1137/1.9781611971217).
- Tikhonov, A. N., Arsenin, V. Y. (1977). [*Solutions of Ill-Posed Problems*](https://books.google.com/books?id=ECrvAAAAMAAJ).
- Cascetta, E. (2009). [*Transportation Systems Analysis*](https://doi.org/10.1007/978-0-387-75857-2).
- Ortúzar, J. de D., Willumsen, L. G. (2011). [*Modelling Transport*](https://doi.org/10.1002/9781119993308).

## 16. Revisi setelah audit seluruh paket Kaggle

Bagian sebelumnya disusun dari dokumentasi, kode evaluator, paper, dan buku. Setelah itu paket resmi Kaggle diunduh dan seluruh payload diperiksa. Audit membuka dan mendekode setiap record batch Parquet serta membaca setiap CSV secara chunked, bukan hanya memeriksa nama file atau footer.

### 16.1 Integritas dan ukuran nyata

- Paket berisi 9.688 file dengan ukuran hasil ekstrak 11,54 GiB: 9.434 Parquet dan 240 CSV.
- Semua Parquet dan CSV berhasil dibaca penuh. Tidak ditemukan file rusak, nilai numerik non-finite, speed/flow negatif, atau `pct_observed` di luar 0–100.
- Train truth Task 1 memuat 124.461.792 baris. Jumlah target Task 1 adalah 31.783.763 pada train, 3.451.376 pada validation, dan 3.284.419 pada private.
- `submission_key.csv` memiliki 6.980.503 ID unik: 6.735.795 state, 174.000 queue, dan 70.708 ODME. Satu submission mengandung validation dan private sekaligus.

### 16.2 Dampak pada Task 1

Target train menurut regime adalah 6.205.972 untuk R1, 9.556.107 untuk R2, dan 16.021.684 untuk R3. Jadi R3 memuat sekitar separuh baris target, tetapi evaluator memberi bobot sama pada R1/R2/R3. Training dengan mean loss per baris tanpa pembobotan akan terlalu menekankan R3. Loss dan sampling harus diseimbangkan per panel dan regime agar menyerupai macro-aggregation resmi.

Ukuran panel juga sangat timpang. Train truth berkisar dari 3.459.456 baris dan 44 link pada `D12_I405_S` sampai 27.675.648 baris dan 352 link pada `D7_I405_N`. Raw global batching akan didominasi koridor besar. Gunakan balanced panel/family sampling, panel embeddings, atau model per keluarga dengan parameter bersama.

Rate eligibility tepat 0,764 pada seluruh panel. Ketika satu target dimask, keempat channel `speed_kmh`, `flow_vph`, `occupancy`, dan `density_occ_linear_vehpkm` sama-sama null. Occupancy atau density pada sel target tidak dapat dipakai sebagai shortcut; keduanya hanya berguna dari waktu/link tetangga. Sebaliknya, `pct_observed` dan quality flags tetap tersedia dan layak menjadi fitur reliability.

Queue proxy pada train sangat berbeda antar panel: 0,36% pada `D7_I10_W` sampai 9,73% pada `D7_I405_N`. Standard deviation speed juga 7,17–23,79 km/jam. Ini menguatkan kebutuhan model regime-aware dan corridor-aware. Historical mean cocok sebagai jangkar, tetapi residual model harus menerima kondisi hari berjalan, lokasi bottleneck, dan tetangga terarah.

**Prioritas hasil audit:** P0 tetap historical/interpolation + GBDT residual, tetapi wajib balanced per panel/regime. LATC/GRIN naik nilainya sebagai anggota ensemble karena mask Task 1 bersifat acak pada sel eligible. ImputeFormer tetap challenger. Physics projection harus dituning per panel karena koridor dengan queue langka dan sering memiliki distribusi sangat berbeda.

### 16.3 Dampak pada Task 2

Hanya delapan panel yang masuk Task 2; `D12_I405_N` dan `D12_I405_S` dikecualikan. Setiap split hanya memiliki 80 window: 40 `queue_onset` dan 40 `queue_ongoing`, atau lima per kondisi pada tiap panel. History per split berisi 174.000 baris. Availability aktual sekitar 83,1–83,8%, lebih tinggi dari eligibility global karena seleksi window mensyaratkan coverage minimum.

Queue proxy dari observasi membedakan kondisi secara sangat bersih: seluruh `queue_ongoing` memiliki sedikitnya satu sel queue di history, sedangkan tidak satu pun `queue_onset` memilikinya. Karena itu satu classifier tunggal membuang sinyal kondisi yang sudah diberikan. Gunakan expert terpisah atau condition token dengan kalibrasi threshold terpisah.

Rata-rata speed seluruh jaringan hampir tidak berubah sepanjang history; perubahan mean ratio awal-ke-akhir hanya sekitar -0,016 sampai 0,002. Sinyal onset bukan slope agregat koridor. Ia lokal pada bottleneck dan propagasi upstream. Fitur shockwave, local flow pressure, min/quantile speed ratio, front position, dan directed neighbor differences lebih penting daripada mean global.

Delapan puluh train window terlalu sedikit untuk melatih STGNN besar secara langsung. P0 direvisi menjadi GBDT/TCN kecil + CTM/shockwave features, setelah membuat ribuan pseudo-window dan pseudo-label dari 273 hari train truth. Graph WaveNet/STGCN tetap P1, tetapi hanya sesudah pretraining atau pseudo-window generation; tanpa itu risiko overfit sangat tinggi.

### 16.4 Dampak pada Task 4

Kesepuluh panel memiliki total 35.354 path dan 3.603 link pada operator incidence, tetapi hanya 1.531 link mempunyai count. Connector yang tidak terukur harus dikeluarkan dari residual; mengisinya dengan count nol adalah kesalahan model. Ini sama dengan perilaku builder resmi.

Rank numerik gabungan pada baris terukur hanya 805. Per panel, rank berada pada 35–100 untuk 630–5.050 path; lower bound nullity total adalah 34.549. Ada sekitar 18–50,5 path per satu dimensi rank. Condition number nonzero berkisar 22,9–126,9. Masalah ini jauh lebih underdetermined daripada yang terlihat dari jumlah file.

Weak prior sebelum optimasi masih mempunyai relative L1 link error 0,279–1,399 menurut panel. Prior tidak boleh disalin apa adanya, tetapi solusi count-fit juga tidak boleh bergerak bebas di null space karena `S_dev` dan `S_attr`. Rekomendasi diperkuat: sparse weighted NNLS/QP pada baris terukur, column scaling, ridge/KL prior, dan explicit destination-attraction marginal regularization. Laporkan Pareto antara link fit dan deviasi prior; satu lambda global kemungkinan tidak optimal untuk semua panel.

### 16.5 Urutan eksperimen setelah audit

1. Exact-fold validator dengan macro weighting panel/family/regime.
2. Task 1 balanced GBDT residual memakai bidirectional temporal dan directed spatial features.
3. LATC atau GRIN sebagai ensemble complement, lalu soft physics correction.
4. Task 2 pseudo-window generator dari seluruh train truth, lalu condition-specific GBDT/TCN + CTM; STGNN menjadi challenger.
5. Task 4 measured-row sparse QP/NNLS dengan ridge/KL dan attraction constraints, dituning per panel.
6. ImputeFormer, diffusion, full PINN, dan bilevel tetap tahap akhir.

Rincian angka audit tersedia pada `TRAFFICFLOWBENCH_DATA_AUDIT.md` dan `TRAFFICFLOWBENCH_TASK_ANALYSIS.md` di workspace.

## Penutup

Literatur mendukung satu kesimpulan operasional: benchmark ini paling cocok ditangani dengan model hibrida. Metode statistik dan low-rank memberi baseline stabil; GBDT dan STGNN menangkap nonlinieritas; LWR/CTM menjaga struktur fisik; regularized inverse optimization menyelesaikan ODME. Arsitektur paling baru bukan otomatis pilihan terbaik. Kemenangan lebih mungkin datang dari validasi yang meniru mask dan incident shift, ensemble yang komplementer, serta post-processing yang persis selaras dengan scoring contract.
