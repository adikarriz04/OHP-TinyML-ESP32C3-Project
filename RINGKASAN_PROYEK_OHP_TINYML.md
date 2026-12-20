# Laporan Progres Skripsi OHP TinyML

- Tanggal pembuatan: **12-12-2026 16:26:37**
- Folder proyek: `C:\Users\ADIKARIZ\Downloads\OHP_TinyML_ESP32C3_Project`
- Dokumen dibuat otomatis menggunakan `generate_project_report.py`.

> Catatan: Informasi penelitian yang sudah diketahui digabungkan dengan hasil pemindaian file proyek. Data dari folder merupakan indikasi isi artefak, bukan bukti bahwa seluruh eksperimen telah berhasil atau tervalidasi.

## 1. Tujuan Utama Penelitian

- Mengembangkan sistem klasifikasi gerakan Overhead Press (OHP) menjadi CORRECT dan INCORRECT menggunakan data sensor MPU6050.
- Mengembangkan dan membandingkan model 1D-CNN dan CNN-LSTM.
- Mengevaluasi generalisasi model menggunakan Leave-One-Participant-Out (LOPO).
- Mengonversi model menjadi TensorFlow Lite INT8 dan menjalankannya pada ESP32-C3 menggunakan TensorFlow Lite Micro.
- Mengevaluasi performa klasifikasi dan kinerja sistem embedded.

### Batasan Penelitian

- Klasifikasi biner: CORRECT = 0 dan INCORRECT = 1.
- INCORRECT merupakan kelas gabungan beberapa kesalahan teknik.
- Penelitian berfokus pada embedded systems dan TinyML, bukan diagnosis medis.
- Fitur masukan terdiri dari enam kanal akselerometer dan giroskop.
- Data suhu tidak digunakan sebagai masukan model.

## 2. Perangkat Keras dan Konfigurasi

| Parameter | Konfigurasi |
| --- | --- |
| Microcontroller | ESP32-C3 SuperMini |
| Sensor | MPU6050 |
| I2C SDA | GPIO 1 |
| I2C SCL | GPIO 0 |
| I2C Address | 0x68 |
| Sampling Rate | 50 Hz |
| Accelerometer Range | +/- 2g |
| Gyroscope Range | +/- 500 dps |
| OLED | SSD1306, alamat 0x3C (ukuran perlu dikonfirmasi) |
| MicroSD CS | GPIO 7 |
| Arduino IDE | ESP32 board package 3.3.12 |


## 3. Pipeline Pengambilan Data


### Protokol Perekaman

| Parameter | Nilai |
| --- | --- |
| Participants | 5 |
| Participant IDs | P01-P05 |
| Recordings per class per participant | 10 |
| Initial recordings | 100 |
| Repetitions per set | 12 |
| Load | 7.5 kg |
| Correct protocol | OHP duduk dengan posisi punggung didukung |
| Incorrect protocol | Variasi kesalahan teknik, termasuk ROM dan tempo |


### Fitur Sensor

- `Accel_X_g`
- `Accel_Y_g`
- `Accel_Z_g`
- `Gyro_X_dps`
- `Gyro_Y_dps`
- `Gyro_Z_dps`

## 4. Preprocessing dan Pembentukan Dataset

| Parameter | Nilai |
| --- | --- |
| Sampling rate | 50 Hz |
| Window size | 100 sampel |
| Durasi window | 2 detik |
| Stride | 50 sampel |
| Interval update nominal | 1 detik |
| Input shape | (100, 6) |
| Normalisasi | Z-score |
| Split | Recording-level |


### Hasil Quality Control

| Keterangan | Jumlah |
| --- | --- |
| Rekaman awal | 100 |
| Rekaman dikeluarkan | 2 |
| Window saturasi dikeluarkan | 43 |
| Window dikeluarkan karena timestamp | 0 |
| Window CORRECT | 1205 |
| Window INCORRECT | 804 |
| Total window | 2009 |

Rekaman yang dikeluarkan: `Person02/CORRECT/REC0122` dan `Person02/INCORRECT/REC0036`.

## 5. Pembagian Dataset dan Evaluasi

Evaluasi utama menggunakan Leave-One-Participant-Out (LOPO) dengan lima fold. Satu partisipan menjadi data uji pada setiap fold, sedangkan empat partisipan lainnya menjadi data pengembangan.
Scaler untuk setiap fold harus dihitung hanya menggunakan data pelatihan fold tersebut. Window dari rekaman yang sama tidak boleh tersebar ke partisi berbeda.

## 6. Arsitektur Model


### 1D-CNN

1. Conv1D 32 filter, kernel 5.
2. Batch Normalization dan MaxPooling.
3. Conv1D 64 filter, kernel 5.
4. Batch Normalization dan MaxPooling.
5. Conv1D 96 filter, kernel 3.
6. Global Average Pooling.
7. Dense 64 ReLU.
8. Dropout 0,3.
9. Dense 1 sigmoid.

### CNN-LSTM

1. Conv1D 32 filter, kernel 5.
2. Batch Normalization dan MaxPooling.
3. Conv1D 64 filter, kernel 3.
4. Batch Normalization dan MaxPooling.
5. LSTM 48 unit.
6. Dense 64 ReLU.
7. Dropout 0,3.
8. Dense 1 sigmoid.

Konfigurasi pelatihan yang tercatat: Adam, learning rate 0,001, binary cross-entropy, batch size 32, dan seed 42.

## 7. Hasil Evaluasi LOPO


### 1D-CNN

| Partisipan | Accuracy | Precision INCORRECT | Recall INCORRECT | F1 INCORRECT | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| P01 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| P02 | 0.6000 | 1.0000 | 0.2000 | 0.3333 | 0.6000 | 0.3800 |
| P03 | 0.7000 | 0.6250 | 1.0000 | 0.7692 | 0.7000 | 0.9500 |
| P04 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| P05 | 0.8000 | 0.7143 | 1.0000 | 0.8333 | 0.8000 | 0.9900 |


### 1D-CNN — Rata-rata antarpartisipan

| Metrik | Nilai |
| --- | --- |
| Accuracy | 0.8200 |
| Precision INCORRECT | 0.8679 |
| Recall INCORRECT | 0.8400 |
| F1 INCORRECT | 0.7872 |
| Macro-F1 | 0.7972 |
| Balanced Accuracy | 0.8200 |
| ROC-AUC | 0.8640 |


### 1D-CNN — Pooled confusion matrix

| Aktual | Prediksi CORRECT | Prediksi INCORRECT |
| --- | --- | --- |
| CORRECT | 40 | 10 |
| INCORRECT | 8 | 42 |


### CNN-LSTM

| Partisipan | Accuracy | Precision INCORRECT | Recall INCORRECT | F1 INCORRECT | Balanced Accuracy | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| P01 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| P02 | 0.2500 | 0.1429 | 0.1000 | 0.1176 | 0.2500 | 0.1600 |
| P03 | 0.8500 | 0.8182 | 0.9000 | 0.8571 | 0.8500 | 0.9500 |
| P04 | 0.9000 | 0.8333 | 1.0000 | 0.9091 | 0.9000 | 1.0000 |
| P05 | 0.9500 | 0.9091 | 1.0000 | 0.9524 | 0.9500 | 1.0000 |


### CNN-LSTM — Rata-rata antarpartisipan

| Metrik | Nilai |
| --- | --- |
| Accuracy | 0.7900 |
| Precision INCORRECT | 0.7407 |
| Recall INCORRECT | 0.8000 |
| F1 INCORRECT | 0.7672 |
| Macro-F1 | 0.7863 |
| Balanced Accuracy | 0.7900 |
| ROC-AUC | 0.8220 |


### CNN-LSTM — Pooled confusion matrix

| Aktual | Prediksi CORRECT | Prediksi INCORRECT |
| --- | --- | --- |
| CORRECT | 39 | 11 |
| INCORRECT | 10 | 40 |

**Catatan interpretasi:** hasil di atas merupakan hasil tingkat rekaman dan rata-rata antarpartisipan sebagaimana rekap eksperimen. Jangan mencampurkannya dengan metrik window-level.

### Interpretasi

- 1D-CNN memiliki akurasi gabungan tingkat rekaman 82%.
- CNN-LSTM memiliki akurasi gabungan tingkat rekaman 79%.
- P02 merupakan partisipan dengan kesulitan generalisasi paling menonjol pada kedua model.
- Hasil ini belum membuktikan bahwa perbedaan kedua model signifikan secara statistik.
- Dugaan bahwa sebagian gerakan INCORRECT P02 menyerupai CORRECT masih merupakan hipotesis yang perlu dianalisis lebih lanjut.

## 8. Konversi INT8 dan Deployment ESP32-C3


### 1D-CNN

- **file:** `outputs/final_1dcnn/final_1dcnn_int8.tflite`
- **size:** `50.53 KB`
- **input:** `[1, 100, 6]`
- **input_scale:** `0.0864262581`
- **input_zero_point:** `13`
- **output_scale:** `0.00390625`
- **output_zero_point:** `-128`
- **validation:** `Python validation: 2,009 windows, reported mean/max probability error 0.0.`

### CNN-LSTM

- **keras_file:** `outputs/final_cnn_lstm/final_cnn_lstm.keras`
- **tflite_file:** `outputs/final_cnn_lstm/final_cnn_lstm_int8.tflite`
- **scaler_file:** `outputs/final_cnn_lstm/scaler.json`
- **size:** `44.81 KB`
- **input:** `[1, 100, 6]`
- **input_scale:** `0.0864262581`
- **input_zero_point:** `13`
- **output_scale:** `0.00390625`
- **output_zero_point:** `-128`
- **nodes:** `20`
- **unique_operators:** `9`
- **operators:** `ADD`, `CONV_2D`, `FULLY_CONNECTED`, `LOGISTIC`, `MAX_POOL_2D`, `MUL`, `RESHAPE`, `STRIDED_SLICE`, `UNIDIRECTIONAL_SEQUENCE_LSTM`
- **desktop_validation:**
  - windows: `2009`
  - classification_mismatch: `0`
  - mean_absolute_probability_error: `0.00281796`
  - max_absolute_probability_error: `0.2450285`
- **esp32_test:**
  - test_vectors: `7`
  - parity: `7/7 exact raw INT8 output parity`
  - tensor_arena_used: `10,604 bytes`
  - tensor_arena_capacity: `98,304 bytes`
  - mean_inference_time: `111.67 ms`

### Alur Deployment

1. Memuat model final dan scaler.
2. Mengonversi model ke TFLite INT8.
3. Memeriksa tensor dan parameter kuantisasi.
4. Mengubah model menjadi array C/C++ pada header.
5. Mengintegrasikan TFLite Micro pada Arduino IDE.
6. Mendaftarkan operator model.
7. Mengalokasikan tensor arena.
8. Membaca data MPU6050.
9. Membentuk window 100 × 6.
10. Melakukan normalisasi dan kuantisasi input.
11. Menjalankan inferensi dan membaca probabilitas INCORRECT.
12. Mencatat hasil pengujian.

## 9. Pengujian Firmware yang Sudah Dilakukan


### Pengujian CNN-LSTM terisolasi

- `AllocateTensors()` berhasil.
- Tensor arena terpakai 10.604 byte dari kapasitas 98.304 byte.
- Tujuh test vector menghasilkan parity raw INT8 7/7.
- Rata-rata inference time sekitar 111,67 ms.
- Pengujian tujuh vector tidak dapat dianggap sebagai validasi seluruh dataset.

### Sesi T0001 — CORRECT

- Terdapat 33 keluaran yang tercatat.
- Seluruh keluaran memprediksi CORRECT.
- Rata-rata inference time sekitar 131,45 ms.
- Dropped sample dan dropped log event tercatat nol.
- Sensor read error bertambah hingga 27.
- Sesi ini hanya menguji satu kondisi, sehingga tidak dapat digunakan untuk menyimpulkan akurasi klasifikasi umum.

### Sesi T0002 — Transisi INCORRECT ke CORRECT

- Model sempat menghasilkan prediksi INCORRECT dengan probabilitas tinggi pada sejumlah window.
- Setelah perubahan gerakan, prediksi berubah menjadi CORRECT, dengan keluaran transisi yang belum sepenuhnya stabil.
- Rata-rata inference time berada sekitar 130 ms.
- Sensor read error bertambah hingga 21.
- Ground truth pada log masih konstan INCORRECT walaupun gerakan dilaporkan sudah berubah menjadi CORRECT.
- Karena itu, log T0002 belum dapat digunakan untuk menghitung akurasi setelah transisi.

## 10. Progress yang Sudah Tercapai

- [x] Penetapan tujuan dan batasan penelitian.
- [x] Penetapan kelas CORRECT dan INCORRECT.
- [x] Penetapan enam fitur sensor.
- [x] Pengumpulan 100 rekaman dari lima partisipan.
- [x] Quality control dan pemeriksaan saturasi.
- [x] Pembentukan 2.009 window.
- [x] Implementasi preprocessing dan Z-score scaling.
- [x] Pemisahan data berdasarkan rekaman.
- [x] Implementasi evaluasi LOPO.
- [x] Pengembangan model 1D-CNN.
- [x] Pengembangan model CNN-LSTM.
- [x] Evaluasi kedua model menggunakan LOPO.
- [x] Konversi kedua model ke TFLite INT8.
- [x] Validasi desktop CNN-LSTM INT8 terhadap Keras.
- [x] Registrasi sembilan operator CNN-LSTM pada TFLite Micro.
- [x] Pengujian CNN-LSTM INT8 pada ESP32-C3.
- [x] Pengujian parity tujuh test vector pada ESP32-C3.
- [x] Pengujian awal firmware dengan MPU6050.
- [x] Pengujian awal penyimpanan log ke MicroSD.

## 11. Pekerjaan yang Belum Selesai atau Belum Tervalidasi

- [ ] Audit implementasi sliding window pada firmware.
- [ ] Audit indeks sampel dan konsistensi panjang window.
- [ ] Investigasi sensor read error pada firmware terintegrasi.
- [ ] Pengujian live yang mencakup kedua kelas secara seimbang.
- [ ] Perbaikan pencatatan ground truth saat transisi gerakan.
- [ ] Penambahan event marker dan timestamp transisi.
- [ ] Parity test ESP32 dengan lebih banyak test vector.
- [ ] Pengukuran mean dan P95 inference time pada firmware final.
- [ ] Pengukuran transition detection latency.
- [ ] Pengukuran minimum free heap saat seluruh fitur aktif.
- [ ] Pengukuran ukuran firmware final.
- [ ] Pengukuran sensor read error rate dan dropped sample rate.
- [ ] Pengujian kestabilan sistem dalam sesi panjang.
- [ ] Finalisasi pemilihan model berdasarkan kriteria evaluasi.
- [ ] Finalisasi analisis kesalahan P02.
- [ ] Penyelesaian dokumentasi dan penulisan bab hasil.

## 12. Prioritas Pekerjaan Berikutnya

| Prioritas | Pekerjaan | Tujuan |
| --- | --- | --- |
| 1 | Audit sliding window dan indeks sampel | Memastikan input firmware konsisten dengan window 100 dan stride 50. |
| 2 | Investigasi sensor read error | Memastikan kualitas akuisisi saat seluruh fitur aktif. |
| 3 | Perbaiki ground truth dan event marker | Membuat pengujian transisi dapat dievaluasi. |
| 4 | Uji live CORRECT dan INCORRECT | Menguji kedua kelas pada perangkat. |
| 5 | Perluas parity test ESP32 | Memastikan kesesuaian output model pada lebih banyak input. |
| 6 | Ukur inference time, P95, dan transition latency | Membedakan waktu komputasi dan keterlambatan respons. |
| 7 | Ukur RAM, heap, ukuran firmware, dan reliabilitas | Melengkapi evaluasi kelayakan deployment. |
| 8 | Finalisasi hasil dan penulisan skripsi | Menyusun kesimpulan berdasarkan hasil tervalidasi. |


## 13. Metrik Evaluasi Sistem

| Kategori | Metrik | Keterangan |
| --- | --- | --- |
| Klasifikasi | Accuracy, Precision, Recall, F1 | Nyatakan kelas positif dan level agregasi. |
| Penyimpanan | Model size, firmware size | Pisahkan ukuran model dan firmware. |
| Memori | Tensor arena, minimum free heap | Laporkan tensor arena terpisah dari heap. |
| Komputasi | Mean inference time, P95 | Ukur pada firmware dengan konfigurasi yang dinyatakan. |
| Respons | Transition detection latency | Ukur dari perubahan gerak aktual hingga keputusan berubah. |
| Akuisisi | Sensor read error rate, dropped sample rate | Sertakan denominator. |
| Logging | Dropped log event | Ukur keberhasilan penyimpanan hasil. |

Inference time tidak sama dengan transition detection latency. Window 100 sampel pada 50 Hz memerlukan riwayat data 2 detik, sedangkan stride 50 berarti pembaruan nominal setiap 1 detik.

## 14. Inventaris Folder Proyek

- Total file yang ditemukan: **271**
- Folder yang dikecualikan: `.venv`, `.git`, `build`, `dist`, `__pycache__`, dan direktori cache lainnya.
| Path | Ekstensi | Ukuran |
| --- | --- | --- |
| dataset/Person 1/Correct/REC0077.CSV | .CSV | 130.24 KB |
| dataset/Person 1/Correct/REC0078.CSV | .CSV | 126.47 KB |
| dataset/Person 1/Correct/REC0079.CSV | .CSV | 127.17 KB |
| dataset/Person 1/Correct/REC0080.CSV | .CSV | 131.43 KB |
| dataset/Person 1/Correct/REC0081.CSV | .CSV | 142.92 KB |
| dataset/Person 1/Correct/REC0083.CSV | .CSV | 138.43 KB |
| dataset/Person 1/Correct/REC0084.CSV | .CSV | 144.62 KB |
| dataset/Person 1/Correct/REC0085.CSV | .CSV | 143.70 KB |
| dataset/Person 1/Correct/REC0086.CSV | .CSV | 145.14 KB |
| dataset/Person 1/Correct/REC0087.CSV | .CSV | 144.80 KB |
| dataset/Person 1/Incorrect/REC0088.CSV | .CSV | 95.21 KB |
| dataset/Person 1/Incorrect/REC0089.CSV | .CSV | 95.41 KB |
| dataset/Person 1/Incorrect/REC0090.CSV | .CSV | 92.79 KB |
| dataset/Person 1/Incorrect/REC0091.CSV | .CSV | 86.76 KB |
| dataset/Person 1/Incorrect/REC0092.CSV | .CSV | 100.62 KB |
| dataset/Person 1/Incorrect/REC0093.CSV | .CSV | 94.80 KB |
| dataset/Person 1/Incorrect/REC0094.CSV | .CSV | 89.49 KB |
| dataset/Person 1/Incorrect/REC0096.CSV | .CSV | 93.76 KB |
| dataset/Person 1/Incorrect/REC0097.CSV | .CSV | 81.62 KB |
| dataset/Person 1/Incorrect/REC0098.CSV | .CSV | 101.52 KB |
| dataset/Person 2/Correct/REC0030.CSV | .CSV | 149.18 KB |
| dataset/Person 2/Correct/REC0031.CSV | .CSV | 144.95 KB |
| dataset/Person 2/Correct/REC0032.CSV | .CSV | 157.27 KB |
| dataset/Person 2/Correct/REC0033.CSV | .CSV | 141.93 KB |
| dataset/Person 2/Correct/REC0038.CSV | .CSV | 160.45 KB |
| dataset/Person 2/Correct/REC0039.CSV | .CSV | 139.70 KB |
| dataset/Person 2/Correct/REC0040.CSV | .CSV | 141.81 KB |
| dataset/Person 2/Correct/REC0041.CSV | .CSV | 150.71 KB |
| dataset/Person 2/Correct/REC0120.CSV | .CSV | 142.68 KB |
| dataset/Person 2/Correct/REC0121.CSV | .CSV | 140.47 KB |
| dataset/Person 2/Correct/REC0122.CSV | .CSV | 135.06 KB |
| dataset/Person 2/Incorrect/REC0034.CSV | .CSV | 117.91 KB |
| dataset/Person 2/Incorrect/REC0035.CSV | .CSV | 84.09 KB |
| dataset/Person 2/Incorrect/REC0036.CSV | .CSV | 74.11 KB |
| dataset/Person 2/Incorrect/REC0037.CSV | .CSV | 75.98 KB |
| dataset/Person 2/Incorrect/REC0042.CSV | .CSV | 80.41 KB |
| dataset/Person 2/Incorrect/REC0043.CSV | .CSV | 79.99 KB |
| dataset/Person 2/Incorrect/REC0044.CSV | .CSV | 80.56 KB |
| dataset/Person 2/Incorrect/REC0045.CSV | .CSV | 76.39 KB |
| dataset/Person 2/Incorrect/REC0123.CSV | .CSV | 81.02 KB |
| dataset/Person 2/Incorrect/REC0124.CSV | .CSV | 85.78 KB |
| dataset/Person 2/Incorrect/REC0125.CSV | .CSV | 84.61 KB |
| dataset/Person 3/Correct/REC0046.CSV | .CSV | 107.40 KB |
| dataset/Person 3/Correct/REC0047.CSV | .CSV | 108.89 KB |
| dataset/Person 3/Correct/REC0048.CSV | .CSV | 127.54 KB |
| dataset/Person 3/Correct/REC0049.CSV | .CSV | 117.73 KB |
| dataset/Person 3/Correct/REC0050.CSV | .CSV | 129.60 KB |
| dataset/Person 3/Correct/REC0126.CSV | .CSV | 107.92 KB |
| dataset/Person 3/Correct/REC0127.CSV | .CSV | 116.91 KB |
| dataset/Person 3/Correct/REC0128.CSV | .CSV | 124.14 KB |
| dataset/Person 3/Correct/REC0129.CSV | .CSV | 115.91 KB |
| dataset/Person 3/Correct/REC0130.CSV | .CSV | 122.05 KB |
| dataset/Person 3/Incorrect/REC0051.CSV | .CSV | 109.09 KB |
| dataset/Person 3/Incorrect/REC0052.CSV | .CSV | 96.62 KB |
| dataset/Person 3/Incorrect/REC0053.CSV | .CSV | 84.30 KB |
| dataset/Person 3/Incorrect/REC0054.CSV | .CSV | 86.28 KB |
| dataset/Person 3/Incorrect/REC0055.CSV | .CSV | 96.84 KB |
| dataset/Person 3/Incorrect/REC0131.CSV | .CSV | 96.80 KB |
| dataset/Person 3/Incorrect/REC0132.CSV | .CSV | 85.91 KB |
| dataset/Person 3/Incorrect/REC0133.CSV | .CSV | 97.61 KB |
| dataset/Person 3/Incorrect/REC0134.CSV | .CSV | 99.64 KB |
| dataset/Person 3/Incorrect/REC0135.CSV | .CSV | 102.64 KB |
| dataset/Person 4/Correct/REC0056.CSV | .CSV | 142.53 KB |
| dataset/Person 4/Correct/REC0057.CSV | .CSV | 129.83 KB |
| dataset/Person 4/Correct/REC0058.CSV | .CSV | 136.28 KB |
| dataset/Person 4/Correct/REC0059.CSV | .CSV | 137.49 KB |
| dataset/Person 4/Correct/REC0060.CSV | .CSV | 144.50 KB |
| dataset/Person 4/Correct/REC0061.CSV | .CSV | 143.49 KB |
| dataset/Person 4/Correct/REC0062.CSV | .CSV | 145.82 KB |
| dataset/Person 4/Correct/REC0063.CSV | .CSV | 144.37 KB |
| dataset/Person 4/Correct/REC0064.CSV | .CSV | 136.08 KB |
| dataset/Person 4/Correct/REC0065.CSV | .CSV | 145.79 KB |
| dataset/Person 4/Incorrect/REC0066.CSV | .CSV | 124.26 KB |
| dataset/Person 4/Incorrect/REC0067.CSV | .CSV | 108.31 KB |
| dataset/Person 4/Incorrect/REC0068.CSV | .CSV | 104.66 KB |
| dataset/Person 4/Incorrect/REC0069.CSV | .CSV | 101.01 KB |
| dataset/Person 4/Incorrect/REC0070.CSV | .CSV | 105.21 KB |
| dataset/Person 4/Incorrect/REC0071.CSV | .CSV | 97.08 KB |
| dataset/Person 4/Incorrect/REC0072.CSV | .CSV | 107.16 KB |
| dataset/Person 4/Incorrect/REC0073.CSV | .CSV | 107.52 KB |
| dataset/Person 4/Incorrect/REC0074.CSV | .CSV | 90.26 KB |
| dataset/Person 4/Incorrect/REC0075.CSV | .CSV | 89.03 KB |
| dataset/Person 5/Correct/REC0100.CSV | .CSV | 193.50 KB |
| dataset/Person 5/Correct/REC0101.CSV | .CSV | 161.00 KB |
| dataset/Person 5/Correct/REC0102.CSV | .CSV | 144.99 KB |
| dataset/Person 5/Correct/REC0103.CSV | .CSV | 150.75 KB |
| dataset/Person 5/Correct/REC0104.CSV | .CSV | 134.91 KB |
| dataset/Person 5/Correct/REC0105.CSV | .CSV | 131.32 KB |
| dataset/Person 5/Correct/REC0106.CSV | .CSV | 138.83 KB |
| dataset/Person 5/Correct/REC0107.CSV | .CSV | 134.80 KB |
| dataset/Person 5/Correct/REC0108.CSV | .CSV | 132.06 KB |
| dataset/Person 5/Correct/REC0109.CSV | .CSV | 136.20 KB |
| dataset/Person 5/Incorrect/REC0110.CSV | .CSV | 128.69 KB |
| dataset/Person 5/Incorrect/REC0111.CSV | .CSV | 116.21 KB |
| dataset/Person 5/Incorrect/REC0112.CSV | .CSV | 95.45 KB |
| dataset/Person 5/Incorrect/REC0113.CSV | .CSV | 110.47 KB |
| dataset/Person 5/Incorrect/REC0114.CSV | .CSV | 102.50 KB |
| dataset/Person 5/Incorrect/REC0115.CSV | .CSV | 139.01 KB |
| dataset/Person 5/Incorrect/REC0116.CSV | .CSV | 119.33 KB |
| dataset/Person 5/Incorrect/REC0117.CSV | .CSV | 130.66 KB |
| dataset/Person 5/Incorrect/REC0118.CSV | .CSV | 116.11 KB |
| dataset/Person 5/Incorrect/REC0119.CSV | .CSV | 133.91 KB |
| firmware/ohp_1D_cnn/model_data.h | .h | 315.95 KB |
| firmware/ohp_1D_cnn/ohp_1D_CNN_tflm.ino | .ino | 44.55 KB |
| firmware/ohp_1D_cnn/test_vectors.h | .h | 16.88 KB |
| firmware/ohp_cnn_lstm/ohp_cnn_lstm_tflm/cnn_lstm_test_vectors_metadata.json | .json | 1.92 KB |
| firmware/ohp_cnn_lstm/ohp_cnn_lstm_tflm/model_data.h | .h | 287.72 KB |
| firmware/ohp_cnn_lstm/ohp_cnn_lstm_tflm/ohp_cnn_lstm_tflm.ino | .ino | 44.92 KB |
| firmware/ohp_cnn_lstm/ohp_cnn_lstm_tflm/test_vectors.h | .h | 18.40 KB |
| generate_project_report.py | .py | 39.22 KB |
| make_handover.py | .py | 15.11 KB |
| make_project_notes.py | .py | 8.63 KB |
| OHP_PROJECT_NOTES.txt | .txt | 592.65 KB |
| outputs/all_lopo_recording_metrics.csv | .csv | 497 B |
| outputs/all_lopo_window_metrics.csv | .csv | 1.02 KB |
| outputs/excluded_recordings.csv | .csv | 76 B |
| outputs/final_1dcnn/excluded_recordings.csv | .csv | 76 B |
| outputs/final_1dcnn/final_1dcnn.keras | .keras | 481.99 KB |
| outputs/final_1dcnn/final_1dcnn_float32.tflite | .tflite | 150.35 KB |
| outputs/final_1dcnn/final_1dcnn_int8.tflite | .tflite | 50.53 KB |
| outputs/final_1dcnn/int8_parity_comparison.csv | .csv | 76.92 KB |
| outputs/final_1dcnn/scaler.json | .json | 687 B |
| outputs/final_1dcnn/selected_recordings_manifest.csv | .csv | 14.67 KB |
| outputs/final_1dcnn/tflite_parity_comparison.csv | .csv | 77.19 KB |
| outputs/final_1dcnn/training_history.csv | .csv | 813 B |
| outputs/final_1dcnn/training_summary.json | .json | 761 B |
| outputs/final_1dcnn/window_manifest.csv | .csv | 109.25 KB |
| outputs/final_1dcnn/window_qc.csv | .csv | 3.32 KB |
| outputs/final_cnn_lstm/excluded_recordings.csv | .csv | 76 B |
| outputs/final_cnn_lstm/final_cnn_lstm.keras | .keras | 435.44 KB |
| outputs/final_cnn_lstm/final_cnn_lstm_int8.tflite | .tflite | 44.81 KB |
| outputs/final_cnn_lstm/scaler.json | .json | 687 B |
| outputs/final_cnn_lstm/selected_recordings_manifest.csv | .csv | 9.30 KB |
| outputs/final_cnn_lstm/tflite_metadata.json | .json | 1.38 KB |
| outputs/final_cnn_lstm/training_history.csv | .csv | 809 B |
| outputs/final_cnn_lstm/training_summary.json | .json | 1.03 KB |
| outputs/final_cnn_lstm/window_manifest.csv | .csv | 109.25 KB |
| outputs/final_cnn_lstm/window_qc.csv | .csv | 3.32 KB |
| outputs/lopo/1dcnn/all_lopo_1dcnn_recording_metrics.csv | .csv | 497 B |
| outputs/lopo/1dcnn/all_lopo_1dcnn_window_metrics.csv | .csv | 1.02 KB |
| outputs/lopo/1dcnn/summary_lopo_1dcnn_best_epoch.csv | .csv | 30 B |
| outputs/lopo/1dcnn/summary_lopo_1dcnn_recording.csv | .csv | 524 B |
| outputs/lopo/1dcnn/summary_lopo_1dcnn_window.csv | .csv | 556 B |
| outputs/lopo/1dcnn/test_P01_seed42/confusion_matrix.csv | .csv | 74 B |
| outputs/lopo/1dcnn/test_P01_seed42/history.csv | .csv | 2.96 KB |
| outputs/lopo/1dcnn/test_P01_seed42/metrics_recording.csv | .csv | 146 B |
| outputs/lopo/1dcnn/test_P01_seed42/metrics_window.csv | .csv | 349 B |
| outputs/lopo/1dcnn/test_P01_seed42/model.keras | .keras | 481.99 KB |
| outputs/lopo/1dcnn/test_P01_seed42/predictions_recording.csv | .csv | 1.43 KB |
| outputs/lopo/1dcnn/test_P01_seed42/predictions_window.csv | .csv | 24.54 KB |
| outputs/lopo/1dcnn/test_P01_seed42/scaler.json | .json | 2.88 KB |
| outputs/lopo/1dcnn/test_P01_seed42/split.json | .json | 3.40 KB |
| outputs/lopo/1dcnn/test_P01_seed42/training_log.csv | .csv | 3.05 KB |
| outputs/lopo/1dcnn/test_P02_seed42/confusion_matrix.csv | .csv | 73 B |
| outputs/lopo/1dcnn/test_P02_seed42/history.csv | .csv | 3.14 KB |
| outputs/lopo/1dcnn/test_P02_seed42/metrics_recording.csv | .csv | 176 B |
| outputs/lopo/1dcnn/test_P02_seed42/metrics_window.csv | .csv | 362 B |
| outputs/lopo/1dcnn/test_P02_seed42/model.keras | .keras | 482.02 KB |
| outputs/lopo/1dcnn/test_P02_seed42/predictions_recording.csv | .csv | 1.43 KB |
| outputs/lopo/1dcnn/test_P02_seed42/predictions_window.csv | .csv | 24.21 KB |
| outputs/lopo/1dcnn/test_P02_seed42/scaler.json | .json | 2.88 KB |
| outputs/lopo/1dcnn/test_P02_seed42/split.json | .json | 3.40 KB |
| outputs/lopo/1dcnn/test_P02_seed42/training_log.csv | .csv | 3.24 KB |
| outputs/lopo/1dcnn/test_P03_seed42/confusion_matrix.csv | .csv | 73 B |
| outputs/lopo/1dcnn/test_P03_seed42/history.csv | .csv | 3.74 KB |
| outputs/lopo/1dcnn/test_P03_seed42/metrics_recording.csv | .csv | 178 B |
| outputs/lopo/1dcnn/test_P03_seed42/metrics_window.csv | .csv | 353 B |
| outputs/lopo/1dcnn/test_P03_seed42/model.keras | .keras | 482.02 KB |
| outputs/lopo/1dcnn/test_P03_seed42/predictions_recording.csv | .csv | 1.42 KB |
| outputs/lopo/1dcnn/test_P03_seed42/predictions_window.csv | .csv | 21.40 KB |
| outputs/lopo/1dcnn/test_P03_seed42/scaler.json | .json | 2.88 KB |
| outputs/lopo/1dcnn/test_P03_seed42/split.json | .json | 3.40 KB |
| outputs/lopo/1dcnn/test_P03_seed42/training_log.csv | .csv | 3.86 KB |
| outputs/lopo/1dcnn/test_P04_seed42/confusion_matrix.csv | .csv | 74 B |
| outputs/lopo/1dcnn/test_P04_seed42/history.csv | .csv | 2.62 KB |
| outputs/lopo/1dcnn/test_P04_seed42/metrics_recording.csv | .csv | 146 B |
| outputs/lopo/1dcnn/test_P04_seed42/metrics_window.csv | .csv | 363 B |
| outputs/lopo/1dcnn/test_P04_seed42/model.keras | .keras | 482.03 KB |
| outputs/lopo/1dcnn/test_P04_seed42/predictions_recording.csv | .csv | 1.43 KB |
| outputs/lopo/1dcnn/test_P04_seed42/predictions_window.csv | .csv | 25.31 KB |
| outputs/lopo/1dcnn/test_P04_seed42/scaler.json | .json | 2.88 KB |
| outputs/lopo/1dcnn/test_P04_seed42/split.json | .json | 3.40 KB |
| outputs/lopo/1dcnn/test_P04_seed42/training_log.csv | .csv | 2.70 KB |
| outputs/lopo/1dcnn/test_P05_seed42/confusion_matrix.csv | .csv | 74 B |
| outputs/lopo/1dcnn/test_P05_seed42/history.csv | .csv | 2.36 KB |
| outputs/lopo/1dcnn/test_P05_seed42/metrics_recording.csv | .csv | 191 B |
| outputs/lopo/1dcnn/test_P05_seed42/metrics_window.csv | .csv | 363 B |
| outputs/lopo/1dcnn/test_P05_seed42/model.keras | .keras | 482.03 KB |
| outputs/lopo/1dcnn/test_P05_seed42/predictions_recording.csv | .csv | 1.43 KB |
| outputs/lopo/1dcnn/test_P05_seed42/predictions_window.csv | .csv | 27.86 KB |
| outputs/lopo/1dcnn/test_P05_seed42/scaler.json | .json | 2.88 KB |
| outputs/lopo/1dcnn/test_P05_seed42/split.json | .json | 3.40 KB |
| outputs/lopo/1dcnn/test_P05_seed42/training_log.csv | .csv | 2.44 KB |
| outputs/lopo/cnn_lstm/all_lopo_cnn_lstm_recording_metrics.csv | .csv | 630 B |
| outputs/lopo/cnn_lstm/all_lopo_cnn_lstm_window_metrics.csv | .csv | 1.02 KB |
| outputs/lopo/cnn_lstm/summary_lopo_cnn_lstm_best_epoch.csv | .csv | 33 B |
| outputs/lopo/cnn_lstm/summary_lopo_cnn_lstm_recording.csv | .csv | 512 B |
| outputs/lopo/cnn_lstm/summary_lopo_cnn_lstm_window.csv | .csv | 555 B |
| outputs/lopo/cnn_lstm/test_P01_seed42/confusion_matrix.csv | .csv | 73 B |
| outputs/lopo/cnn_lstm/test_P01_seed42/history.csv | .csv | 2.12 KB |
| outputs/lopo/cnn_lstm/test_P01_seed42/metrics_recording.csv | .csv | 146 B |
| outputs/lopo/cnn_lstm/test_P01_seed42/metrics_window.csv | .csv | 352 B |
| outputs/lopo/cnn_lstm/test_P01_seed42/model.keras | .keras | 435.44 KB |
| outputs/lopo/cnn_lstm/test_P01_seed42/predictions_recording.csv | .csv | 1.43 KB |
| outputs/lopo/cnn_lstm/test_P01_seed42/predictions_window.csv | .csv | 24.61 KB |
| outputs/lopo/cnn_lstm/test_P01_seed42/scaler.json | .json | 2.88 KB |
| outputs/lopo/cnn_lstm/test_P01_seed42/split.json | .json | 3.40 KB |
| outputs/lopo/cnn_lstm/test_P01_seed42/training_log.csv | .csv | 2.19 KB |
| outputs/lopo/cnn_lstm/test_P02_seed42/confusion_matrix.csv | .csv | 74 B |
| outputs/lopo/cnn_lstm/test_P02_seed42/history.csv | .csv | 3.29 KB |
| outputs/lopo/cnn_lstm/test_P02_seed42/metrics_recording.csv | .csv | 210 B |
| outputs/lopo/cnn_lstm/test_P02_seed42/metrics_window.csv | .csv | 354 B |
| outputs/lopo/cnn_lstm/test_P02_seed42/model.keras | .keras | 435.47 KB |
| outputs/lopo/cnn_lstm/test_P02_seed42/predictions_recording.csv | .csv | 1.43 KB |
| outputs/lopo/cnn_lstm/test_P02_seed42/predictions_window.csv | .csv | 24.14 KB |
| outputs/lopo/cnn_lstm/test_P02_seed42/scaler.json | .json | 2.88 KB |
| outputs/lopo/cnn_lstm/test_P02_seed42/split.json | .json | 3.40 KB |
| outputs/lopo/cnn_lstm/test_P02_seed42/training_log.csv | .csv | 3.40 KB |
| outputs/lopo/cnn_lstm/test_P03_seed42/confusion_matrix.csv | .csv | 74 B |
| outputs/lopo/cnn_lstm/test_P03_seed42/history.csv | .csv | 3.07 KB |
| outputs/lopo/cnn_lstm/test_P03_seed42/metrics_recording.csv | .csv | 219 B |
| outputs/lopo/cnn_lstm/test_P03_seed42/metrics_window.csv | .csv | 366 B |
| outputs/lopo/cnn_lstm/test_P03_seed42/model.keras | .keras | 435.47 KB |
| outputs/lopo/cnn_lstm/test_P03_seed42/predictions_recording.csv | .csv | 1.43 KB |
| outputs/lopo/cnn_lstm/test_P03_seed42/predictions_window.csv | .csv | 21.72 KB |
| outputs/lopo/cnn_lstm/test_P03_seed42/scaler.json | .json | 2.88 KB |
| outputs/lopo/cnn_lstm/test_P03_seed42/split.json | .json | 3.40 KB |
| outputs/lopo/cnn_lstm/test_P03_seed42/training_log.csv | .csv | 3.17 KB |
| outputs/lopo/cnn_lstm/test_P04_seed42/confusion_matrix.csv | .csv | 73 B |
| outputs/lopo/cnn_lstm/test_P04_seed42/history.csv | .csv | 3.42 KB |
| outputs/lopo/cnn_lstm/test_P04_seed42/metrics_recording.csv | .csv | 189 B |
| outputs/lopo/cnn_lstm/test_P04_seed42/metrics_window.csv | .csv | 364 B |
| outputs/lopo/cnn_lstm/test_P04_seed42/model.keras | .keras | 435.47 KB |
| outputs/lopo/cnn_lstm/test_P04_seed42/predictions_recording.csv | .csv | 1.43 KB |
| outputs/lopo/cnn_lstm/test_P04_seed42/predictions_window.csv | .csv | 25.32 KB |
| outputs/lopo/cnn_lstm/test_P04_seed42/scaler.json | .json | 2.88 KB |
| outputs/lopo/cnn_lstm/test_P04_seed42/split.json | .json | 3.40 KB |
| outputs/lopo/cnn_lstm/test_P04_seed42/training_log.csv | .csv | 3.54 KB |
| outputs/lopo/cnn_lstm/test_P05_seed42/confusion_matrix.csv | .csv | 73 B |
| outputs/lopo/cnn_lstm/test_P05_seed42/history.csv | .csv | 3.51 KB |
| outputs/lopo/cnn_lstm/test_P05_seed42/metrics_recording.csv | .csv | 191 B |
| outputs/lopo/cnn_lstm/test_P05_seed42/metrics_window.csv | .csv | 350 B |
| outputs/lopo/cnn_lstm/test_P05_seed42/model.keras | .keras | 435.47 KB |
| outputs/lopo/cnn_lstm/test_P05_seed42/predictions_recording.csv | .csv | 1.43 KB |
| outputs/lopo/cnn_lstm/test_P05_seed42/predictions_window.csv | .csv | 28.12 KB |
| outputs/lopo/cnn_lstm/test_P05_seed42/scaler.json | .json | 2.88 KB |
| outputs/lopo/cnn_lstm/test_P05_seed42/split.json | .json | 3.40 KB |
| outputs/lopo/cnn_lstm/test_P05_seed42/training_log.csv | .csv | 3.63 KB |
| outputs/selected_recordings_manifest.csv | .csv | 9.30 KB |
| outputs/summary_lopo_recording.csv | .csv | 524 B |
| outputs/summary_lopo_window.csv | .csv | 556 B |
| outputs/window_manifest.csv | .csv | 109.25 KB |
| outputs/window_qc.csv | .csv | 3.32 KB |
| PROJECT_HANDOVER.md | .md | 14.43 KB |
| README.md | .md | 10.09 KB |
| requirements.txt | .txt | 85 B |
| src/analyze_int8_parity.py | .py | 2.29 KB |
| src/config.py | .py | 603 B |
| src/convert_cnn_lstm_int8.py | .py | 13.99 KB |
| src/convert_tflite.py | .py | 6.63 KB |
| src/convert_tflite_to_header.py | .py | 1.16 KB |
| src/export_tflite.py | .py | 5.15 KB |
| src/generate_1D_cnn_headers.py | .py | 7.57 KB |
| src/generate_cnn_lstm_headers.py | .py | 19.91 KB |
| src/inspect_tflite.py | .py | 1.84 KB |
| src/models.py | .py | 1.60 KB |
| src/preprocessing.py | .py | 8.06 KB |
| src/quantize_int8.py | .py | 8.88 KB |
| src/train.py | .py | 14.97 KB |
| src/train_final_1dcnn.py | .py | 7.22 KB |
| src/train_final_cnn_lstm.py | .py | 9.87 KB |


## 15. Ringkasan Isi File Proyek

Bagian ini dibuat dari pemindaian file yang ditemukan di folder proyek. Konten CSV diringkas secara numerik; data mentah tidak disalin seluruhnya.

### CSV: `dataset/Person 1/Correct/REC0077.CSV`

- Jumlah baris data: **1209**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1209 | 0.00000 | 1208.00000 | 604.00000 |
| Elapsed_us | 1209 | 3993456510.00000 | 4017616483.00000 | 4005536460.98180 |
| Accel_X_g | 1209 | 41338.00000 | 24201311.00000 | 12121288.98180 |
| Accel_Y_g | 1209 | -0.25684 | 0.97900 | 0.00400 |
| Accel_Z_g | 1209 | -1.58691 | -0.28247 | -0.96966 |
| Gyro_X_dps | 1209 | -0.27881 | 0.15283 | -0.03899 |
| Gyro_Y_dps | 1209 | -55.12977 | 35.51145 | -2.45115 |
| Gyro_Z_dps | 1209 | -66.65649 | 33.37405 | -2.21532 |
| Accel_Saturated | 1209 | -88.96183 | 40.87023 | -2.53721 |
| Gyro_Saturated | 1209 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Correct/REC0078.CSV`

- Jumlah baris data: **1179**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1179 | 0.00000 | 1178.00000 | 589.00000 |
| Elapsed_us | 1179 | 4141476441.00000 | 4165036507.00000 | 4153256458.18490 |
| Accel_X_g | 1179 | 46138.00000 | 23606204.00000 | 11826155.18490 |
| Accel_Y_g | 1179 | -0.27173 | 1.00610 | -0.06465 |
| Accel_Z_g | 1179 | -1.43823 | -0.32617 | -0.96343 |
| Gyro_X_dps | 1179 | -0.11230 | 0.28809 | 0.02568 |
| Gyro_Y_dps | 1179 | -28.59542 | 24.01527 | -2.46932 |
| Gyro_Z_dps | 1179 | -68.25954 | 27.52672 | -2.94987 |
| Accel_Saturated | 1179 | -103.11450 | 58.45802 | -2.43893 |
| Gyro_Saturated | 1179 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Correct/REC0079.CSV`

- Jumlah baris data: **1183**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1183 | 0.00000 | 1182.00000 | 591.00000 |
| Elapsed_us | 1183 | 4261556511.00000 | 4285196375.00000 | 4273376457.27050 |
| Accel_X_g | 1183 | 49406.00000 | 23689270.00000 | 11869352.27050 |
| Accel_Y_g | 1183 | -0.31323 | 1.77954 | -0.06478 |
| Accel_Z_g | 1183 | -1.48315 | 0.08081 | -0.94916 |
| Gyro_X_dps | 1183 | -0.25220 | 0.15869 | 0.01398 |
| Gyro_Y_dps | 1183 | -46.90076 | 27.54198 | -2.95364 |
| Gyro_Z_dps | 1183 | -59.61832 | 84.10687 | -2.28893 |
| Accel_Saturated | 1183 | -110.16794 | 64.88550 | -3.53123 |
| Gyro_Saturated | 1183 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Correct/REC0080.CSV`

- Jumlah baris data: **1248**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1248 | 0.00000 | 1247.00000 | 623.50000 |
| Elapsed_us | 1248 | 73129195.00000 | 98070135.00000 | 85599168.63301 |
| Accel_X_g | 1248 | 43172.00000 | 24984112.00000 | 12513145.63301 |
| Accel_Y_g | 1248 | -0.30835 | 1.63965 | 0.01072 |
| Accel_Z_g | 1248 | -1.46021 | 0.20776 | -0.93313 |
| Gyro_X_dps | 1248 | -0.20825 | 0.23633 | 0.04185 |
| Gyro_Y_dps | 1248 | -31.74046 | 38.42748 | -2.63167 |
| Gyro_Z_dps | 1248 | -97.78626 | 61.14504 | -2.59555 |
| Accel_Saturated | 1248 | -160.44275 | 58.19847 | -3.44724 |
| Gyro_Saturated | 1248 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Correct/REC0081.CSV`

- Jumlah baris data: **1342**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1342 | 0.00000 | 1341.00000 | 670.50000 |
| Elapsed_us | 1342 | 115229198.00000 | 142049067.00000 | 128639162.50298 |
| Accel_X_g | 1342 | 46352.00000 | 26866221.00000 | 13456316.50298 |
| Accel_Y_g | 1342 | -0.29541 | 1.25146 | 0.02667 |
| Accel_Z_g | 1342 | -1.46582 | 0.23853 | -0.88986 |
| Gyro_X_dps | 1342 | -0.15845 | 0.21338 | -0.00278 |
| Gyro_Y_dps | 1342 | -38.00000 | 25.75573 | -2.36002 |
| Gyro_Z_dps | 1342 | -88.04580 | 31.41985 | -2.15506 |
| Accel_Saturated | 1342 | -92.96183 | 56.24427 | -3.15539 |
| Gyro_Saturated | 1342 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Correct/REC0083.CSV`

- Jumlah baris data: **1296**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1296 | 0.00000 | 1295.00000 | 647.50000 |
| Elapsed_us | 1296 | 442549172.00000 | 468449066.00000 | 455499161.90895 |
| Accel_X_g | 1296 | 45205.00000 | 25945099.00000 | 12995194.90895 |
| Accel_Y_g | 1296 | -0.33105 | 1.48486 | -0.06854 |
| Accel_Z_g | 1296 | -1.42651 | 0.00806 | -0.93385 |
| Gyro_X_dps | 1296 | -0.17261 | 0.14526 | -0.02889 |
| Gyro_Y_dps | 1296 | -36.77863 | 29.92366 | -2.04592 |
| Gyro_Z_dps | 1296 | -73.63359 | 33.28244 | -2.02246 |
| Accel_Saturated | 1296 | -110.01527 | 56.79389 | -2.85847 |
| Gyro_Saturated | 1296 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Correct/REC0084.CSV`

- Jumlah baris data: **1356**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1356 | 0.00000 | 1355.00000 | 677.50000 |
| Elapsed_us | 1356 | 569009197.00000 | 596109067.00000 | 582559166.49779 |
| Accel_X_g | 1356 | 48242.00000 | 27148112.00000 | 13598211.49779 |
| Accel_Y_g | 1356 | -0.29224 | 1.35669 | -0.05085 |
| Accel_Z_g | 1356 | -1.46509 | -0.01221 | -0.92410 |
| Gyro_X_dps | 1356 | -0.18506 | 0.17847 | -0.01747 |
| Gyro_Y_dps | 1356 | -22.91603 | 28.48855 | -2.10699 |
| Gyro_Z_dps | 1356 | -86.18320 | 25.58779 | -2.21159 |
| Accel_Saturated | 1356 | -129.34351 | 52.33588 | -3.06775 |
| Gyro_Saturated | 1356 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Correct/REC0085.CSV`

- Jumlah baris data: **1353**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1353 | 0.00000 | 1352.00000 | 676.00000 |
| Elapsed_us | 1353 | 751709253.00000 | 778749272.00000 | 765229168.17738 |
| Accel_X_g | 1353 | 49921.00000 | 27089940.00000 | 13569836.17738 |
| Accel_Y_g | 1353 | -0.17358 | 1.19482 | 0.02444 |
| Accel_Z_g | 1353 | -1.47461 | -0.04004 | -0.94993 |
| Gyro_X_dps | 1353 | -0.14868 | 0.18457 | 0.01465 |
| Gyro_Y_dps | 1353 | -32.80916 | 41.09924 | -1.71032 |
| Gyro_Z_dps | 1353 | -66.51908 | 17.60305 | -2.93913 |
| Accel_Saturated | 1353 | -96.80916 | 52.48855 | -2.32806 |
| Gyro_Saturated | 1353 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Correct/REC0086.CSV`

- Jumlah baris data: **1368**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1368 | 0.00000 | 1367.00000 | 683.50000 |
| Elapsed_us | 1368 | 825129176.00000 | 852469073.00000 | 838799168.51023 |
| Accel_X_g | 1368 | 39818.00000 | 27379715.00000 | 13709810.51023 |
| Accel_Y_g | 1368 | -0.11792 | 1.20825 | 0.05406 |
| Accel_Z_g | 1368 | -1.54175 | 0.00635 | -0.94947 |
| Gyro_X_dps | 1368 | -0.12085 | 0.13232 | -0.00103 |
| Gyro_Y_dps | 1368 | -26.09160 | 41.61832 | -1.73744 |
| Gyro_Z_dps | 1368 | -75.96947 | 24.83969 | -2.73551 |
| Accel_Saturated | 1368 | -109.02290 | 53.09924 | -2.56856 |
| Gyro_Saturated | 1368 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Correct/REC0087.CSV`

- Jumlah baris data: **1363**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1363 | 0.00000 | 1362.00000 | 681.00000 |
| Elapsed_us | 1363 | 919249244.00000 | 946489257.00000 | 932869166.71167 |
| Accel_X_g | 1363 | 39921.00000 | 27279934.00000 | 13659843.71167 |
| Accel_Y_g | 1363 | -0.19214 | 1.17163 | 0.02744 |
| Accel_Z_g | 1363 | -1.44214 | -0.02271 | -0.95633 |
| Gyro_X_dps | 1363 | -0.14868 | 0.16797 | 0.01090 |
| Gyro_Y_dps | 1363 | -31.67939 | 48.67176 | -1.67538 |
| Gyro_Z_dps | 1363 | -92.91603 | 34.61069 | -2.62283 |
| Accel_Saturated | 1363 | -104.24428 | 51.38931 | -2.45636 |
| Gyro_Saturated | 1363 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Incorrect/REC0088.CSV`

- Jumlah baris data: **876**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 876 | 0.00000 | 875.00000 | 437.50000 |
| Elapsed_us | 876 | 1000589162.00000 | 1018089088.00000 | 1009339166.08447 |
| Accel_X_g | 876 | 44689.00000 | 17544615.00000 | 8794693.08447 |
| Accel_Y_g | 876 | -0.26440 | 1.22656 | 0.30251 |
| Accel_Z_g | 876 | -1.88916 | 0.20532 | -0.86292 |
| Gyro_X_dps | 876 | -0.03662 | 0.65137 | 0.20495 |
| Gyro_Y_dps | 876 | -52.80916 | 97.93893 | -0.30573 |
| Gyro_Z_dps | 876 | -63.90840 | 64.04580 | -3.54920 |
| Accel_Saturated | 876 | -94.68702 | 63.72519 | -3.27361 |
| Gyro_Saturated | 876 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Incorrect/REC0089.CSV`

- Jumlah baris data: **876**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 876 | 0.00000 | 875.00000 | 437.50000 |
| Elapsed_us | 876 | 1120589149.00000 | 1138089283.00000 | 1129339162.39954 |
| Accel_X_g | 876 | 37373.00000 | 17537507.00000 | 8787386.39954 |
| Accel_Y_g | 876 | -0.26294 | 1.36206 | 0.26123 |
| Accel_Z_g | 876 | -1.69556 | 0.15723 | -0.86244 |
| Gyro_X_dps | 876 | -0.29639 | 0.46045 | 0.10442 |
| Gyro_Y_dps | 876 | -65.54198 | 78.88550 | -1.56234 |
| Gyro_Z_dps | 876 | -81.00764 | 97.17558 | -3.04943 |
| Accel_Saturated | 876 | -112.76336 | 78.73283 | -2.49413 |
| Gyro_Saturated | 876 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Incorrect/REC0090.CSV`

- Jumlah baris data: **854**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 854 | 0.00000 | 853.00000 | 426.50000 |
| Elapsed_us | 854 | 1197709200.00000 | 1214769246.00000 | 1206239170.57494 |
| Accel_X_g | 854 | 37655.00000 | 17097701.00000 | 8567625.57494 |
| Accel_Y_g | 854 | -0.12939 | 1.86816 | 0.31427 |
| Accel_Z_g | 854 | -1.65332 | 0.14038 | -0.88372 |
| Gyro_X_dps | 854 | -0.23315 | 0.42187 | 0.08558 |
| Gyro_Y_dps | 854 | -79.09924 | 73.70992 | -1.79661 |
| Gyro_Z_dps | 854 | -57.41985 | 87.54198 | -2.37830 |
| Accel_Saturated | 854 | -92.85497 | 61.83206 | -3.28496 |
| Gyro_Saturated | 854 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Incorrect/REC0091.CSV`

- Jumlah baris data: **798**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 798 | 0.00000 | 797.00000 | 398.50000 |
| Elapsed_us | 798 | 1553369255.00000 | 1569309610.00000 | 1561339158.27444 |
| Accel_X_g | 798 | 43482.00000 | 15983837.00000 | 8013385.27444 |
| Accel_Y_g | 798 | -0.14648 | 1.46167 | 0.29800 |
| Accel_Z_g | 798 | -1.62256 | 0.06567 | -0.87409 |
| Gyro_X_dps | 798 | -0.23584 | 0.51465 | 0.12812 |
| Gyro_Y_dps | 798 | -71.43511 | 81.02290 | -0.79651 |
| Gyro_Z_dps | 798 | -72.30534 | 68.21374 | -3.63376 |
| Accel_Saturated | 798 | -113.17558 | 70.68702 | -3.10897 |
| Gyro_Saturated | 798 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Incorrect/REC0092.CSV`

- Jumlah baris data: **926**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 926 | 0.00000 | 925.00000 | 462.50000 |
| Elapsed_us | 926 | 1591569254.00000 | 1610069255.00000 | 1600819163.46328 |
| Accel_X_g | 926 | 36142.00000 | 18536143.00000 | 9286051.46328 |
| Accel_Y_g | 926 | -0.18066 | 1.39600 | 0.34633 |
| Accel_Z_g | 926 | -1.53271 | 0.23999 | -0.84274 |
| Gyro_X_dps | 926 | -0.20093 | 0.41455 | 0.08704 |
| Gyro_Y_dps | 926 | -51.57252 | 84.50381 | -1.75845 |
| Gyro_Z_dps | 926 | -86.62595 | 66.07633 | -0.37978 |
| Accel_Saturated | 926 | -103.35878 | 115.49619 | -0.80125 |
| Gyro_Saturated | 926 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Incorrect/REC0093.CSV`

- Jumlah baris data: **872**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 872 | 0.00000 | 871.00000 | 435.50000 |
| Elapsed_us | 872 | 1730629160.00000 | 1748049075.00000 | 1739339166.24312 |
| Accel_X_g | 872 | 41682.00000 | 17461597.00000 | 8751688.24312 |
| Accel_Y_g | 872 | 0.00928 | 0.72070 | 0.34211 |
| Accel_Z_g | 872 | -1.51489 | -0.03857 | -0.91311 |
| Gyro_X_dps | 872 | -0.26196 | 0.46582 | 0.06791 |
| Gyro_Y_dps | 872 | -49.08397 | 70.64122 | -1.77892 |
| Gyro_Z_dps | 872 | -79.23664 | 83.75572 | -1.29039 |
| Accel_Saturated | 872 | -93.08397 | 61.37405 | 0.50067 |
| Gyro_Saturated | 872 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Incorrect/REC0094.CSV`

- Jumlah baris data: **839**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 839 | 0.00000 | 838.00000 | 419.00000 |
| Elapsed_us | 839 | 34315501.00000 | 51075369.00000 | 42695465.15733 |
| Accel_X_g | 839 | 55435.00000 | 16815303.00000 | 8435399.15733 |
| Accel_Y_g | 839 | 0.06006 | 1.25732 | 0.40008 |
| Accel_Z_g | 839 | -1.65356 | 0.12622 | -0.82766 |
| Gyro_X_dps | 839 | -0.19800 | 0.49341 | 0.18134 |
| Gyro_Y_dps | 839 | -50.35115 | 70.82442 | -1.89963 |
| Gyro_Z_dps | 839 | -70.48855 | 52.47328 | -3.21486 |
| Accel_Saturated | 839 | -129.70993 | 64.87023 | -3.20651 |
| Gyro_Saturated | 839 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Incorrect/REC0096.CSV`

- Jumlah baris data: **872**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 872 | 0.00000 | 871.00000 | 435.50000 |
| Elapsed_us | 872 | 91675867.00000 | 109095500.00000 | 100385464.33945 |
| Accel_X_g | 872 | 40999.00000 | 17460632.00000 | 8750596.33945 |
| Accel_Y_g | 872 | -0.20703 | 1.37744 | 0.24456 |
| Accel_Z_g | 872 | -1.62427 | 0.13330 | -0.87308 |
| Gyro_X_dps | 872 | -0.33154 | 0.43530 | -0.06938 |
| Gyro_Y_dps | 872 | -67.98473 | 59.60305 | -0.66288 |
| Gyro_Z_dps | 872 | -65.43511 | 59.00763 | -2.14063 |
| Accel_Saturated | 872 | -119.32825 | 56.21374 | -3.56433 |
| Gyro_Saturated | 872 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Incorrect/REC0097.CSV`

- Jumlah baris data: **756**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 756 | 0.00000 | 755.00000 | 377.50000 |
| Elapsed_us | 756 | 151995697.00000 | 167095372.00000 | 159545462.59392 |
| Accel_X_g | 756 | 44196.00000 | 15143871.00000 | 7593961.59392 |
| Accel_Y_g | 756 | -0.00806 | 1.41479 | 0.38461 |
| Accel_Z_g | 756 | -1.73022 | 0.09009 | -0.85583 |
| Gyro_X_dps | 756 | -0.36377 | 0.34351 | -0.01428 |
| Gyro_Y_dps | 756 | -69.95420 | 58.62595 | -0.32069 |
| Gyro_Z_dps | 756 | -81.64886 | 64.96183 | -2.77501 |
| Accel_Saturated | 756 | -95.17558 | 52.48855 | -4.27327 |
| Gyro_Saturated | 756 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 1/Incorrect/REC0098.CSV`

- Jumlah baris data: **933**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 933 | 0.00000 | 932.00000 | 466.00000 |
| Elapsed_us | 933 | 200435509.00000 | 219075753.00000 | 209755463.14469 |
| Accel_X_g | 933 | 38845.00000 | 18679089.00000 | 9358799.14469 |
| Accel_Y_g | 933 | -0.58228 | 1.37183 | -0.04408 |
| Accel_Z_g | 933 | -1.70044 | 0.12988 | -0.85447 |
| Gyro_X_dps | 933 | -0.47168 | 0.15039 | -0.16789 |
| Gyro_Y_dps | 933 | -44.12214 | 46.33588 | -1.43374 |
| Gyro_Z_dps | 933 | -109.46565 | 78.48855 | -0.84513 |
| Accel_Saturated | 933 | -155.20610 | 82.16794 | -3.64714 |
| Gyro_Saturated | 933 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 2/Correct/REC0030.CSV`

- Jumlah baris data: **1409**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1409 | 0.00000 | 1408.00000 | 704.00000 |
| Elapsed_us | 1409 | 119163542.00000 | 147323477.00000 | 133243461.39603 |
| Accel_X_g | 1409 | 43662.00000 | 28203597.00000 | 14123581.39603 |
| Accel_Y_g | 1409 | -0.57959 | 1.66577 | -0.12491 |
| Accel_Z_g | 1409 | -1.58838 | -0.09082 | -0.81595 |
| Gyro_X_dps | 1409 | -0.15112 | 0.44556 | 0.11649 |
| Gyro_Y_dps | 1409 | -46.21374 | 39.14504 | -1.41269 |
| Gyro_Z_dpsAccel_Saturated | 1409 | -158.13741 | 161.93893 | -0.26411 |
| Gyro_Saturated | 1409 | -103.93893 | 175.25191 | 0.87448 |


### CSV: `dataset/Person 2/Correct/REC0031.CSV`

- Jumlah baris data: **1369**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1369 | 0.00000 | 1368.00000 | 684.00000 |
| Elapsed_us | 1369 | 187703466.00000 | 215063377.00000 | 201383460.67860 |
| Accel_X_g | 1369 | 28442.00000 | 27388353.00000 | 13708436.67860 |
| Accel_Y_g | 1369 | -0.55396 | 1.53223 | -0.20227 |
| Accel_Z_g | 1369 | -1.55005 | -0.06714 | -0.85274 |
| Gyro_X_dps | 1369 | -0.24097 | 0.43823 | 0.13721 |
| Gyro_Y_dps | 1369 | -35.48092 | 36.76336 | -1.85168 |
| Gyro_Z_dpsAccel_Saturated | 1369 | -137.77100 | 157.34351 | -0.71949 |
| Gyro_Saturated | 1369 | -90.59542 | 167.17557 | 1.12181 |


### CSV: `dataset/Person 2/Correct/REC0032.CSV`

- Jumlah baris data: **1484**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1484 | 0.00000 | 1483.00000 | 741.50000 |
| Elapsed_us | 1484 | 236043466.00000 | 265703471.00000 | 250873459.19609 |
| Accel_X_g | 1484 | 29401.00000 | 29689406.00000 | 14859394.19609 |
| Accel_Y_g | 1484 | -0.54077 | 1.88916 | -0.15801 |
| Accel_Z_g | 1484 | -1.56104 | -0.08008 | -0.82271 |
| Gyro_X_dps | 1484 | -0.36230 | 0.41724 | 0.11366 |
| Gyro_Y_dps | 1484 | -32.33588 | 40.76336 | -2.07752 |
| Gyro_Z_dpsAccel_Saturated | 1484 | -153.48091 | 164.74809 | -0.39198 |
| Gyro_Saturated | 1484 | -97.92367 | 182.53435 | 0.98538 |


### CSV: `dataset/Person 2/Correct/REC0033.CSV`

- Jumlah baris data: **1340**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1340 | 0.00000 | 1339.00000 | 669.50000 |
| Elapsed_us | 1340 | 301383441.00000 | 328163357.00000 | 314773462.82388 |
| Accel_X_g | 1340 | 27426.00000 | 26807342.00000 | 13417447.82388 |
| Accel_Y_g | 1340 | -0.57422 | 1.77002 | -0.23237 |
| Accel_Z_g | 1340 | -1.54858 | -0.09546 | -0.85511 |
| Gyro_X_dps | 1340 | -0.19824 | 0.41309 | 0.12026 |
| Gyro_Y_dps | 1340 | -32.74809 | 33.84733 | -1.68487 |
| Gyro_Z_dpsAccel_Saturated | 1340 | -142.64122 | 178.48856 | -0.43474 |
| Gyro_Saturated | 1340 | -96.74809 | 180.48856 | 0.81343 |


### CSV: `dataset/Person 2/Correct/REC0038.CSV`

- Jumlah baris data: **1513**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1513 | 0.00000 | 1512.00000 | 756.00000 |
| Elapsed_us | 1513 | 365649469.00000 | 395889569.00000 | 380769459.29610 |
| Accel_X_g | 1513 | 40969.00000 | 30281069.00000 | 15160959.29610 |
| Accel_Y_g | 1513 | -0.69629 | 1.49072 | -0.17451 |
| Accel_Z_g | 1513 | -1.54907 | 0.20703 | -0.75252 |
| Gyro_X_dps | 1513 | -0.31201 | 0.39233 | 0.06485 |
| Gyro_Y_dps | 1513 | -49.37405 | 49.75573 | -2.00223 |
| Gyro_Z_dpsAccel_Saturated | 1513 | -133.20610 | 181.23665 | -0.56437 |
| Gyro_Saturated | 1513 | -103.06870 | 213.63359 | 0.80641 |


### CSV: `dataset/Person 2/Correct/REC0039.CSV`

- Jumlah baris data: **1318**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1318 | 0.00000 | 1317.00000 | 658.50000 |
| Elapsed_us | 1318 | 411629469.00000 | 437969462.00000 | 424799462.81715 |
| Accel_X_g | 1318 | 40693.00000 | 26380686.00000 | 13210686.81715 |
| Accel_Y_g | 1318 | -0.65820 | 1.70288 | -0.32250 |
| Accel_Z_g | 1318 | -1.62378 | -0.04614 | -0.83471 |
| Gyro_X_dps | 1318 | -0.26416 | 0.37500 | 0.08783 |
| Gyro_Y_dps | 1318 | -29.61832 | 21.90840 | -2.31536 |
| Gyro_Z_dpsAccel_Saturated | 1318 | -102.73283 | 154.71756 | -2.61686 |
| Gyro_Saturated | 1318 | -106.39695 | 56.21374 | -2.19398 |


### CSV: `dataset/Person 2/Correct/REC0040.CSV`

- Jumlah baris data: **1338**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1338 | 0.00000 | 1337.00000 | 668.50000 |
| Elapsed_us | 1338 | 471229599.00000 | 497969363.00000 | 484599464.72496 |
| Accel_X_g | 1338 | 38969.00000 | 26778733.00000 | 13408834.72496 |
| Accel_Y_g | 1338 | -0.68677 | 1.59424 | -0.30985 |
| Accel_Z_g | 1338 | -1.58472 | -0.07202 | -0.82913 |
| Gyro_X_dps | 1338 | -0.23047 | 0.32935 | 0.09785 |
| Gyro_Y_dps | 1338 | -26.06107 | 48.47328 | -1.84351 |
| Gyro_Z_dpsAccel_Saturated | 1338 | -126.59542 | 199.84734 | -0.35872 |
| Gyro_Saturated | 1338 | -90.47328 | 191.29771 | 0.61109 |


### CSV: `dataset/Person 2/Correct/REC0041.CSV`

- Jumlah baris data: **1435**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1435 | 0.00000 | 1434.00000 | 717.00000 |
| Elapsed_us | 1435 | 47229554.00000 | 75909441.00000 | 61569460.64460 |
| Accel_X_g | 1435 | 31190.00000 | 28711077.00000 | 14371096.64460 |
| Accel_Y_g | 1435 | -0.69067 | 1.99994 | -0.22054 |
| Accel_Z_g | 1435 | -1.55347 | -0.03809 | -0.78903 |
| Gyro_X_dps | 1435 | -0.44189 | 0.29639 | 0.06221 |
| Gyro_Y_dps | 1435 | -44.25954 | 58.07634 | -1.58168 |
| Gyro_Z_dpsAccel_Saturated | 1435 | -160.73282 | 154.25954 | -0.52544 |
| Gyro_Saturated | 1435 | -131.38931 | 207.08397 | 0.95407 |


### CSV: `dataset/Person 2/Correct/REC0120.CSV`

- Jumlah baris data: **1347**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1347 | 0.00000 | 1346.00000 | 673.00000 |
| Elapsed_us | 1347 | 115244545.00000 | 142164360.00000 | 128704450.72829 |
| Accel_X_g | 1347 | 36174.00000 | 26955989.00000 | 13496079.72829 |
| Accel_Y_g | 1347 | -0.68555 | 1.45312 | -0.18260 |
| Accel_Z_g | 1347 | -1.55835 | -0.04321 | -0.78789 |
| Gyro_X_dps | 1347 | -0.36987 | 0.40308 | 0.09245 |
| Gyro_Y_dps | 1347 | -27.45038 | 34.51908 | -1.82356 |
| Gyro_Z_dps | 1347 | -142.30534 | 154.73282 | -0.36334 |
| Accel_Saturated | 1347 | -105.32825 | 173.51144 | 1.07220 |
| Gyro_Saturated | 1347 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 2/Correct/REC0121.CSV`

- Jumlah baris data: **1327**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1327 | 0.00000 | 1326.00000 | 663.00000 |
| Elapsed_us | 1327 | 149644509.00000 | 176164360.00000 | 162904453.32705 |
| Accel_X_g | 1327 | 28527.00000 | 26548378.00000 | 13288471.32705 |
| Accel_Y_g | 1327 | -0.62769 | 1.75464 | -0.21725 |
| Accel_Z_g | 1327 | -1.43726 | -0.07275 | -0.81501 |
| Gyro_X_dps | 1327 | -0.26562 | 0.34497 | 0.09617 |
| Gyro_Y_dps | 1327 | -34.97710 | 42.01527 | -1.81380 |
| Gyro_Z_dps | 1327 | -127.78626 | 181.00763 | -0.62590 |
| Accel_Saturated | 1327 | -96.22900 | 175.52672 | 0.49672 |
| Gyro_Saturated | 1327 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 2/Correct/REC0122.CSV`

- Jumlah baris data: **1276**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1276 | 0.00000 | 1275.00000 | 637.50000 |
| Elapsed_us | 1276 | 192044468.00000 | 217544475.00000 | 204794453.72100 |
| Accel_X_g | 1276 | 33200.00000 | 25533207.00000 | 12783185.72100 |
| Accel_Y_g | 1276 | -0.68530 | 1.63525 | -0.22989 |
| Accel_Z_g | 1276 | -1.50488 | -0.11328 | -0.80204 |
| Gyro_X_dps | 1276 | -0.25439 | 0.42847 | 0.07604 |
| Gyro_Y_dps | 1276 | -42.74809 | 44.82443 | -1.71411 |
| Gyro_Z_dps | 1276 | -102.03053 | 181.19084 | -0.67707 |
| Accel_Saturated | 1276 | -95.03817 | 188.73282 | 0.92750 |
| Gyro_Saturated | 1276 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 2/Incorrect/REC0034.CSV`

- Jumlah baris data: **1093**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1093 | 0.00000 | 1092.00000 | 546.00000 |
| Elapsed_us | 1093 | 367283429.00000 | 389123546.00000 | 378203453.11345 |
| Accel_X_g | 1093 | 43943.00000 | 21884060.00000 | 10963967.11345 |
| Accel_Y_g | 1093 | -0.48608 | 1.99994 | -0.11116 |
| Accel_Z_g | 1093 | -1.51660 | -0.00122 | -0.84045 |
| Gyro_X_dps | 1093 | -0.36353 | 0.59985 | 0.31885 |
| Gyro_Y_dps | 1093 | -39.54198 | 56.03053 | -1.72304 |
| Gyro_Z_dpsAccel_Saturated | 1093 | -142.44275 | 63.74046 | -3.27746 |
| Gyro_Saturated | 1093 | -95.38931 | 35.78626 | -2.43825 |


### CSV: `dataset/Person 2/Incorrect/REC0035.CSV`

- Jumlah baris data: **781**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 781 | 0.00000 | 780.00000 | 390.00000 |
| Elapsed_us | 781 | 417943464.00000 | 433543475.00000 | 425743462.74008 |
| Accel_X_g | 781 | 44908.00000 | 15644919.00000 | 7844906.74008 |
| Accel_Y_g | 781 | -0.32324 | 1.99994 | -0.01428 |
| Accel_Z_g | 781 | -1.49951 | -0.06226 | -0.82077 |
| Gyro_X_dps | 781 | -0.20703 | 0.64551 | 0.39649 |
| Gyro_Y_dps | 781 | -37.90840 | 29.26718 | -2.00203 |
| Gyro_Z_dpsAccel_Saturated | 781 | -167.70993 | 98.21374 | -2.52076 |
| Gyro_Saturated | 781 | -110.45802 | 54.24427 | -3.00881 |


### CSV: `dataset/Person 2/Incorrect/REC0036.CSV`

- Jumlah baris data: **692**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 692 | 0.00000 | 691.00000 | 345.50000 |
| Elapsed_us | 692 | 471183726.00000 | 485003543.00000 | 478093454.33815 |
| Accel_X_g | 692 | 35750.00000 | 13855567.00000 | 6945478.33815 |
| Accel_Y_g | 692 | -0.18408 | 1.99994 | 0.12529 |
| Accel_Z_g | 692 | -1.51001 | -0.03149 | -0.81228 |
| Gyro_X_dps | 692 | -0.19897 | 0.61011 | 0.40319 |
| Gyro_Y_dps | 692 | -37.29771 | 34.56488 | -1.59290 |
| Gyro_Z_dpsAccel_Saturated | 692 | -152.24428 | 88.47328 | -1.05410 |
| Gyro_Saturated | 692 | -109.61832 | 126.74809 | 0.19298 |


### CSV: `dataset/Person 2/Incorrect/REC0037.CSV`

- Jumlah baris data: **710**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 710 | 0.00000 | 709.00000 | 354.50000 |
| Elapsed_us | 710 | 552083436.00000 | 566263984.00000 | 559173454.41127 |
| Accel_X_g | 710 | 25955.00000 | 14206503.00000 | 7115973.41127 |
| Accel_Y_g | 710 | -0.19604 | 1.99994 | 0.17255 |
| Accel_Z_g | 710 | -1.40649 | -0.02100 | -0.79474 |
| Gyro_X_dps | 710 | -0.53198 | 0.65356 | 0.40161 |
| Gyro_Y_dps | 710 | -31.19084 | 41.63359 | -2.04208 |
| Gyro_Z_dpsAccel_Saturated | 710 | -116.79389 | 90.73283 | -0.23597 |
| Gyro_Saturated | 710 | -102.53435 | 135.26718 | 0.50543 |


### CSV: `dataset/Person 2/Incorrect/REC0042.CSV`

- Jumlah baris data: **745**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 745 | 0.00000 | 744.00000 | 372.00000 |
| Elapsed_us | 745 | 116129447.00000 | 131009554.00000 | 123569458.40134 |
| Accel_X_g | 745 | 26905.00000 | 14907012.00000 | 7466916.40134 |
| Accel_Y_g | 745 | -0.63208 | 1.99994 | -0.10651 |
| Accel_Z_g | 745 | -1.64429 | 0.18213 | -0.74337 |
| Gyro_X_dps | 745 | -0.50952 | 0.43750 | 0.20649 |
| Gyro_Y_dps | 745 | -40.88550 | 51.02290 | -1.98061 |
| Gyro_Z_dpsAccel_Saturated | 745 | -170.67175 | 151.12978 | 0.10925 |
| Gyro_Saturated | 745 | -138.50381 | 166.35115 | 0.29958 |


### CSV: `dataset/Person 2/Incorrect/REC0043.CSV`

- Jumlah baris data: **740**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 740 | 0.00000 | 739.00000 | 369.50000 |
| Elapsed_us | 740 | 141209495.00000 | 155990364.00000 | 148599456.63378 |
| Accel_X_g | 740 | 31674.00000 | 14812543.00000 | 7421635.63378 |
| Accel_Y_g | 740 | -0.59131 | 1.99994 | -0.10440 |
| Accel_Z_g | 740 | -1.59424 | 0.36230 | -0.73975 |
| Gyro_X_dps | 740 | -0.57495 | 0.45508 | 0.21145 |
| Gyro_Y_dps | 740 | -44.30534 | 61.98473 | -2.15979 |
| Gyro_Z_dpsAccel_Saturated | 740 | -198.48856 | 178.10687 | -0.20642 |
| Gyro_Saturated | 740 | -120.99236 | 170.51909 | 0.40411 |


### CSV: `dataset/Person 2/Incorrect/REC0044.CSV`

- Jumlah baris data: **746**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 746 | 0.00000 | 745.00000 | 372.50000 |
| Elapsed_us | 746 | 185229641.00000 | 200130936.00000 | 192679462.87399 |
| Accel_X_g | 746 | 40258.00000 | 14941553.00000 | 7490079.87399 |
| Accel_Y_g | 746 | -0.68164 | 1.99994 | -0.11668 |
| Accel_Z_g | 746 | -1.58472 | 0.33057 | -0.74125 |
| Gyro_X_dps | 746 | -0.96313 | 0.47314 | 0.23585 |
| Gyro_Y_dps | 746 | -59.26717 | 68.41222 | -1.30332 |
| Gyro_Z_dpsAccel_Saturated | 746 | -215.41985 | 152.13741 | 0.71330 |
| Gyro_Saturated | 746 | -154.88550 | 161.72519 | -0.41446 |


### CSV: `dataset/Person 2/Incorrect/REC0045.CSV`

- Jumlah baris data: **708**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 708 | 0.00000 | 707.00000 | 353.50000 |
| Elapsed_us | 708 | 235229618.00000 | 249369366.00000 | 242299464.59181 |
| Accel_X_g | 708 | 38567.00000 | 14178315.00000 | 7108413.59181 |
| Accel_Y_g | 708 | -0.68652 | 1.99994 | -0.15474 |
| Accel_Z_g | 708 | -1.59619 | 0.26660 | -0.77954 |
| Gyro_X_dps | 708 | -0.48584 | 0.45825 | 0.26370 |
| Gyro_Y_dps | 708 | -47.43512 | 62.45802 | -1.59790 |
| Gyro_Z_dpsAccel_Saturated | 708 | -116.82442 | 115.20611 | -0.42399 |
| Gyro_Saturated | 708 | -132.68703 | 160.58015 | -1.09962 |


### CSV: `dataset/Person 2/Incorrect/REC0123.CSV`

- Jumlah baris data: **752**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 752 | 0.00000 | 751.00000 | 375.50000 |
| Elapsed_us | 752 | 306024533.00000 | 321044546.00000 | 313534458.27793 |
| Accel_X_g | 752 | 35903.00000 | 15055916.00000 | 7545828.27793 |
| Accel_Y_g | 752 | -0.56860 | 1.59448 | -0.08302 |
| Accel_Z_g | 752 | -1.57983 | 0.00171 | -0.77095 |
| Gyro_X_dps | 752 | -0.33911 | 0.41455 | 0.18134 |
| Gyro_Y_dps | 752 | -35.69466 | 47.57252 | -2.65945 |
| Gyro_Z_dps | 752 | -110.29008 | 153.52672 | 0.30760 |
| Accel_Saturated | 752 | -110.15267 | 156.85497 | 0.00217 |
| Gyro_Saturated | 752 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 2/Incorrect/REC0124.CSV`

- Jumlah baris data: **796**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 796 | 0.00000 | 795.00000 | 397.50000 |
| Elapsed_us | 796 | 341104432.00000 | 357004361.00000 | 349054450.35050 |
| Accel_X_g | 796 | 26562.00000 | 15926491.00000 | 7976580.35050 |
| Accel_Y_g | 796 | -0.66040 | 1.99994 | -0.01192 |
| Accel_Z_g | 796 | -1.55859 | 0.15015 | -0.74445 |
| Gyro_X_dps | 796 | -0.48437 | 0.48413 | 0.20341 |
| Gyro_Y_dps | 796 | -32.32061 | 43.98473 | -2.16265 |
| Gyro_Z_dps | 796 | -114.80916 | 150.18321 | -0.41992 |
| Accel_Saturated | 796 | -109.40458 | 172.93130 | 0.53276 |
| Gyro_Saturated | 796 | 0.00000 | 1.00000 | 0.00126 |


### CSV: `dataset/Person 2/Incorrect/REC0125.CSV`

- Jumlah baris data: **786**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 786 | 0.00000 | 785.00000 | 392.50000 |
| Elapsed_us | 786 | 407324436.00000 | 423024503.00000 | 415174449.85623 |
| Accel_X_g | 786 | 19682.00000 | 15719749.00000 | 7869695.85623 |
| Accel_Y_g | 786 | -0.50952 | 1.96948 | 0.03945 |
| Accel_Z_g | 786 | -1.49902 | 0.12646 | -0.71130 |
| Gyro_X_dps | 786 | -0.39355 | 0.45874 | 0.18918 |
| Gyro_Y_dps | 786 | -32.80916 | 61.90840 | -2.03729 |
| Gyro_Z_dps | 786 | -115.02290 | 141.49619 | -0.16547 |
| Accel_Saturated | 786 | -108.41222 | 191.51144 | 0.27380 |
| Gyro_Saturated | 786 | 0.00000 | 1.00000 | 0.00127 |


### CSV: `dataset/Person 3/Correct/REC0046.CSV`

- Jumlah baris data: **1014**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1014 | 0.00000 | 1013.00000 | 506.50000 |
| Elapsed_us | 1014 | 91245434.00000 | 111505794.00000 | 101375456.78994 |
| Accel_X_g | 1014 | 27279.00000 | 20287639.00000 | 10157301.78994 |
| Accel_Y_g | 1014 | -1.01758 | 1.04102 | -0.20137 |
| Accel_Z_g | 1014 | -1.49512 | 1.99994 | -0.59745 |
| Gyro_X_dps | 1014 | -0.56714 | 0.67847 | 0.01916 |
| Gyro_Y_dps | 1014 | -300.68701 | 182.96184 | -5.97906 |
| Gyro_Z_dpsAccel_Saturated | 1014 | -165.23665 | 151.05344 | -0.92016 |
| Gyro_Saturated | 1014 | -372.32062 | 298.47330 | -1.19195 |


### CSV: `dataset/Person 3/Correct/REC0047.CSV`

- Jumlah baris data: **1023**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1023 | 0.00000 | 1022.00000 | 511.00000 |
| Elapsed_us | 1023 | 249265456.00000 | 269705361.00000 | 259485451.45161 |
| Accel_X_g | 1023 | 43616.00000 | 20483521.00000 | 10263611.45161 |
| Accel_Y_g | 1023 | -0.68945 | 0.93481 | -0.25462 |
| Accel_Z_g | 1023 | -1.59692 | 1.99994 | -0.73741 |
| Gyro_X_dps | 1023 | -0.55225 | 0.61865 | 0.03957 |
| Gyro_Y_dps | 1023 | -295.54199 | 176.45801 | -3.87985 |
| Gyro_Z_dpsAccel_Saturated | 1023 | -96.48855 | 151.26718 | -0.49428 |
| Gyro_Saturated | 1023 | -367.72519 | 210.83969 | -5.85469 |


### CSV: `dataset/Person 3/Correct/REC0048.CSV`

- Jumlah baris data: **1197**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1197 | 0.00000 | 1196.00000 | 598.00000 |
| Elapsed_us | 1197 | 393765467.00000 | 417685463.00000 | 405725455.56307 |
| Accel_X_g | 1197 | 30455.00000 | 23950451.00000 | 11990443.56307 |
| Accel_Y_g | 1197 | -0.59131 | 0.95044 | -0.24087 |
| Accel_Z_g | 1197 | -1.59180 | 1.99994 | -0.60289 |
| Gyro_X_dps | 1197 | -0.37891 | 0.46777 | 0.05601 |
| Gyro_Y_dps | 1197 | -313.54199 | 220.82443 | -6.19110 |
| Gyro_Z_dpsAccel_Saturated | 1197 | -85.78626 | 166.97710 | -0.04203 |
| Gyro_Saturated | 1197 | -364.65649 | 253.67938 | -0.87731 |


### CSV: `dataset/Person 3/Correct/REC0049.CSV`

- Jumlah baris data: **1105**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1105 | 0.00000 | 1104.00000 | 552.00000 |
| Elapsed_us | 1105 | 495545434.00000 | 517625369.00000 | 506585457.09140 |
| Accel_X_g | 1105 | 24623.00000 | 22104558.00000 | 11064646.09140 |
| Accel_Y_g | 1105 | -0.71460 | 0.87891 | -0.23842 |
| Accel_Z_g | 1105 | -1.58594 | 1.99994 | -0.60123 |
| Gyro_X_dps | 1105 | -0.69482 | 0.41821 | 0.02927 |
| Gyro_Y_dps | 1105 | -309.35876 | 229.64885 | -4.58198 |
| Gyro_Z_dpsAccel_Saturated | 1105 | -99.61832 | 152.18321 | -0.75716 |
| Gyro_Saturated | 1105 | -381.67938 | 256.79388 | -0.60599 |


### CSV: `dataset/Person 3/Correct/REC0050.CSV`

- Jumlah baris data: **1214**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1214 | 0.00000 | 1213.00000 | 606.50000 |
| Elapsed_us | 1214 | 557265468.00000 | 581525361.00000 | 569395456.46870 |
| Accel_X_g | 1214 | 36037.00000 | 24295930.00000 | 12166025.46870 |
| Accel_Y_g | 1214 | -0.76855 | 0.97388 | -0.22616 |
| Accel_Z_g | 1214 | -1.59863 | 1.99994 | -0.58730 |
| Gyro_X_dps | 1214 | -0.37427 | 1.02588 | 0.01781 |
| Gyro_Y_dps | 1214 | -251.02290 | 173.51144 | -5.89558 |
| Gyro_Z_dpsAccel_Saturated | 1214 | -125.74046 | 152.27481 | 2.47371 |
| Gyro_Saturated | 1214 | -351.06870 | 283.55725 | 0.05965 |


### CSV: `dataset/Person 3/Correct/REC0126.CSV`

- Jumlah baris data: **1020**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1020 | 0.00000 | 1019.00000 | 509.50000 |
| Elapsed_us | 1020 | 87184545.00000 | 107564620.00000 | 97374456.15784 |
| Accel_X_g | 1020 | 37950.00000 | 20418025.00000 | 10227861.15784 |
| Accel_Y_g | 1020 | -0.58667 | 0.93677 | -0.16064 |
| Accel_Z_g | 1020 | -1.68018 | 1.99994 | -0.73645 |
| Gyro_X_dps | 1020 | -0.18774 | 0.44702 | 0.06143 |
| Gyro_Y_dps | 1020 | -254.27481 | 175.34351 | -5.52982 |
| Gyro_Z_dps | 1020 | -187.58778 | 153.72519 | 0.58202 |
| Accel_Saturated | 1020 | -367.14505 | 265.23663 | -2.21943 |
| Gyro_Saturated | 1020 | 0.00000 | 1.00000 | 0.00098 |


### CSV: `dataset/Person 3/Correct/REC0127.CSV`

- Jumlah baris data: **1096**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1096 | 0.00000 | 1095.00000 | 547.50000 |
| Elapsed_us | 1096 | 229104454.00000 | 251004411.00000 | 240054453.95347 |
| Accel_X_g | 1096 | 26337.00000 | 21926294.00000 | 10976336.95347 |
| Accel_Y_g | 1096 | -0.70093 | 0.94507 | -0.24888 |
| Accel_Z_g | 1096 | -1.68848 | 1.73242 | -0.67948 |
| Gyro_X_dps | 1096 | -0.38159 | 0.56152 | 0.03722 |
| Gyro_Y_dps | 1096 | -282.25955 | 165.95419 | -5.72582 |
| Gyro_Z_dps | 1096 | -175.23665 | 159.96947 | 0.18896 |
| Accel_Saturated | 1096 | -356.83969 | 279.43512 | -2.29115 |
| Gyro_Saturated | 1096 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 3/Correct/REC0128.CSV`

- Jumlah baris data: **1163**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1163 | 0.00000 | 1162.00000 | 581.00000 |
| Elapsed_us | 1163 | 286044994.00000 | 309284361.00000 | 297664456.57954 |
| Accel_X_g | 1163 | 27185.00000 | 23266552.00000 | 11646647.57954 |
| Accel_Y_g | 1163 | -0.97632 | 0.96582 | -0.24272 |
| Accel_Z_g | 1163 | -1.63110 | 1.99994 | -0.67241 |
| Gyro_X_dps | 1163 | -0.29321 | 0.49561 | 0.02361 |
| Gyro_Y_dps | 1163 | -299.31299 | 174.59541 | -6.41875 |
| Gyro_Z_dps | 1163 | -184.99237 | 178.21375 | -0.66914 |
| Accel_Saturated | 1163 | -388.32062 | 261.31299 | 0.09448 |
| Gyro_Saturated | 1163 | 0.00000 | 1.00000 | 0.00086 |


### CSV: `dataset/Person 3/Correct/REC0129.CSV`

- Jumlah baris data: **1086**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1086 | 0.00000 | 1085.00000 | 542.50000 |
| Elapsed_us | 1086 | 366024526.00000 | 387724484.00000 | 376874451.25599 |
| Accel_X_g | 1086 | 29968.00000 | 21729926.00000 | 10879893.25599 |
| Accel_Y_g | 1086 | -1.37378 | 1.15991 | -0.28629 |
| Accel_Z_g | 1086 | -1.61816 | 1.94263 | -0.76722 |
| Gyro_X_dps | 1086 | -0.27563 | 0.83911 | 0.03083 |
| Gyro_Y_dps | 1086 | -218.99237 | 208.56488 | -5.04948 |
| Gyro_Z_dps | 1086 | -179.25191 | 175.40459 | -0.23571 |
| Accel_Saturated | 1086 | -406.59543 | 271.81680 | -0.69335 |
| Gyro_Saturated | 1086 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 3/Correct/REC0130.CSV`

- Jumlah baris data: **1143**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1143 | 0.00000 | 1142.00000 | 571.00000 |
| Elapsed_us | 1143 | 474164468.00000 | 497005532.00000 | 485584458.82502 |
| Accel_X_g | 1143 | 31714.00000 | 22872778.00000 | 11451704.82502 |
| Accel_Y_g | 1143 | -0.77710 | 1.12720 | -0.25012 |
| Accel_Z_g | 1143 | -1.69897 | 1.99994 | -0.63073 |
| Gyro_X_dps | 1143 | -0.34766 | 0.44043 | 0.00732 |
| Gyro_Y_dps | 1143 | -272.53436 | 222.71756 | -4.49934 |
| Gyro_Z_dps | 1143 | -142.56488 | 159.72519 | -0.58201 |
| Accel_Saturated | 1143 | -340.70230 | 297.26718 | -0.40344 |
| Gyro_Saturated | 1143 | 0.00000 | 1.00000 | 0.00087 |


### CSV: `dataset/Person 3/Incorrect/REC0051.CSV`

- Jumlah baris data: **1005**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1005 | 0.00000 | 1004.00000 | 502.00000 |
| Elapsed_us | 1005 | 605285433.00000 | 625365466.00000 | 615325452.57711 |
| Accel_X_g | 1005 | 33864.00000 | 20113897.00000 | 10073883.57711 |
| Accel_Y_g | 1005 | -1.77441 | 0.92920 | -0.27157 |
| Accel_Z_g | 1005 | -1.56177 | 1.87891 | -0.61966 |
| Gyro_X_dps | 1005 | -0.32153 | 0.89575 | -0.01884 |
| Gyro_Y_dps | 1005 | -278.94656 | 201.17557 | -5.33661 |
| Gyro_Z_dpsAccel_Saturated | 1005 | -110.50381 | 148.01527 | 0.01267 |
| Gyro_Saturated | 1005 | -362.15268 | 243.41985 | -0.40292 |


### CSV: `dataset/Person 3/Incorrect/REC0052.CSV`

- Jumlah baris data: **889**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 889 | 0.00000 | 888.00000 | 444.00000 |
| Elapsed_us | 889 | 659265473.00000 | 677025364.00000 | 668145451.38245 |
| Accel_X_g | 889 | 29963.00000 | 17789854.00000 | 8909941.38245 |
| Accel_Y_g | 889 | -0.77588 | 1.02930 | -0.30096 |
| Accel_Z_g | 889 | -1.58716 | 1.48853 | -0.80404 |
| Gyro_X_dps | 889 | -0.31592 | 0.45166 | -0.02995 |
| Gyro_Y_dps | 889 | -244.67175 | 107.67939 | -4.81960 |
| Gyro_Z_dpsAccel_Saturated | 889 | -130.44275 | 147.83206 | -0.05722 |
| Gyro_Saturated | 889 | -372.96182 | 238.73282 | -2.47845 |


### CSV: `dataset/Person 3/Incorrect/REC0053.CSV`

- Jumlah baris data: **776**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 776 | 0.00000 | 775.00000 | 387.50000 |
| Elapsed_us | 776 | 737965467.00000 | 753465361.00000 | 745715451.62758 |
| Accel_X_g | 776 | 38003.00000 | 15537897.00000 | 7787987.62758 |
| Accel_Y_g | 776 | -0.84424 | 1.08813 | -0.21897 |
| Accel_Z_g | 776 | -1.68237 | 1.91553 | -0.58749 |
| Gyro_X_dps | 776 | -0.22803 | 0.53882 | -0.00370 |
| Gyro_Y_dps | 776 | -245.81679 | 159.28244 | -7.84353 |
| Gyro_Z_dpsAccel_Saturated | 776 | -121.61832 | 133.84734 | 2.01690 |
| Gyro_Saturated | 776 | -344.47330 | 283.48093 | 3.76326 |


### CSV: `dataset/Person 3/Incorrect/REC0054.CSV`

- Jumlah baris data: **794**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 794 | 0.00000 | 793.00000 | 396.50000 |
| Elapsed_us | 794 | 761285459.00000 | 777145547.00000 | 769215449.46222 |
| Accel_X_g | 794 | 43410.00000 | 15903498.00000 | 7973400.46222 |
| Accel_Y_g | 794 | -0.89331 | 1.27856 | -0.23442 |
| Accel_Z_g | 794 | -1.61206 | 1.99994 | -0.66878 |
| Gyro_X_dps | 794 | -0.52881 | 0.36572 | -0.05215 |
| Gyro_Y_dps | 794 | -69.00764 | 151.25191 | -0.37708 |
| Gyro_Z_dpsAccel_Saturated | 794 | -189.78625 | 123.05344 | -0.42089 |
| Gyro_Saturated | 794 | -373.77100 | 164.06107 | -5.31588 |


### CSV: `dataset/Person 3/Incorrect/REC0055.CSV`

- Jumlah baris data: **889**
- Jumlah kolom: **14**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dpsAccel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 889 | 0.00000 | 888.00000 | 444.00000 |
| Elapsed_us | 889 | 817285508.00000 | 835045505.00000 | 826165448.96288 |
| Accel_X_g | 889 | 37390.00000 | 17797387.00000 | 8917330.96288 |
| Accel_Y_g | 889 | -0.81958 | 1.08374 | -0.24223 |
| Accel_Z_g | 889 | -1.73828 | 1.99994 | -0.65240 |
| Gyro_X_dps | 889 | -0.36597 | 0.36353 | -0.04525 |
| Gyro_Y_dps | 889 | -200.88550 | 151.23665 | -2.92364 |
| Gyro_Z_dpsAccel_Saturated | 889 | -115.32825 | 135.95419 | 0.43940 |
| Gyro_Saturated | 889 | -371.55725 | 274.25955 | -0.72371 |


### CSV: `dataset/Person 3/Incorrect/REC0131.CSV`

- Jumlah baris data: **890**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 890 | 0.00000 | 889.00000 | 444.50000 |
| Elapsed_us | 890 | 717224679.00000 | 735004485.00000 | 726114448.45056 |
| Accel_X_g | 890 | 31651.00000 | 17811457.00000 | 8921420.45056 |
| Accel_Y_g | 890 | -1.19482 | 1.07739 | -0.26349 |
| Accel_Z_g | 890 | -1.69775 | 1.61401 | -0.67336 |
| Gyro_X_dps | 890 | -0.29761 | 0.55518 | -0.00273 |
| Gyro_Y_dps | 890 | -260.42749 | 155.40459 | -6.87750 |
| Gyro_Z_dps | 890 | -149.16031 | 135.64885 | 0.34686 |
| Accel_Saturated | 890 | -339.11450 | 215.58778 | -1.89009 |
| Gyro_Saturated | 890 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 3/Incorrect/REC0132.CSV`

- Jumlah baris data: **789**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 789 | 0.00000 | 788.00000 | 394.00000 |
| Elapsed_us | 789 | 763864468.00000 | 779624360.00000 | 771744454.95817 |
| Accel_X_g | 789 | 28763.00000 | 15788655.00000 | 7908749.95817 |
| Accel_Y_g | 789 | -0.73389 | 1.20679 | -0.21433 |
| Accel_Z_g | 789 | -1.94849 | 1.99994 | -0.65467 |
| Gyro_X_dps | 789 | -1.35718 | 0.68140 | -0.05220 |
| Gyro_Y_dps | 789 | -240.94656 | 314.38168 | -5.49344 |
| Gyro_Z_dps | 789 | -129.69466 | 154.01527 | -1.34763 |
| Accel_Saturated | 789 | -285.58780 | 252.91603 | -4.01836 |
| Gyro_Saturated | 789 | 0.00000 | 1.00000 | 0.00127 |


### CSV: `dataset/Person 3/Incorrect/REC0133.CSV`

- Jumlah baris data: **896**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 896 | 0.00000 | 895.00000 | 447.50000 |
| Elapsed_us | 896 | 797104458.00000 | 815004361.00000 | 806054457.62946 |
| Accel_X_g | 896 | 23749.00000 | 17923652.00000 | 8973748.62946 |
| Accel_Y_g | 896 | -0.81250 | 1.16187 | -0.23654 |
| Accel_Z_g | 896 | -1.78516 | 1.99994 | -0.63954 |
| Gyro_X_dps | 896 | -0.96924 | 0.60864 | -0.04880 |
| Gyro_Y_dps | 896 | -183.41985 | 248.16794 | -5.97918 |
| Gyro_Z_dps | 896 | -101.00764 | 142.04581 | -0.12895 |
| Accel_Saturated | 896 | -339.17557 | 251.31297 | -1.64332 |
| Gyro_Saturated | 896 | 0.00000 | 1.00000 | 0.00112 |


### CSV: `dataset/Person 3/Incorrect/REC0134.CSV`

- Jumlah baris data: **914**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 914 | 0.00000 | 913.00000 | 456.50000 |
| Elapsed_us | 914 | 839104478.00000 | 857364499.00000 | 848234448.63567 |
| Accel_X_g | 914 | 22140.00000 | 18282161.00000 | 9152110.63567 |
| Accel_Y_g | 914 | -0.81323 | 1.12915 | -0.29697 |
| Accel_Z_g | 914 | -1.69360 | 1.65649 | -0.80582 |
| Gyro_X_dps | 914 | -0.39844 | 0.67725 | -0.05057 |
| Gyro_Y_dps | 914 | -167.23665 | 244.80916 | -2.26696 |
| Gyro_Z_dps | 914 | -90.21374 | 103.37405 | -1.74901 |
| Accel_Saturated | 914 | -332.68701 | 262.51907 | -5.24997 |
| Gyro_Saturated | 914 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 3/Incorrect/REC0135.CSV`

- Jumlah baris data: **942**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 942 | 0.00000 | 941.00000 | 470.50000 |
| Elapsed_us | 942 | 888184512.00000 | 907004360.00000 | 897594455.16242 |
| Accel_X_g | 942 | 26720.00000 | 18846568.00000 | 9436663.16242 |
| Accel_Y_g | 942 | -0.74170 | 1.19043 | -0.25989 |
| Accel_Z_g | 942 | -1.62134 | 1.70654 | -0.67143 |
| Gyro_X_dps | 942 | -0.32593 | 0.51514 | -0.02769 |
| Gyro_Y_dps | 942 | -187.19084 | 249.78625 | -6.23512 |
| Gyro_Z_dps | 942 | -129.28244 | 128.48856 | -3.00455 |
| Accel_Saturated | 942 | -384.73282 | 265.83206 | -1.46323 |
| Gyro_Saturated | 942 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Correct/REC0056.CSV`

- Jumlah baris data: **1338**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1338 | 0.00000 | 1337.00000 | 668.50000 |
| Elapsed_us | 1338 | 209296435.00000 | 236036485.00000 | 222666450.50972 |
| Accel_X_g | 1338 | 30898.00000 | 26770948.00000 | 13400913.50972 |
| Accel_Y_g | 1338 | -0.83545 | 0.39111 | -0.38246 |
| Accel_Z_g | 1338 | -1.17310 | -0.19824 | -0.86463 |
| Gyro_X_dps | 1338 | -0.20093 | 0.64795 | 0.21343 |
| Gyro_Y_dps | 1338 | -44.54962 | 117.57252 | -1.65890 |
| Gyro_Z_dps | 1338 | -125.69466 | 46.65649 | -1.31337 |
| Accel_Saturated | 1338 | -86.21374 | 76.68702 | 0.33233 |
| Gyro_Saturated | 1338 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Correct/REC0057.CSV`

- Jumlah baris data: **1217**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1217 | 0.00000 | 1216.00000 | 608.00000 |
| Elapsed_us | 1217 | 573316545.00000 | 597637830.00000 | 585476457.10682 |
| Accel_X_g | 1217 | 46086.00000 | 24367371.00000 | 12205998.10682 |
| Accel_Y_g | 1217 | -0.72290 | 0.34595 | -0.30359 |
| Accel_Z_g | 1217 | -1.44824 | -0.18164 | -0.91202 |
| Gyro_X_dps | 1217 | -0.27002 | 0.51855 | 0.15698 |
| Gyro_Y_dps | 1217 | -59.57252 | 89.28244 | -2.30950 |
| Gyro_Z_dps | 1217 | -101.37405 | 60.33588 | -1.27857 |
| Accel_Saturated | 1217 | -126.73283 | 90.59542 | -0.10264 |
| Gyro_Saturated | 1217 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Correct/REC0058.CSV`

- Jumlah baris data: **1277**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1277 | 0.00000 | 1276.00000 | 638.00000 |
| Elapsed_us | 1277 | 854236665.00000 | 879757163.00000 | 866996460.68050 |
| Accel_X_g | 1277 | 43194.00000 | 25563692.00000 | 12802989.68050 |
| Accel_Y_g | 1277 | -0.83716 | 1.09204 | -0.32293 |
| Accel_Z_g | 1277 | -1.37695 | 1.09863 | -0.83991 |
| Gyro_X_dps | 1277 | -0.73437 | 0.71411 | 0.12591 |
| Gyro_Y_dps | 1277 | -56.71756 | 197.26718 | 1.63766 |
| Gyro_Z_dps | 1277 | -99.84733 | 95.12977 | -3.12651 |
| Accel_Saturated | 1277 | -125.05344 | 84.70229 | -3.15619 |
| Gyro_Saturated | 1277 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Correct/REC0059.CSV`

- Jumlah baris data: **1276**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1276 | 0.00000 | 1275.00000 | 637.50000 |
| Elapsed_us | 1276 | 1165956442.00000 | 1191456368.00000 | 1178706456.53605 |
| Accel_X_g | 1276 | 35607.00000 | 25535533.00000 | 12785621.53605 |
| Accel_Y_g | 1276 | -0.79834 | 1.43970 | -0.37602 |
| Accel_Z_g | 1276 | -1.49683 | 1.45898 | -0.85345 |
| Gyro_X_dps | 1276 | -0.21997 | 0.56763 | 0.12217 |
| Gyro_Y_dps | 1276 | -62.82443 | 245.48091 | 0.76156 |
| Gyro_Z_dps | 1276 | -163.87787 | 55.63359 | -3.67686 |
| Accel_Saturated | 1276 | -195.52672 | 96.79389 | -2.86173 |
| Gyro_Saturated | 1276 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Correct/REC0060.CSV`

- Jumlah baris data: **1340**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1340 | 0.00000 | 1339.00000 | 669.50000 |
| Elapsed_us | 1340 | 1273336436.00000 | 1300116371.00000 | 1286726453.05149 |
| Accel_X_g | 1340 | 44545.00000 | 26824480.00000 | 13434562.05149 |
| Accel_Y_g | 1340 | -0.90869 | 1.08960 | -0.32643 |
| Accel_Z_g | 1340 | -1.29419 | 1.12817 | -0.83189 |
| Gyro_X_dps | 1340 | -0.25879 | 0.53662 | 0.17542 |
| Gyro_Y_dps | 1340 | -60.91603 | 153.23665 | 0.59451 |
| Gyro_Z_dps | 1340 | -146.67175 | 60.59542 | -3.08332 |
| Accel_Saturated | 1340 | -180.07634 | 84.36641 | -4.68273 |
| Gyro_Saturated | 1340 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Correct/REC0061.CSV`

- Jumlah baris data: **1332**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1332 | 0.00000 | 1331.00000 | 665.50000 |
| Elapsed_us | 1332 | 1518436436.00000 | 1545056511.00000 | 1531746452.51126 |
| Accel_X_g | 1332 | 30142.00000 | 26650217.00000 | 13340158.51126 |
| Accel_Y_g | 1332 | -0.72144 | 1.01709 | -0.30901 |
| Accel_Z_g | 1332 | -1.37329 | 1.74561 | -0.76084 |
| Gyro_X_dps | 1332 | -0.62158 | 0.59619 | 0.10578 |
| Gyro_Y_dps | 1332 | -60.67176 | 166.47328 | 1.45774 |
| Gyro_Z_dps | 1332 | -147.25191 | 59.37405 | -3.81863 |
| Accel_Saturated | 1332 | -166.36641 | 90.33588 | -4.60233 |
| Gyro_Saturated | 1332 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Correct/REC0062.CSV`

- Jumlah baris data: **1352**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1352 | 0.00000 | 1351.00000 | 675.50000 |
| Elapsed_us | 1352 | 1677996457.00000 | 1705016429.00000 | 1691506457.59172 |
| Accel_X_g | 1352 | 31439.00000 | 27051411.00000 | 13541439.59172 |
| Accel_Y_g | 1352 | -0.74683 | 1.05908 | -0.30978 |
| Accel_Z_g | 1352 | -1.35889 | 1.22900 | -0.76668 |
| Gyro_X_dps | 1352 | -0.17969 | 0.51050 | 0.14053 |
| Gyro_Y_dps | 1352 | -50.50382 | 172.30534 | 0.68841 |
| Gyro_Z_dps | 1352 | -142.83969 | 69.89313 | -3.22917 |
| Accel_Saturated | 1352 | -189.60306 | 101.00764 | -5.26786 |
| Gyro_Saturated | 1352 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Correct/REC0063.CSV`

- Jumlah baris data: **1343**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1343 | 0.00000 | 1342.00000 | 671.00000 |
| Elapsed_us | 1343 | 1860496550.00000 | 1887336363.00000 | 1873916457.30380 |
| Accel_X_g | 1343 | 40530.00000 | 26880343.00000 | 13460437.30380 |
| Accel_Y_g | 1343 | -0.91260 | 1.08423 | -0.29510 |
| Accel_Z_g | 1343 | -1.43555 | 1.21387 | -0.84365 |
| Gyro_X_dps | 1343 | -0.19922 | 0.58374 | 0.17100 |
| Gyro_Y_dps | 1343 | -50.77863 | 171.57253 | 0.68324 |
| Gyro_Z_dps | 1343 | -102.83969 | 57.74046 | -2.88298 |
| Accel_Saturated | 1343 | -160.03053 | 93.51145 | -4.57273 |
| Gyro_Saturated | 1343 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Correct/REC0064.CSV`

- Jumlah baris data: **1266**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1266 | 0.00000 | 1265.00000 | 632.50000 |
| Elapsed_us | 1266 | 1925736568.00000 | 1951036367.00000 | 1938386456.19747 |
| Accel_X_g | 1266 | 43690.00000 | 25343489.00000 | 12693578.19747 |
| Accel_Y_g | 1266 | -0.75781 | 1.05347 | -0.32917 |
| Accel_Z_g | 1266 | -1.39429 | 1.20142 | -0.80474 |
| Gyro_X_dps | 1266 | -0.09229 | 0.78857 | 0.16327 |
| Gyro_Y_dps | 1266 | -70.59542 | 194.03053 | 1.35408 |
| Gyro_Z_dps | 1266 | -217.77100 | 56.10687 | -4.99199 |
| Accel_Saturated | 1266 | -152.44275 | 96.62595 | -4.23161 |
| Gyro_Saturated | 1266 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Correct/REC0065.CSV`

- Jumlah baris data: **1352**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1352 | 0.00000 | 1351.00000 | 675.50000 |
| Elapsed_us | 1352 | 2085996436.00000 | 2113016533.00000 | 2099506457.96524 |
| Accel_X_g | 1352 | 34455.00000 | 27054552.00000 | 13544476.96524 |
| Accel_Y_g | 1352 | -0.71460 | 1.99994 | -0.28369 |
| Accel_Z_g | 1352 | -1.38330 | 1.68262 | -0.80771 |
| Gyro_X_dps | 1352 | -0.40967 | 0.57617 | 0.13201 |
| Gyro_Y_dps | 1352 | -164.33588 | 208.47328 | 0.12397 |
| Gyro_Z_dps | 1352 | -289.14505 | 233.37404 | -4.33308 |
| Accel_Saturated | 1352 | -144.45801 | 101.43511 | -4.86157 |
| Gyro_Saturated | 1352 | 0.00000 | 1.00000 | 0.00074 |


### CSV: `dataset/Person 4/Incorrect/REC0066.CSV`

- Jumlah baris data: **1130**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1130 | 0.00000 | 1129.00000 | 564.50000 |
| Elapsed_us | 1130 | 2339576469.00000 | 2362156763.00000 | 2350866461.53009 |
| Accel_X_g | 1130 | 44994.00000 | 22625288.00000 | 11334986.53009 |
| Accel_Y_g | 1130 | -1.06445 | 1.20776 | -0.24681 |
| Accel_Z_g | 1130 | -1.70728 | 1.38770 | -0.88050 |
| Gyro_X_dps | 1130 | -1.23315 | 0.65283 | 0.10087 |
| Gyro_Y_dps | 1130 | -131.48091 | 158.73282 | -1.60782 |
| Gyro_Z_dps | 1130 | -133.35878 | 111.16031 | -3.12199 |
| Accel_Saturated | 1130 | -231.74046 | 131.83206 | -6.78787 |
| Gyro_Saturated | 1130 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Incorrect/REC0067.CSV`

- Jumlah baris data: **986**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 986 | 0.00000 | 985.00000 | 492.50000 |
| Elapsed_us | 986 | 2479376436.00000 | 2499076549.00000 | 2489226456.63895 |
| Accel_X_g | 986 | 32569.00000 | 19732682.00000 | 9882589.63895 |
| Accel_Y_g | 986 | -1.35962 | 0.97314 | -0.25064 |
| Accel_Z_g | 986 | -1.94678 | 1.20654 | -0.79967 |
| Gyro_X_dps | 986 | -0.52417 | 0.80591 | 0.09909 |
| Gyro_Y_dps | 986 | -86.04580 | 203.45038 | 0.75238 |
| Gyro_Z_dps | 986 | -100.83969 | 128.25954 | -4.55436 |
| Accel_Saturated | 986 | -216.59541 | 109.06870 | -7.34213 |
| Gyro_Saturated | 986 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Incorrect/REC0068.CSV`

- Jumlah baris data: **955**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 955 | 0.00000 | 954.00000 | 477.00000 |
| Elapsed_us | 955 | 2580236682.00000 | 2599316764.00000 | 2589776455.83037 |
| Accel_X_g | 955 | 50719.00000 | 19130801.00000 | 9590492.83037 |
| Accel_Y_g | 955 | -1.10303 | 1.20996 | -0.31071 |
| Accel_Z_g | 955 | -1.74243 | 1.26855 | -0.80147 |
| Gyro_X_dps | 955 | -0.47168 | 0.68066 | 0.12934 |
| Gyro_Y_dps | 955 | -115.75572 | 149.81679 | 1.31243 |
| Gyro_Z_dps | 955 | -146.80916 | 115.57252 | -4.94748 |
| Accel_Saturated | 955 | -199.90840 | 123.02290 | -8.18944 |
| Gyro_Saturated | 955 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Incorrect/REC0069.CSV`

- Jumlah baris data: **921**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 921 | 0.00000 | 920.00000 | 460.00000 |
| Elapsed_us | 921 | 2797396437.00000 | 2815796362.00000 | 2806596459.38654 |
| Accel_X_g | 921 | 36397.00000 | 18436322.00000 | 9236419.38654 |
| Accel_Y_g | 921 | -1.06567 | 1.09814 | -0.32752 |
| Accel_Z_g | 921 | -1.57983 | 1.21826 | -0.79931 |
| Gyro_X_dps | 921 | -0.48657 | 0.60937 | 0.10860 |
| Gyro_Y_dps | 921 | -185.54199 | 143.92366 | -0.05611 |
| Gyro_Z_dps | 921 | -117.52672 | 130.25954 | -5.04160 |
| Accel_Saturated | 921 | -221.60306 | 156.64122 | -7.65106 |
| Gyro_Saturated | 921 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Incorrect/REC0070.CSV`

- Jumlah baris data: **962**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 962 | 0.00000 | 961.00000 | 480.50000 |
| Elapsed_us | 962 | 2937836493.00000 | 2957056364.00000 | 2947446458.48649 |
| Accel_X_g | 962 | 39827.00000 | 19259698.00000 | 9649792.48649 |
| Accel_Y_g | 962 | -1.40088 | 1.12891 | -0.25454 |
| Accel_Z_g | 962 | -1.73364 | 1.16333 | -0.79049 |
| Gyro_X_dps | 962 | -0.20288 | 0.45801 | 0.12095 |
| Gyro_Y_dps | 962 | -72.96183 | 218.10687 | 1.63316 |
| Gyro_Z_dps | 962 | -110.06107 | 67.02290 | -2.87739 |
| Accel_Saturated | 962 | -205.51144 | 107.26717 | -8.04610 |
| Gyro_Saturated | 962 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Incorrect/REC0071.CSV`

- Jumlah baris data: **882**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 882 | 0.00000 | 881.00000 | 440.50000 |
| Elapsed_us | 882 | 3103416435.00000 | 3121036363.00000 | 3112226455.29932 |
| Accel_X_g | 882 | 43031.00000 | 17662959.00000 | 8853051.29932 |
| Accel_Y_g | 882 | -1.24780 | 0.99536 | -0.25738 |
| Accel_Z_g | 882 | -1.78052 | 1.17578 | -0.78632 |
| Gyro_X_dps | 882 | -0.50513 | 0.82886 | 0.15176 |
| Gyro_Y_dps | 882 | -155.45038 | 156.41222 | 1.56755 |
| Gyro_Z_dps | 882 | -222.12213 | 223.40459 | -4.25691 |
| Accel_Saturated | 882 | -198.64122 | 120.87023 | -7.12977 |
| Gyro_Saturated | 882 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Incorrect/REC0072.CSV`

- Jumlah baris data: **975**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 975 | 0.00000 | 974.00000 | 487.00000 |
| Elapsed_us | 975 | 3269736572.00000 | 3289216488.00000 | 3279476460.00718 |
| Accel_X_g | 975 | 32821.00000 | 19512737.00000 | 9772709.00718 |
| Accel_Y_g | 975 | -1.36230 | 1.05811 | -0.30008 |
| Accel_Z_g | 975 | -1.85083 | 1.45923 | -0.73159 |
| Gyro_X_dps | 975 | -0.72217 | 1.05420 | 0.07544 |
| Gyro_Y_dps | 975 | -183.14503 | 219.98473 | 1.82777 |
| Gyro_Z_dps | 975 | -114.64122 | 175.63359 | -5.42343 |
| Accel_Saturated | 975 | -175.22137 | 157.45038 | -7.82974 |
| Gyro_Saturated | 975 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Incorrect/REC0073.CSV`

- Jumlah baris data: **983**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 983 | 0.00000 | 982.00000 | 491.00000 |
| Elapsed_us | 983 | 3497436484.00000 | 3517076504.00000 | 3507256455.72228 |
| Accel_X_g | 983 | 50738.00000 | 19690758.00000 | 9870709.72228 |
| Accel_Y_g | 983 | -1.21729 | 1.10303 | -0.24232 |
| Accel_Z_g | 983 | -1.99194 | 1.19507 | -0.67626 |
| Gyro_X_dps | 983 | -0.48267 | 0.68530 | 0.16303 |
| Gyro_Y_dps | 983 | -87.83206 | 188.38168 | 1.38746 |
| Gyro_Z_dps | 983 | -119.20611 | 112.77863 | -3.27418 |
| Accel_Saturated | 983 | -208.45801 | 114.30534 | -8.14672 |
| Gyro_Saturated | 983 | 0.00000 | 1.00000 | 0.00102 |


### CSV: `dataset/Person 4/Incorrect/REC0074.CSV`

- Jumlah baris data: **822**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 822 | 0.00000 | 821.00000 | 410.50000 |
| Elapsed_us | 822 | 3676616548.00000 | 3693036542.00000 | 3684826458.22628 |
| Accel_X_g | 822 | 42922.00000 | 16462916.00000 | 8252832.22628 |
| Accel_Y_g | 822 | -1.41553 | 1.12500 | -0.26166 |
| Accel_Z_g | 822 | -1.85547 | 1.15771 | -0.78721 |
| Gyro_X_dps | 822 | -0.61328 | 0.71948 | 0.15855 |
| Gyro_Y_dps | 822 | -180.24428 | 179.35878 | 2.13425 |
| Gyro_Z_dps | 822 | -156.54962 | 168.21375 | -6.78867 |
| Accel_Saturated | 822 | -158.27481 | 137.80153 | -9.16831 |
| Gyro_Saturated | 822 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 4/Incorrect/REC0075.CSV`

- Jumlah baris data: **813**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 813 | 0.00000 | 812.00000 | 406.00000 |
| Elapsed_us | 813 | 3795436436.00000 | 3811676362.00000 | 3803556464.30012 |
| Accel_X_g | 813 | 34369.00000 | 16274295.00000 | 8154397.30012 |
| Accel_Y_g | 813 | -1.67017 | 1.07739 | -0.19297 |
| Accel_Z_g | 813 | -2.00000 | 1.43750 | -0.77339 |
| Gyro_X_dps | 813 | -0.81372 | 0.64990 | 0.12693 |
| Gyro_Y_dps | 813 | -160.13741 | 238.67175 | 2.44510 |
| Gyro_Z_dps | 813 | -185.90840 | 132.74809 | -4.22659 |
| Accel_Saturated | 813 | -168.36641 | 155.74046 | -9.98103 |
| Gyro_Saturated | 813 | 0.00000 | 1.00000 | 0.01107 |


### CSV: `dataset/Person 5/Correct/REC0100.CSV`

- Jumlah baris data: **1816**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1816 | 0.00000 | 1815.00000 | 907.50000 |
| Elapsed_us | 1816 | 162735557.00000 | 199035474.00000 | 180885465.62665 |
| Accel_X_g | 1816 | 44056.00000 | 36343973.00000 | 18193964.62665 |
| Accel_Y_g | 1816 | -0.54443 | 1.12183 | -0.17320 |
| Accel_Z_g | 1816 | -1.12573 | 0.00562 | -0.83820 |
| Gyro_X_dps | 1816 | 0.02905 | 0.75537 | 0.37610 |
| Gyro_Y_dps | 1816 | -71.48092 | 47.37405 | -2.42779 |
| Gyro_Z_dps | 1816 | -69.70992 | 127.54198 | 0.95974 |
| Accel_Saturated | 1816 | -55.84733 | 77.05344 | 1.10997 |
| Gyro_Saturated | 1816 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 5/Correct/REC0101.CSV`

- Jumlah baris data: **1510**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1510 | 0.00000 | 1509.00000 | 754.50000 |
| Elapsed_us | 1510 | 264015440.00000 | 294195898.00000 | 279105467.86689 |
| Accel_X_g | 1510 | 37396.00000 | 30217854.00000 | 15127423.86689 |
| Accel_Y_g | 1510 | -0.60547 | 1.17676 | -0.17745 |
| Accel_Z_g | 1510 | -1.17529 | -0.04321 | -0.86088 |
| Gyro_X_dps | 1510 | 0.11743 | 0.77808 | 0.38809 |
| Gyro_Y_dps | 1510 | -69.17558 | 48.79389 | -2.32756 |
| Gyro_Z_dps | 1510 | -100.35114 | 115.12977 | 0.06150 |
| Accel_Saturated | 1510 | -65.40458 | 92.67175 | 1.34378 |
| Gyro_Saturated | 1510 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 5/Correct/REC0102.CSV`

- Jumlah baris data: **1362**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1362 | 0.00000 | 1361.00000 | 680.50000 |
| Elapsed_us | 1362 | 361835443.00000 | 389055371.00000 | 375445469.14317 |
| Accel_X_g | 1362 | 47163.00000 | 27267091.00000 | 13657189.14317 |
| Accel_Y_g | 1362 | -0.64771 | 1.26270 | -0.16541 |
| Accel_Z_g | 1362 | -1.17261 | 0.00562 | -0.81925 |
| Gyro_X_dps | 1362 | 0.10278 | 0.82056 | 0.42959 |
| Gyro_Y_dps | 1362 | -74.94656 | 42.15267 | -2.41638 |
| Gyro_Z_dps | 1362 | -109.37405 | 143.77100 | -0.15630 |
| Accel_Saturated | 1362 | -63.38931 | 83.86259 | 1.49159 |
| Gyro_Saturated | 1362 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 5/Correct/REC0103.CSV`

- Jumlah baris data: **1413**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1413 | 0.00000 | 1412.00000 | 706.00000 |
| Elapsed_us | 1413 | 443715540.00000 | 471955452.00000 | 457835450.05591 |
| Accel_X_g | 1413 | 41538.00000 | 28281450.00000 | 14161448.05591 |
| Accel_Y_g | 1413 | -0.61523 | 1.99994 | -0.21063 |
| Accel_Z_g | 1413 | -1.14258 | 0.15796 | -0.81814 |
| Gyro_X_dps | 1413 | 0.09863 | 0.79687 | 0.38246 |
| Gyro_Y_dps | 1413 | -74.50381 | 45.25191 | -2.75966 |
| Gyro_Z_dps | 1413 | -160.70229 | 167.77100 | -0.45993 |
| Accel_Saturated | 1413 | -120.36641 | 117.49619 | 1.07047 |
| Gyro_Saturated | 1413 | 0.00000 | 1.00000 | 0.00142 |


### CSV: `dataset/Person 5/Correct/REC0104.CSV`

- Jumlah baris data: **1266**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1266 | 0.00000 | 1265.00000 | 632.50000 |
| Elapsed_us | 1266 | 519735448.00000 | 545035370.00000 | 532385447.44392 |
| Accel_X_g | 1266 | 52060.00000 | 25351982.00000 | 12702059.44392 |
| Accel_Y_g | 1266 | -0.69409 | 1.42505 | -0.20190 |
| Accel_Z_g | 1266 | -1.22803 | 0.13086 | -0.76608 |
| Gyro_X_dps | 1266 | 0.14136 | 0.86279 | 0.48231 |
| Gyro_Y_dps | 1266 | -48.25954 | 47.40458 | -1.73884 |
| Gyro_Z_dps | 1266 | -115.31298 | 131.06870 | -1.42085 |
| Accel_Saturated | 1266 | -79.35878 | 68.88550 | -0.04211 |
| Gyro_Saturated | 1266 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 5/Correct/REC0105.CSV`

- Jumlah baris data: **1233**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1233 | 0.00000 | 1232.00000 | 616.00000 |
| Elapsed_us | 1233 | 622595501.00000 | 647235918.00000 | 634915459.66991 |
| Accel_X_g | 1233 | 50470.00000 | 24690887.00000 | 12370428.66991 |
| Accel_Y_g | 1233 | -0.67065 | 1.59814 | -0.23288 |
| Accel_Z_g | 1233 | -1.21313 | 0.13745 | -0.75352 |
| Gyro_X_dps | 1233 | 0.04443 | 0.83374 | 0.45207 |
| Gyro_Y_dps | 1233 | -57.77099 | 42.22901 | -2.99005 |
| Gyro_Z_dps | 1233 | -156.64122 | 138.56488 | -0.44035 |
| Accel_Saturated | 1233 | -74.74809 | 84.90076 | 1.10414 |
| Gyro_Saturated | 1233 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 5/Correct/REC0106.CSV`

- Jumlah baris data: **1302**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1302 | 0.00000 | 1301.00000 | 650.50000 |
| Elapsed_us | 1302 | 779815444.00000 | 805835466.00000 | 792825466.04839 |
| Accel_X_g | 1302 | 38149.00000 | 26058171.00000 | 13048171.04839 |
| Accel_Y_g | 1302 | -0.71167 | 1.55762 | -0.21208 |
| Accel_Z_g | 1302 | -1.21313 | 0.07495 | -0.80217 |
| Gyro_X_dps | 1302 | -0.04663 | 0.72827 | 0.35910 |
| Gyro_Y_dps | 1302 | -74.73283 | 47.86259 | -3.50708 |
| Gyro_Z_dps | 1302 | -162.36641 | 167.98473 | -0.53488 |
| Accel_Saturated | 1302 | -75.66412 | 99.35878 | 0.23352 |
| Gyro_Saturated | 1302 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 5/Correct/REC0107.CSV`

- Jumlah baris data: **1266**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1266 | 0.00000 | 1265.00000 | 632.50000 |
| Elapsed_us | 1266 | 909755611.00000 | 935055559.00000 | 922405466.80964 |
| Accel_X_g | 1266 | 43619.00000 | 25343567.00000 | 12693474.80964 |
| Accel_Y_g | 1266 | -0.59204 | 1.79028 | -0.18193 |
| Accel_Z_g | 1266 | -1.18140 | 0.25610 | -0.81282 |
| Gyro_X_dps | 1266 | -0.03418 | 1.00537 | 0.36048 |
| Gyro_Y_dps | 1266 | -79.86259 | 49.28244 | -2.73205 |
| Gyro_Z_dps | 1266 | -122.64122 | 158.36641 | -0.71428 |
| Accel_Saturated | 1266 | -81.77100 | 97.78626 | 1.05967 |
| Gyro_Saturated | 1266 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 5/Correct/REC0108.CSV`

- Jumlah baris data: **1239**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1239 | 0.00000 | 1238.00000 | 619.00000 |
| Elapsed_us | 1239 | 962275692.00000 | 987035546.00000 | 974655469.10008 |
| Accel_X_g | 1239 | 37163.00000 | 24797017.00000 | 12416940.10008 |
| Accel_Y_g | 1239 | -0.67456 | 1.99994 | -0.14664 |
| Accel_Z_g | 1239 | -1.28467 | 0.38037 | -0.82071 |
| Gyro_X_dps | 1239 | -0.11865 | 0.83301 | 0.37890 |
| Gyro_Y_dps | 1239 | -81.64886 | 63.49618 | -2.31852 |
| Gyro_Z_dps | 1239 | -163.83206 | 133.38931 | -1.66547 |
| Accel_Saturated | 1239 | -94.65649 | 103.69466 | -0.31505 |
| Gyro_Saturated | 1239 | 0.00000 | 1.00000 | 0.00161 |


### CSV: `dataset/Person 5/Correct/REC0109.CSV`

- Jumlah baris data: **1266**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1266 | 0.00000 | 1265.00000 | 632.50000 |
| Elapsed_us | 1266 | 1035775468.00000 | 1061075370.00000 | 1048425465.98578 |
| Accel_X_g | 1266 | 41255.00000 | 25341157.00000 | 12691252.98578 |
| Accel_Y_g | 1266 | -0.86304 | 1.91602 | -0.11377 |
| Accel_Z_g | 1266 | -1.35156 | 0.28687 | -0.77367 |
| Gyro_X_dps | 1266 | -0.01050 | 0.82544 | 0.42313 |
| Gyro_Y_dps | 1266 | -71.31298 | 61.40458 | -2.29128 |
| Gyro_Z_dps | 1266 | -173.98473 | 157.00763 | -0.93629 |
| Accel_Saturated | 1266 | -103.23664 | 130.88550 | 0.74646 |
| Gyro_Saturated | 1266 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `dataset/Person 5/Incorrect/REC0110.CSV`

- Jumlah baris data: **1177**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1177 | 0.00000 | 1176.00000 | 588.00000 |
| Elapsed_us | 1177 | 1276175443.00000 | 1299695594.00000 | 1287935467.37893 |
| Accel_X_g | 1177 | 39834.00000 | 23559985.00000 | 11799858.37893 |
| Accel_Y_g | 1177 | -0.61011 | 1.99994 | 0.05092 |
| Accel_Z_g | 1177 | -1.25293 | -0.00220 | -0.74521 |
| Gyro_X_dps | 1177 | 0.04053 | 1.01587 | 0.54123 |
| Gyro_Y_dps | 1177 | -57.60305 | 70.70229 | -1.09607 |
| Gyro_Z_dps | 1177 | -192.06107 | 166.01527 | 0.55081 |
| Accel_Saturated | 1177 | -144.18321 | 116.76336 | 1.49500 |
| Gyro_Saturated | 1177 | 0.00000 | 1.00000 | 0.00170 |


### CSV: `dataset/Person 5/Incorrect/REC0111.CSV`

- Jumlah baris data: **1064**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1064 | 0.00000 | 1063.00000 | 531.50000 |
| Elapsed_us | 1064 | 1327835443.00000 | 1349095415.00000 | 1338465469.32049 |
| Accel_X_g | 1064 | 39404.00000 | 21299376.00000 | 10669430.32049 |
| Accel_Y_g | 1064 | -0.80469 | 1.99994 | 0.09672 |
| Accel_Z_g | 1064 | -1.92334 | 1.42969 | -0.75459 |
| Gyro_X_dps | 1064 | -0.38403 | 1.27173 | 0.44430 |
| Gyro_Y_dps | 1064 | -111.14503 | 99.75572 | -1.23872 |
| Gyro_Z_dps | 1064 | -202.45801 | 199.96947 | -0.75801 |
| Accel_Saturated | 1064 | -204.16794 | 155.35878 | 1.76894 |
| Gyro_Saturated | 1064 | 0.00000 | 1.00000 | 0.00282 |


### CSV: `dataset/Person 5/Incorrect/REC0112.CSV`

- Jumlah baris data: **873**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 873 | 0.00000 | 872.00000 | 436.00000 |
| Elapsed_us | 873 | 1398175477.00000 | 1415615403.00000 | 1406895467.82589 |
| Accel_X_g | 873 | 54925.00000 | 17494851.00000 | 8774915.82589 |
| Accel_Y_g | 873 | -0.72705 | 1.99994 | -0.05166 |
| Accel_Z_g | 873 | -1.43286 | 0.78931 | -0.72417 |
| Gyro_X_dps | 873 | -0.06885 | 1.22144 | 0.55623 |
| Gyro_Y_dps | 873 | -73.96947 | 93.49619 | -0.52975 |
| Gyro_Z_dps | 873 | -215.02290 | 143.08397 | -1.50919 |
| Accel_Saturated | 873 | -132.42747 | 107.72519 | 4.10755 |
| Gyro_Saturated | 873 | 0.00000 | 1.00000 | 0.00573 |


### CSV: `dataset/Person 5/Incorrect/REC0113.CSV`

- Jumlah baris data: **1009**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1009 | 0.00000 | 1008.00000 | 504.00000 |
| Elapsed_us | 1009 | 1514915557.00000 | 1535075370.00000 | 1524995470.45094 |
| Accel_X_g | 1009 | 44488.00000 | 20204301.00000 | 10124401.45094 |
| Accel_Y_g | 1009 | -1.71143 | 1.99994 | -0.03224 |
| Accel_Z_g | 1009 | -1.56616 | 0.59937 | -0.71749 |
| Gyro_X_dps | 1009 | -0.52954 | 1.23120 | 0.48199 |
| Gyro_Y_dps | 1009 | -96.51908 | 105.05344 | 0.27797 |
| Gyro_Z_dps | 1009 | -291.05344 | 141.55725 | -3.97532 |
| Accel_Saturated | 1009 | -134.10687 | 113.11450 | -1.93143 |
| Gyro_Saturated | 1009 | 0.00000 | 1.00000 | 0.00297 |


### CSV: `dataset/Person 5/Incorrect/REC0114.CSV`

- Jumlah baris data: **936**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 936 | 0.00000 | 935.00000 | 467.50000 |
| Elapsed_us | 936 | 1550355444.00000 | 1569055371.00000 | 1559705470.74145 |
| Accel_X_g | 936 | 39017.00000 | 18738944.00000 | 9389043.74145 |
| Accel_Y_g | 936 | -0.77905 | 1.99994 | 0.03002 |
| Accel_Z_g | 936 | -2.00000 | 0.42627 | -0.77758 |
| Gyro_X_dps | 936 | -0.20264 | 1.37622 | 0.46732 |
| Gyro_Y_dps | 936 | -69.61832 | 141.96947 | 2.27836 |
| Gyro_Z_dps | 936 | -254.96184 | 216.85497 | -0.98819 |
| Accel_Saturated | 936 | -145.86259 | 202.94656 | 4.01851 |
| Gyro_Saturated | 936 | 0.00000 | 1.00000 | 0.00321 |


### CSV: `dataset/Person 5/Incorrect/REC0115.CSV`

- Jumlah baris data: **1263**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1263 | 0.00000 | 1262.00000 | 631.00000 |
| Elapsed_us | 1263 | 1733855503.00000 | 1759095565.00000 | 1746475464.34442 |
| Accel_X_g | 1263 | 49644.00000 | 25289706.00000 | 12669605.34442 |
| Accel_Y_g | 1263 | -1.38794 | 1.99994 | -0.02150 |
| Accel_Z_g | 1263 | -1.53369 | 1.18530 | -0.75843 |
| Gyro_X_dps | 1263 | -0.69873 | 1.84595 | 0.42526 |
| Gyro_Y_dps | 1263 | -183.43512 | 179.34351 | -2.19133 |
| Gyro_Z_dps | 1263 | -229.74046 | 251.60306 | -0.19482 |
| Accel_Saturated | 1263 | -188.36641 | 150.35115 | 1.31613 |
| Gyro_Saturated | 1263 | 0.00000 | 1.00000 | 0.00238 |


### CSV: `dataset/Person 5/Incorrect/REC0116.CSV`

- Jumlah baris data: **1089**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1089 | 0.00000 | 1088.00000 | 544.00000 |
| Elapsed_us | 1089 | 1841875444.00000 | 1863635379.00000 | 1852755460.18274 |
| Accel_X_g | 1089 | 57846.00000 | 21817781.00000 | 10937862.18274 |
| Accel_Y_g | 1089 | -0.60059 | 1.99994 | 0.08932 |
| Accel_Z_g | 1089 | -1.38306 | 0.87915 | -0.72646 |
| Gyro_X_dps | 1089 | -0.09961 | 1.42383 | 0.50580 |
| Gyro_Y_dps | 1089 | -111.92367 | 121.52672 | -2.40407 |
| Gyro_Z_dps | 1089 | -196.22900 | 172.03053 | -0.85078 |
| Accel_Saturated | 1089 | -160.96184 | 140.22900 | 3.61198 |
| Gyro_Saturated | 1089 | 0.00000 | 1.00000 | 0.00184 |


### CSV: `dataset/Person 5/Incorrect/REC0117.CSV`

- Jumlah baris data: **1192**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1192 | 0.00000 | 1191.00000 | 595.50000 |
| Elapsed_us | 1192 | 1875875444.00000 | 1899695560.00000 | 1887785462.10235 |
| Accel_X_g | 1192 | 46540.00000 | 23866656.00000 | 11956558.10235 |
| Accel_Y_g | 1192 | -1.05811 | 1.99994 | 0.25444 |
| Accel_Z_g | 1192 | -1.60376 | 0.49658 | -0.75707 |
| Gyro_X_dps | 1192 | -0.40820 | 1.51758 | 0.47653 |
| Gyro_Y_dps | 1192 | -151.40459 | 142.50381 | -1.19680 |
| Gyro_Z_dps | 1192 | -348.77863 | 275.31299 | -1.23658 |
| Accel_Saturated | 1192 | -187.95419 | 185.19084 | 1.01282 |
| Gyro_Saturated | 1192 | 0.00000 | 1.00000 | 0.00168 |


### CSV: `dataset/Person 5/Incorrect/REC0118.CSV`

- Jumlah baris data: **1059**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1059 | 0.00000 | 1058.00000 | 529.00000 |
| Elapsed_us | 1059 | 1991895449.00000 | 2013055425.00000 | 2002475463.52502 |
| Accel_X_g | 1059 | 57947.00000 | 21217923.00000 | 10637961.52502 |
| Accel_Y_g | 1059 | -0.63428 | 1.99994 | -0.05168 |
| Accel_Z_g | 1059 | -1.44556 | 0.59009 | -0.78806 |
| Gyro_X_dps | 1059 | -0.34033 | 1.24072 | 0.45066 |
| Gyro_Y_dps | 1059 | -107.52672 | 118.85497 | -1.99184 |
| Gyro_Z_dps | 1059 | -213.63359 | 211.96947 | -0.20995 |
| Accel_Saturated | 1059 | -137.43512 | 159.57253 | 2.64095 |
| Gyro_Saturated | 1059 | 0.00000 | 1.00000 | 0.00189 |


### CSV: `dataset/Person 5/Incorrect/REC0119.CSV`

- Jumlah baris data: **1220**
- Jumlah kolom: **15**
- Kolom: `Session_ID`, `Participant_ID`, `Exercise`, `Set_ID`, `Sample_Index`, `Timestamp_us`, `Elapsed_us`, `Accel_X_g`, `Accel_Y_g`, `Accel_Z_g`, `Gyro_X_dps`, `Gyro_Y_dps`, `Gyro_Z_dps`, `Accel_Saturated`, `Gyro_Saturated`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Timestamp_us | 1220 | 0.00000 | 1219.00000 | 609.50000 |
| Elapsed_us | 1220 | 2056695455.00000 | 2081075372.00000 | 2068885459.60738 |
| Accel_X_g | 1220 | 44452.00000 | 24424369.00000 | 12234456.60738 |
| Accel_Y_g | 1220 | -0.92871 | 1.99994 | 0.09226 |
| Accel_Z_g | 1220 | -1.48389 | 0.28223 | -0.75383 |
| Gyro_X_dps | 1220 | -0.39648 | 1.23218 | 0.44697 |
| Gyro_Y_dps | 1220 | -126.93130 | 111.66412 | 0.71544 |
| Gyro_Z_dps | 1220 | -179.29771 | 235.77100 | 0.65626 |
| Accel_Saturated | 1220 | -126.82442 | 194.03053 | 3.22657 |
| Gyro_Saturated | 1220 | 0.00000 | 1.00000 | 0.00082 |


### Firmware/source: `firmware/ohp_1D_cnn/model_data.h`

- Include/library:
  - `stdint.h`

- Baris yang kemungkinan berkaitan dengan pin:
  - `const unsigned int g_model_len = 51744;`

### Firmware/source: `firmware/ohp_1D_cnn/ohp_1D_CNN_tflm.ino`

- Include/library:
  - `Adafruit_GFX.h`
  - `Adafruit_SSD1306.h`
  - `Arduino.h`
  - `BlynkSimpleEsp32.h`
  - `SD.h`
  - `SPI.h`
  - `WiFi.h`
  - `Wire.h`
  - `math.h`
  - `model_data.h`
  - `string.h`
  - `tensorflow/lite/micro/micro_interpreter.h`
  - `tensorflow/lite/micro/micro_mutable_op_resolver.h`
  - `tensorflow/lite/schema/schema_generated.h`

- Macro/configuration:
  - `BLYNK_TEMPLATE_ID` = `"TMPL6W4R_N6wq"`
  - `BLYNK_TEMPLATE_NAME` = `"OHP WORKOUT CLASSIFICATION"`
  - `BLYNK_AUTH_TOKEN` = `"JGYZapqC4zOZr3l7n3zpDbq7L0ZHxr3l"`
  - `BLYNK_PRINT` = `Serial`
  - `MPU_ADDR` = `0x68`
  - `I2C_SDA` = `1`
  - `I2C_SCL` = `0`
  - `WHO_AM_I_REG` = `0x75`
  - `PWR_MGMT_1` = `0x6B`
  - `CONFIG_REG` = `0x1A`
  - `GYRO_CONFIG` = `0x1B`
  - `ACCEL_CONFIG` = `0x1C`
  - `SMPLRT_DIV` = `0x19`
  - `ACCEL_XOUT_H` = `0x3B`
  - `SD_CS_PIN` = `7`
  - `SPI_SCK_PIN` = `4`
  - `SPI_MISO_PIN` = `5`
  - `SPI_MOSI_PIN` = `6`
  - `SCREEN_WIDTH` = `128`
  - `SCREEN_HEIGHT` = `32`
  - `OLED_ADDRESS` = `0x3C`
  - `OLED_RESET` = `-1`
  - `SAMPLE_RATE_HZ` = `50`
  - `SAMPLE_INTERVAL_MS` = `20`
  - `WINDOW_SIZE` = `100`
  - `WINDOW_STRIDE` = `50`
  - `FEATURE_COUNT` = `6`
  - `ACCEL_SENSITIVITY` = `16384.0f`
  - `GYRO_SENSITIVITY` = `65.5f`

- Baris yang kemungkinan berkaitan dengan pin:
  - `int windowCount = 0;`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)interpreter->arena_used_bytes(),`
  - `(unsigned int)TENSOR_ARENA_SIZE,`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)uxTaskGetStackHighWaterMark(nullptr),`
  - `(unsigned int)(uxTaskGetStackHighWaterMark(nullptr) * sizeof(StackType_t))`
  - `for (int i = 0; i < FEATURE_COUNT; i++) {`
  - `(unsigned int)uxTaskGetStackHighWaterMark(nullptr),`
  - `(unsigned int)(uxTaskGetStackHighWaterMark(nullptr) * sizeof(StackType_t))`
  - `for (int t = 0; t < WINDOW_SIZE; t++) {`
  - `for (int f = 0; f < FEATURE_COUNT; f++) {`
  - `(unsigned int)uxTaskGetStackHighWaterMark(nullptr),`
  - `(unsigned int)(uxTaskGetStackHighWaterMark(nullptr) * sizeof(StackType_t))`
  - `int value = param.asInt();`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`

### Firmware/source: `firmware/ohp_1D_cnn/test_vectors.h`

- Include/library:
  - `stdint.h`

- Baris yang kemungkinan berkaitan dengan pin:
  - `constexpr int TEST_VECTOR_COUNT = 7;`
  - `constexpr int TEST_VECTOR_SIZE = 600;`

### JSON: `firmware/ohp_cnn_lstm/ohp_cnn_lstm_tflm/cnn_lstm_test_vectors_metadata.json`

| Key | Value |
| --- | --- |
| model | C:\Users\ADIKARIZ\Downloads\OHP_TinyML_ESP32C3_Project\outputs\final_cnn_lstm\final_cnn_lstm_int8.tflite |
| model_bytes | 45888 |
| interpreter | TensorFlow Lite BUILTIN_REF |
| tensorflow_version | 2.15.1 |
| input_shape | Array dengan 3 elemen |
| output_shape | Array dengan 2 elemen |
| input_scale | 0.0864262580871582 |
| input_zero_point | 13 |
| output_scale | 0.00390625 |
| output_zero_point | -128 |
| feature_order | Array dengan 6 elemen |
| window_size | 100 |
| feature_count | 6 |
| window_indices | Array dengan 7 elemen |
| labels | Array dengan 7 elemen |
| input_checksums | Array dengan 7 elemen |
| expected_raw_outputs | Array dengan 7 elemen |
| expected_probabilities | Array dengan 7 elemen |
| expected_predictions | Array dengan 7 elemen |
| threshold | 0.5 |
| scaler_mean | Array dengan 6 elemen |
| scaler_std | Array dengan 6 elemen |


### Firmware/source: `firmware/ohp_cnn_lstm/ohp_cnn_lstm_tflm/model_data.h`

- Include/library:
  - `stdint.h`

- Baris yang kemungkinan berkaitan dengan pin:
  - `const unsigned int g_model_len = 45888;`

### Firmware/source: `firmware/ohp_cnn_lstm/ohp_cnn_lstm_tflm/ohp_cnn_lstm_tflm.ino`

- Include/library:
  - `Adafruit_GFX.h`
  - `Adafruit_SSD1306.h`
  - `Arduino.h`
  - `BlynkSimpleEsp32.h`
  - `SD.h`
  - `SPI.h`
  - `WiFi.h`
  - `Wire.h`
  - `math.h`
  - `model_data.h`
  - `string.h`
  - `tensorflow/lite/micro/micro_interpreter.h`
  - `tensorflow/lite/micro/micro_mutable_op_resolver.h`
  - `tensorflow/lite/schema/schema_generated.h`

- Macro/configuration:
  - `BLYNK_TEMPLATE_ID` = `"TMPL6W4R_N6wq"`
  - `BLYNK_TEMPLATE_NAME` = `"OHP WORKOUT CLASSIFICATION"`
  - `BLYNK_AUTH_TOKEN` = `"JGYZapqC4zOZr3l7n3zpDbq7L0ZHxr3l"`
  - `BLYNK_PRINT` = `Serial`
  - `MPU_ADDR` = `0x68`
  - `I2C_SDA` = `1`
  - `I2C_SCL` = `0`
  - `WHO_AM_I_REG` = `0x75`
  - `PWR_MGMT_1` = `0x6B`
  - `CONFIG_REG` = `0x1A`
  - `GYRO_CONFIG` = `0x1B`
  - `ACCEL_CONFIG` = `0x1C`
  - `SMPLRT_DIV` = `0x19`
  - `ACCEL_XOUT_H` = `0x3B`
  - `SD_CS_PIN` = `7`
  - `SPI_SCK_PIN` = `4`
  - `SPI_MISO_PIN` = `5`
  - `SPI_MOSI_PIN` = `6`
  - `SCREEN_WIDTH` = `128`
  - `SCREEN_HEIGHT` = `32`
  - `OLED_ADDRESS` = `0x3C`
  - `OLED_RESET` = `-1`
  - `SAMPLE_RATE_HZ` = `50`
  - `SAMPLE_INTERVAL_MS` = `20`
  - `WINDOW_SIZE` = `100`
  - `WINDOW_STRIDE` = `50`
  - `FEATURE_COUNT` = `6`
  - `ACCEL_SENSITIVITY` = `16384.0f`
  - `GYRO_SENSITIVITY` = `65.5f`

- Baris yang kemungkinan berkaitan dengan pin:
  - `constexpr int INPUT_ZERO_POINT = 13;`
  - `constexpr int OUTPUT_ZERO_POINT = -128;`
  - `int windowCount = 0;`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)interpreter->arena_used_bytes(),`
  - `(unsigned int)TENSOR_ARENA_SIZE,`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)uxTaskGetStackHighWaterMark(nullptr),`
  - `(unsigned int)(uxTaskGetStackHighWaterMark(nullptr) * sizeof(StackType_t))`
  - `for (int i = 0; i < FEATURE_COUNT; i++) {`
  - `(unsigned int)uxTaskGetStackHighWaterMark(nullptr),`
  - `(unsigned int)(uxTaskGetStackHighWaterMark(nullptr) * sizeof(StackType_t))`
  - `for (int t = 0; t < WINDOW_SIZE; t++) {`
  - `for (int f = 0; f < FEATURE_COUNT; f++) {`
  - `(unsigned int)uxTaskGetStackHighWaterMark(nullptr),`
  - `(unsigned int)(uxTaskGetStackHighWaterMark(nullptr) * sizeof(StackType_t))`
  - `int value = param.asInt();`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`
  - `(unsigned int)ESP.getFreeHeap()`

### Firmware/source: `firmware/ohp_cnn_lstm/ohp_cnn_lstm_tflm/test_vectors.h`

- Include/library:
  - `stdint.h`

- Baris yang kemungkinan berkaitan dengan pin:
  - `constexpr int TEST_VECTOR_COUNT = 7;`
  - `constexpr int TEST_VECTOR_SIZE = 600;`
  - `constexpr int TEST_INPUT_ZERO_POINT = 13;`
  - `constexpr int TEST_OUTPUT_ZERO_POINT = -128;`

### Python source: `generate_project_report.py`

- Imports: `argparse`, `ast`, `csv`, `datetime`, `json`, `pathlib`, `re`, `statistics`, `sys`
- Functions: `analyze_csv`, `file_inventory`, `flatten_json`, `format_size`, `generate_report`, `is_excluded`, `main`, `md_escape`, `read_text`, `redact_secrets`, `scan_project`, `summarize_csv`, `summarize_document`, `summarize_firmware`, `summarize_json`, `summarize_python`, `table`, `write_section`, `write_subsection`
- Classes: Tidak ditemukan

### Python source: `make_handover.py`

- Imports: `collections`, `csv`, `datetime`, `json`, `pathlib`, `re`
- Functions: `add`, `build_report`, `discover`, `excluded`, `extract_code_sections`, `file_score`, `project_tree`, `read_text`, `redact`, `relative`, `select_code_files`, `summarize_csv`, `summarize_logs`, `summarize_models`
- Classes: Tidak ditemukan

### Python source: `make_project_notes.py`

- Imports: `collections`, `csv`, `datetime`, `pathlib`, `re`
- Functions: `discover_files`, `generate_notes`, `generate_tree`, `read_text_file`, `redact_secrets`, `summarize_csv`, `summarize_model`
- Classes: Tidak ditemukan

### Dokumen: `OHP_PROJECT_NOTES.txt`

```text
======================================================================
OHP TINYML PROJECT NOTES
======================================================================
Tanggal dibuat: 2026-12-11 16:53:35
Project directory: C:\Users\ADIKARIZ\Downloads\OHP_TinyML_ESP32C3_Project


======================================================================
1. PROJECT STRUCTURE
======================================================================
[DIR]  dataset
    [DIR]  Person 1
        [DIR]  Correct
            [FILE] REC0077.CSV
            [FILE] REC0078.CSV
            [FILE] REC0079.CSV
            [FILE] REC0080.CSV
            [FILE] REC0081.CSV
            [FILE] REC0083.CSV
            [FILE] REC0084.CSV
            [FILE] REC0085.CSV
            [FILE] REC0086.CSV
            [FILE] REC0087.CSV
        [DIR]  Incorrect
            [FILE] REC0088.CSV
            [FILE] REC0089.CSV
            [FILE] REC0090.CSV
            [FILE] REC0091.CSV
            [FILE] REC0092.CSV
            [FILE] REC0093.CSV
            [FILE] REC0094.CSV
            [FILE] REC0096.CSV
            [FILE] REC0097.CSV
            [FILE] REC0098.CSV
    [DIR]  Person 2
        [DIR]  Correct
            [FILE] REC0030.CSV
            [FILE] REC0031.CSV
            [FILE] REC0032.CSV
            [FILE] REC0033.CSV
            [FILE] REC0038.CSV
            [FILE] REC0039.CSV
            [FILE] REC0040.CSV
            [FILE] REC0041.CSV
            [FILE] REC0120.CSV
            [FILE] REC0121.CSV
            [FILE] REC0122.CSV
        [DIR]  Incorrect
            [FILE] REC0034.CSV
            [FILE] REC0035.CSV
            [FILE] REC0036.CSV
            [FILE] REC0037.CSV
            [FILE] REC0042.CSV
            [FILE] REC0043.CSV
            [FILE] REC0044.CSV
            [FILE] REC0045.CSV
            [FILE] REC0123.CSV
            [FILE] REC0124.CSV
            [FILE] REC0125.CSV
    [DIR]  Person 3
        [DIR]  Correct
            [FILE] REC0046.CSV
            [FILE] REC0047.CSV
            [FILE] REC0048.CSV
            [FILE] REC0049.CSV
            [FILE] REC0050.CSV
            [FILE] REC0126.CSV
            [FILE] REC0127.CSV
            [FILE] REC0128.CSV
            [FILE] REC0129.CSV
            [FILE] REC0130.CSV
        [DIR]  Incorrect
            [FILE] REC0051.CSV
            [FILE] REC0052.CSV
            [FILE] REC0053.CSV
            [FILE] REC0054.CSV
            [FILE] REC0055.CSV
            [FILE] REC0131.CSV
            [FILE] REC0132.CSV
            [FILE] REC0133.CSV
            [FILE] REC0134.CSV
            [FILE] REC0135.CSV
    [DIR]  Person 4
        [DIR]  Correct
            [FILE] REC0056.CSV
            [FILE] REC0057.CSV
            [FILE] REC0058.CSV
            [FILE] REC0059.CSV
            [FILE] REC0060.CSV
            [FILE] REC0061.CSV
            [FILE] REC0062.CSV
            [FILE] REC0063.CSV
            [FILE] REC0064.CSV
            [FILE] REC0065.CSV
        [DIR]  Incorrect
            [FILE] REC0066.CSV
            [FILE] REC0067.CSV
            [FILE] REC0068.CSV
            [FILE] REC0069.CSV
            [FILE] REC0070.CSV
            [FILE] REC0071.CSV
            [FILE] REC0072.CSV
            [FILE] REC0073.CSV
            [FILE] REC0074.CSV
            [FILE] REC0075.CSV
    [DIR]  Person 5
        [DIR]  Correct
            [FILE] REC0100.CSV
            [FILE] REC0101.CSV
            [FILE] REC0102.CSV
            [FILE] REC0103.CSV
            [FILE] REC0104.CSV
            [FILE] REC0105.CSV
            [FILE] REC0106.CSV
            [FILE] REC0107.CSV
            [FILE] REC0108.CSV
            [FILE] REC0109.CSV
        [DIR]  Incorrect
            [FILE] REC0110.CSV
            [FILE] REC0111.CSV
            [FILE] REC0112.CSV
            [FILE] REC0113.CSV
            [FILE] REC0114.CSV
            [FILE] REC0115.CSV
            [FILE] REC0116.CSV
            [FILE] REC0117.CSV
            [FILE] REC0118.CSV
            [FILE] REC0119.CSV
[DIR]  firmware
    [DIR]  ohp_tflm_test
        [FILE] model_data.h
        [FILE] ohp_tflm_test.ino
        [FILE] test_vectors.h
[FILE] make_project_notes.py
[DIR]  outputs
    [FILE] all_lopo_recording_metrics.csv
    [FILE] all_lopo_window_metrics.csv
    [FILE] excluded_recordings.csv
    [DIR]  final_1dcnn
        [FILE] excluded_recordings.csv
        [FILE] final_1dcnn.keras
        [FILE] final_1dcnn_float32.tflite
        [FILE] final_1dcnn_int8.tflite
        [FILE] int8_parity_comparison.csv
        [FILE] scaler.json
        [FILE] selected_recordings_manifest.csv
        [FILE] tflite_parity_comparison.csv
        [FILE] training_history.csv
        [FILE] training_summary.json
        [FILE] window_manifest.csv
        [FILE] window_qc.csv
    [DIR]  lopo
        [DIR]  1dcnn
            [DIR]  test_P01_seed42
                [FILE] confusion_matrix.csv
                [FILE] confusion_matrix.png
                [FILE] history.csv
                [FILE] loss_curve.png
                [FILE] metrics_recording.c
```
- Isi dipotong pada 5.000 karakter pertama.

### CSV: `outputs/all_lopo_recording_metrics.csv`

- Jumlah baris data: **5**
- Jumlah kolom: **14**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 5 | 0.60000 | 1.00000 | 0.82000 |
| precision_incorrect | 5 | 0.62500 | 1.00000 | 0.86786 |
| recall_incorrect | 5 | 0.20000 | 1.00000 | 0.84000 |
| f1_incorrect | 5 | 0.33333 | 1.00000 | 0.78718 |
| macro_f1 | 5 | 0.52381 | 1.00000 | 0.79716 |
| balanced_accuracy | 5 | 0.60000 | 1.00000 | 0.82000 |
| roc_auc | 5 | 0.38000 | 1.00000 | 0.86400 |
| tn | 5 | 4.00000 | 10.00000 | 8.00000 |
| fp | 5 | 0.00000 | 6.00000 | 2.00000 |
| fn | 5 | 0.00000 | 8.00000 | 1.60000 |
| tp | 5 | 2.00000 | 10.00000 | 8.40000 |
| seed | 5 | 42.00000 | 42.00000 | 42.00000 |


### CSV: `outputs/all_lopo_window_metrics.csv`

- Jumlah baris data: **5**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 5 | 0.66097 | 0.89000 | 0.76275 |
| precision_incorrect | 5 | 0.55294 | 0.85987 | 0.68379 |
| recall_incorrect | 5 | 0.35338 | 0.96939 | 0.79792 |
| f1_incorrect | 5 | 0.43119 | 0.85987 | 0.71789 |
| macro_f1 | 5 | 0.60720 | 0.88467 | 0.74162 |
| balanced_accuracy | 5 | 0.60417 | 0.88467 | 0.75718 |
| roc_auc | 5 | 0.44398 | 0.95969 | 0.81177 |
| tn | 5 | 86.00000 | 224.00000 | 175.20000 |
| fp | 5 | 22.00000 | 134.00000 | 65.80000 |
| fn | 5 | 6.00000 | 86.00000 | 29.00000 |
| tp | 5 | 47.00000 | 190.00000 | 131.80000 |
| seed | 5 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 5 | 1398.00000 | 1488.00000 | 1440.60000 |
| n_val_windows | 5 | 157.00000 | 170.00000 | 166.60000 |
| n_test_windows | 5 | 351.00000 | 454.00000 | 401.80000 |
| best_epoch | 5 | 13.00000 | 29.00000 | 20.00000 |


### CSV: `outputs/excluded_recordings.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **1**
- Kolom: `excluded_Source_File`

### CSV: `outputs/final_1dcnn/excluded_recordings.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **1**
- Kolom: `excluded_Source_File`

### CSV: `outputs/final_1dcnn/int8_parity_comparison.csv`

- Jumlah baris data: **2009**
- Jumlah kolom: **6**
- Kolom: `Actual_Label`, `Keras_Probability`, `INT8_Probability`, `Keras_Prediction`, `INT8_Prediction`, `Absolute_Error`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Actual_Label | 2009 | 0.00000 | 1.00000 | 0.40020 |
| Keras_Probability | 2009 | 0.00000 | 1.00000 | 0.40291 |
| INT8_Probability | 2009 | 0.00000 | 0.99609 | 0.40142 |
| Keras_Prediction | 2009 | 0.00000 | 1.00000 | 0.40119 |
| INT8_Prediction | 2009 | 0.00000 | 1.00000 | 0.40119 |
| Absolute_Error | 2009 | 0.00000 | 0.11201 | 0.00258 |


### JSON: `outputs/final_1dcnn/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| normalization | z-score |
| ddof | 0 |
| window_size | 100 |
| stride | 50 |
| sampling_frequency_hz | 50 |


### CSV: `outputs/final_1dcnn/selected_recordings_manifest.csv`

- Jumlah baris data: **100**
- Jumlah kolom: **7**
- Kolom: `Participant`, `Label`, `Record`, `Source_File`, `Path`, `Samples`, `Exercise`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Samples | 100 | 708.00000 | 1816.00000 | 1101.58000 |


### CSV: `outputs/final_1dcnn/tflite_parity_comparison.csv`

- Jumlah baris data: **2009**
- Jumlah kolom: **6**
- Kolom: `Actual_Label`, `Keras_Probability`, `TFLite_Probability`, `Keras_Prediction`, `TFLite_Prediction`, `Absolute_Error`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Actual_Label | 2009 | 0.00000 | 1.00000 | 0.40020 |
| Keras_Probability | 2009 | 0.00000 | 1.00000 | 0.40291 |
| TFLite_Probability | 2009 | 0.00000 | 1.00000 | 0.40291 |
| Keras_Prediction | 2009 | 0.00000 | 1.00000 | 0.40119 |
| TFLite_Prediction | 2009 | 0.00000 | 1.00000 | 0.40119 |
| Absolute_Error | 2009 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `outputs/final_1dcnn/training_history.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **2**
- Kolom: `loss`, `accuracy`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 20 | 0.02255 | 0.35588 | 0.08613 |
| accuracy | 20 | 0.85366 | 0.99253 | 0.96690 |


### JSON: `outputs/final_1dcnn/training_summary.json`

| Key | Value |
| --- | --- |
| model | 1dcnn |
| recordings | 100 |
| windows | 2009 |
| input_shape | Array dengan 2 elemen |
| features | Array dengan 6 elemen |
| sampling_frequency_hz | 50 |
| window_size | 100 |
| stride | 50 |
| epochs | 20 |
| batch_size | 32 |
| learning_rate | 0.001 |
| optimizer | Adam |
| loss | binary_crossentropy |
| normalization | z-score |
| class_weights.0 | 0.8336099585062241 |
| class_weights.1 | 1.2493781094527363 |
| seed | 42 |
| excluded_recordings | Array dengan 2 elemen |


### CSV: `outputs/final_1dcnn/window_manifest.csv`

- Jumlah baris data: **2009**
- Jumlah kolom: **6**
- Kolom: `Source_File`, `Participant`, `Record`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| start_sample | 2009 | 0.00000 | 1700.00000 | 510.92583 |
| end_sample | 2009 | 99.00000 | 1799.00000 | 609.92583 |


### CSV: `outputs/final_1dcnn/window_qc.csv`

- Jumlah baris data: **100**
- Jumlah kolom: **4**
- Kolom: `Source_File`, `windows_saturation_rejected`, `windows_timestamp_rejected`, `record_shorter_than_window`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| windows_saturation_rejected | 100 | 0.00000 | 9.00000 | 0.43000 |
| windows_timestamp_rejected | 100 | 0.00000 | 0.00000 | 0.00000 |
| record_shorter_than_window | 100 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `outputs/final_cnn_lstm/excluded_recordings.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **1**
- Kolom: `excluded_Source_File`

### JSON: `outputs/final_cnn_lstm/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| normalization | z-score |
| ddof | 0 |
| window_size | 100 |
| stride | 50 |
| sampling_frequency_hz | 50 |


### CSV: `outputs/final_cnn_lstm/selected_recordings_manifest.csv`

- Jumlah baris data: **100**
- Jumlah kolom: **7**
- Kolom: `Participant`, `Label`, `Record`, `Source_File`, `Path`, `Samples`, `Exercise`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Samples | 100 | 708.00000 | 1816.00000 | 1101.58000 |


### JSON: `outputs/final_cnn_lstm/tflite_metadata.json`

| Key | Value |
| --- | --- |
| model | cnn_lstm |
| quantization | full_integer_int8 |
| model_file | final_cnn_lstm_int8.tflite |
| model_size_bytes | 45888 |
| model_size_kb | 44.8125 |
| input.shape | Array dengan 3 elemen |
| input.dtype | <class 'numpy.int8'> |
| input.scale | 0.0864262580871582 |
| input.zero_point | 13 |
| output.shape | Array dengan 2 elemen |
| output.dtype | <class 'numpy.int8'> |
| output.scale | 0.00390625 |
| output.zero_point | -128 |
| operators | Array dengan 10 elemen |
| total_operator_nodes | 20 |
| unique_operators | 10 |
| representative_windows | 2009 |
| validation.windows | 2009 |
| validation.prediction_mismatch | 0 |
| validation.mean_absolute_error | 0.0028179637156426907 |
| validation.maximum_absolute_error | 0.24502849578857422 |
| scaler_file | scaler.json |
| features | Array dengan 6 elemen |
| window_size | 100 |
| stride | 50 |
| sampling_frequency_hz | 50 |


### CSV: `outputs/final_cnn_lstm/training_history.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **2**
- Kolom: `loss`, `accuracy`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 20 | 0.02097 | 0.44041 | 0.08058 |
| accuracy | 20 | 0.79841 | 0.99303 | 0.96904 |


### JSON: `outputs/final_cnn_lstm/training_summary.json`

| Key | Value |
| --- | --- |
| model | cnn_lstm |
| architecture.conv1_filters | 32 |
| architecture.conv1_kernel | 5 |
| architecture.conv2_filters | 64 |
| architecture.conv2_kernel | 3 |
| architecture.lstm_units | 48 |
| architecture.dense_units | 64 |
| architecture.dropout | 0.3 |
| architecture.output_units | 1 |
| architecture.output_activation | sigmoid |
| recordings | 100 |
| windows | 2009 |
| input_shape | Array dengan 2 elemen |
| features | Array dengan 6 elemen |
| sampling_frequency_hz | 50 |
| window_size | 100 |
| stride | 50 |
| epochs | 20 |
| batch_size | 32 |
| learning_rate | 0.001 |
| optimizer | Adam |
| loss | binary_crossentropy |
| normalization | z-score |
| class_weights.0 | 0.8336099585062241 |
| class_weights.1 | 1.2493781094527363 |
| seed | 42 |
| excluded_recordings | Array dengan 2 elemen |


### CSV: `outputs/final_cnn_lstm/window_manifest.csv`

- Jumlah baris data: **2009**
- Jumlah kolom: **6**
- Kolom: `Source_File`, `Participant`, `Record`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| start_sample | 2009 | 0.00000 | 1700.00000 | 510.92583 |
| end_sample | 2009 | 99.00000 | 1799.00000 | 609.92583 |


### CSV: `outputs/final_cnn_lstm/window_qc.csv`

- Jumlah baris data: **100**
- Jumlah kolom: **4**
- Kolom: `Source_File`, `windows_saturation_rejected`, `windows_timestamp_rejected`, `record_shorter_than_window`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| windows_saturation_rejected | 100 | 0.00000 | 9.00000 | 0.43000 |
| windows_timestamp_rejected | 100 | 0.00000 | 0.00000 | 0.00000 |
| record_shorter_than_window | 100 | 0.00000 | 0.00000 | 0.00000 |


### CSV: `outputs/lopo/1dcnn/all_lopo_1dcnn_recording_metrics.csv`

- Jumlah baris data: **5**
- Jumlah kolom: **14**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 5 | 0.60000 | 1.00000 | 0.82000 |
| precision_incorrect | 5 | 0.62500 | 1.00000 | 0.86786 |
| recall_incorrect | 5 | 0.20000 | 1.00000 | 0.84000 |
| f1_incorrect | 5 | 0.33333 | 1.00000 | 0.78718 |
| macro_f1 | 5 | 0.52381 | 1.00000 | 0.79716 |
| balanced_accuracy | 5 | 0.60000 | 1.00000 | 0.82000 |
| roc_auc | 5 | 0.38000 | 1.00000 | 0.86400 |
| tn | 5 | 4.00000 | 10.00000 | 8.00000 |
| fp | 5 | 0.00000 | 6.00000 | 2.00000 |
| fn | 5 | 0.00000 | 8.00000 | 1.60000 |
| tp | 5 | 2.00000 | 10.00000 | 8.40000 |
| seed | 5 | 42.00000 | 42.00000 | 42.00000 |


### CSV: `outputs/lopo/1dcnn/all_lopo_1dcnn_window_metrics.csv`

- Jumlah baris data: **5**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 5 | 0.66097 | 0.89000 | 0.76275 |
| precision_incorrect | 5 | 0.55294 | 0.85987 | 0.68379 |
| recall_incorrect | 5 | 0.35338 | 0.96939 | 0.79792 |
| f1_incorrect | 5 | 0.43119 | 0.85987 | 0.71789 |
| macro_f1 | 5 | 0.60720 | 0.88467 | 0.74162 |
| balanced_accuracy | 5 | 0.60417 | 0.88467 | 0.75718 |
| roc_auc | 5 | 0.44398 | 0.95969 | 0.81177 |
| tn | 5 | 86.00000 | 224.00000 | 175.20000 |
| fp | 5 | 22.00000 | 134.00000 | 65.80000 |
| fn | 5 | 6.00000 | 86.00000 | 29.00000 |
| tp | 5 | 47.00000 | 190.00000 | 131.80000 |
| seed | 5 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 5 | 1398.00000 | 1488.00000 | 1440.60000 |
| n_val_windows | 5 | 157.00000 | 170.00000 | 166.60000 |
| n_test_windows | 5 | 351.00000 | 454.00000 | 401.80000 |
| best_epoch | 5 | 13.00000 | 29.00000 | 20.00000 |


### CSV: `outputs/lopo/1dcnn/summary_lopo_1dcnn_best_epoch.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **2**
- Kolom: `model`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| best_epoch | 1 | 20.00000 | 20.00000 | 20.00000 |


### CSV: `outputs/lopo/1dcnn/summary_lopo_1dcnn_recording.csv`

- Jumlah baris data: **3**
- Jumlah kolom: **15**
- Kolom: ``, `accuracy`, `accuracy`, `precision_incorrect`, `precision_incorrect`, `recall_incorrect`, `recall_incorrect`, `f1_incorrect`, `f1_incorrect`, `macro_f1`, `macro_f1`, `balanced_accuracy`, `balanced_accuracy`, `roc_auc`, `roc_auc`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.17889 | 0.17889 | 0.17889 |
| precision_incorrect | 1 | 0.18368 | 0.18368 | 0.18368 |
| recall_incorrect | 1 | 0.35777 | 0.35777 | 0.35777 |
| f1_incorrect | 1 | 0.27341 | 0.27341 | 0.27341 |
| macro_f1 | 1 | 0.20804 | 0.20804 | 0.20804 |
| balanced_accuracy | 1 | 0.17889 | 0.17889 | 0.17889 |
| roc_auc | 1 | 0.27135 | 0.27135 | 0.27135 |


### CSV: `outputs/lopo/1dcnn/summary_lopo_1dcnn_window.csv`

- Jumlah baris data: **3**
- Jumlah kolom: **15**
- Kolom: ``, `accuracy`, `accuracy`, `precision_incorrect`, `precision_incorrect`, `recall_incorrect`, `recall_incorrect`, `f1_incorrect`, `f1_incorrect`, `macro_f1`, `macro_f1`, `balanced_accuracy`, `balanced_accuracy`, `roc_auc`, `roc_auc`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.11452 | 0.11452 | 0.11452 |
| precision_incorrect | 1 | 0.15645 | 0.15645 | 0.15645 |
| recall_incorrect | 1 | 0.25303 | 0.25303 | 0.25303 |
| f1_incorrect | 1 | 0.17462 | 0.17462 | 0.17462 |
| macro_f1 | 1 | 0.13161 | 0.13161 | 0.13161 |
| balanced_accuracy | 1 | 0.12316 | 0.12316 | 0.12316 |
| roc_auc | 1 | 0.21326 | 0.21326 | 0.21326 |


### CSV: `outputs/lopo/1dcnn/test_P01_seed42/confusion_matrix.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **3**
- Kolom: ``, `pred_CORRECT`, `pred_INCORRECT`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| pred_CORRECT | 2 | 22.00000 | 221.00000 | 121.50000 |
| pred_INCORRECT | 2 | 22.00000 | 135.00000 | 78.50000 |


### CSV: `outputs/lopo/1dcnn/test_P01_seed42/history.csv`

- Jumlah baris data: **35**
- Jumlah kolom: **5**
- Kolom: `loss`, `accuracy`, `val_loss`, `val_accuracy`, `lr`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 35 | 0.01128 | 0.41637 | 0.06519 |
| accuracy | 35 | 0.82557 | 0.99722 | 0.97603 |
| val_loss | 35 | 0.10811 | 0.52707 | 0.16324 |
| val_accuracy | 35 | 0.80588 | 0.98235 | 0.95109 |
| lr | 35 | 0.00013 | 0.00100 | 0.00070 |


### CSV: `outputs/lopo/1dcnn/test_P01_seed42/metrics_recording.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **11**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 1.00000 | 1.00000 | 1.00000 |
| precision_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| recall_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| f1_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| macro_f1 | 1 | 1.00000 | 1.00000 | 1.00000 |
| balanced_accuracy | 1 | 1.00000 | 1.00000 | 1.00000 |
| roc_auc | 1 | 1.00000 | 1.00000 | 1.00000 |
| tn | 1 | 10.00000 | 10.00000 | 10.00000 |
| fp | 1 | 0.00000 | 0.00000 | 0.00000 |
| fn | 1 | 0.00000 | 0.00000 | 0.00000 |
| tp | 1 | 10.00000 | 10.00000 | 10.00000 |


### CSV: `outputs/lopo/1dcnn/test_P01_seed42/metrics_window.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.89000 | 0.89000 | 0.89000 |
| precision_incorrect | 1 | 0.85987 | 0.85987 | 0.85987 |
| recall_incorrect | 1 | 0.85987 | 0.85987 | 0.85987 |
| f1_incorrect | 1 | 0.85987 | 0.85987 | 0.85987 |
| macro_f1 | 1 | 0.88467 | 0.88467 | 0.88467 |
| balanced_accuracy | 1 | 0.88467 | 0.88467 | 0.88467 |
| roc_auc | 1 | 0.95969 | 0.95969 | 0.95969 |
| tn | 1 | 221.00000 | 221.00000 | 221.00000 |
| fp | 1 | 22.00000 | 22.00000 | 22.00000 |
| fn | 1 | 22.00000 | 22.00000 | 22.00000 |
| tp | 1 | 135.00000 | 135.00000 | 135.00000 |
| seed | 1 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 1 | 1439.00000 | 1439.00000 | 1439.00000 |
| n_val_windows | 1 | 170.00000 | 170.00000 | 170.00000 |
| n_test_windows | 1 | 400.00000 | 400.00000 | 400.00000 |
| best_epoch | 1 | 20.00000 | 20.00000 | 20.00000 |


### CSV: `outputs/lopo/1dcnn/test_P01_seed42/predictions_recording.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **8**
- Kolom: `Source_File`, `Participant`, `Label`, `y_true`, `prob_incorrect_mean`, `prediction`, `correct_prediction`, `n_windows`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 20 | 0.00000 | 1.00000 | 0.50000 |
| prob_incorrect_mean | 20 | 0.01691 | 0.98817 | 0.49751 |
| prediction | 20 | 0.00000 | 1.00000 | 0.50000 |
| correct_prediction | 20 | 1.00000 | 1.00000 | 1.00000 |
| n_windows | 20 | 14.00000 | 26.00000 | 20.00000 |


### CSV: `outputs/lopo/1dcnn/test_P01_seed42/predictions_window.csv`

- Jumlah baris data: **400**
- Jumlah kolom: **8**
- Kolom: `y_true`, `prob_incorrect`, `prediction`, `Source_File`, `Participant`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 400 | 0.00000 | 1.00000 | 0.39250 |
| prob_incorrect | 400 | 0.00204 | 1.00000 | 0.42523 |
| prediction | 400 | 0.00000 | 1.00000 | 0.39250 |
| start_sample | 400 | 0.00000 | 1250.00000 | 500.37500 |
| end_sample | 400 | 99.00000 | 1349.00000 | 599.37500 |


### JSON: `outputs/lopo/1dcnn/test_P01_seed42/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| fitted_on_files | Array dengan 72 elemen |


### JSON: `outputs/lopo/1dcnn/test_P01_seed42/split.json`

| Key | Value |
| --- | --- |
| train_files | Array dengan 72 elemen |
| validation_files | Array dengan 8 elemen |
| test_files | Array dengan 20 elemen |


### CSV: `outputs/lopo/1dcnn/test_P01_seed42/training_log.csv`

- Jumlah baris data: **35**
- Jumlah kolom: **6**
- Kolom: `epoch`, `accuracy`, `loss`, `lr`, `val_accuracy`, `val_loss`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| epoch | 35 | 0.00000 | 34.00000 | 17.00000 |
| accuracy | 35 | 0.82557 | 0.99722 | 0.97603 |
| loss | 35 | 0.01128 | 0.41637 | 0.06519 |
| lr | 35 | 0.00013 | 0.00100 | 0.00070 |
| val_accuracy | 35 | 0.80588 | 0.98235 | 0.95109 |
| val_loss | 35 | 0.10811 | 0.52707 | 0.16324 |


### CSV: `outputs/lopo/1dcnn/test_P02_seed42/confusion_matrix.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **3**
- Kolom: ``, `pred_CORRECT`, `pred_INCORRECT`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| pred_CORRECT | 2 | 86.00000 | 224.00000 | 155.00000 |
| pred_INCORRECT | 2 | 38.00000 | 47.00000 | 42.50000 |


### CSV: `outputs/lopo/1dcnn/test_P02_seed42/history.csv`

- Jumlah baris data: **37**
- Jumlah kolom: **5**
- Kolom: `loss`, `accuracy`, `val_loss`, `val_accuracy`, `lr`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 37 | 0.00961 | 0.34548 | 0.05794 |
| accuracy | 37 | 0.87206 | 0.99723 | 0.97882 |
| val_loss | 37 | 0.04702 | 0.54843 | 0.13563 |
| val_accuracy | 37 | 0.67262 | 0.98214 | 0.95174 |
| lr | 37 | 0.00013 | 0.00100 | 0.00067 |


### CSV: `outputs/lopo/1dcnn/test_P02_seed42/metrics_recording.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **11**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.60000 | 0.60000 | 0.60000 |
| precision_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| recall_incorrect | 1 | 0.20000 | 0.20000 | 0.20000 |
| f1_incorrect | 1 | 0.33333 | 0.33333 | 0.33333 |
| macro_f1 | 1 | 0.52381 | 0.52381 | 0.52381 |
| balanced_accuracy | 1 | 0.60000 | 0.60000 | 0.60000 |
| roc_auc | 1 | 0.38000 | 0.38000 | 0.38000 |
| tn | 1 | 10.00000 | 10.00000 | 10.00000 |
| fp | 1 | 0.00000 | 0.00000 | 0.00000 |
| fn | 1 | 8.00000 | 8.00000 | 8.00000 |
| tp | 1 | 2.00000 | 2.00000 | 2.00000 |


### CSV: `outputs/lopo/1dcnn/test_P02_seed42/metrics_window.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.68608 | 0.68608 | 0.68608 |
| precision_incorrect | 1 | 0.55294 | 0.55294 | 0.55294 |
| recall_incorrect | 1 | 0.35338 | 0.35338 | 0.35338 |
| f1_incorrect | 1 | 0.43119 | 0.43119 | 0.43119 |
| macro_f1 | 1 | 0.60720 | 0.60720 | 0.60720 |
| balanced_accuracy | 1 | 0.60417 | 0.60417 | 0.60417 |
| roc_auc | 1 | 0.44398 | 0.44398 | 0.44398 |
| tn | 1 | 224.00000 | 224.00000 | 224.00000 |
| fp | 1 | 38.00000 | 38.00000 | 38.00000 |
| fn | 1 | 86.00000 | 86.00000 | 86.00000 |
| tp | 1 | 47.00000 | 47.00000 | 47.00000 |
| seed | 1 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 1 | 1446.00000 | 1446.00000 | 1446.00000 |
| n_val_windows | 1 | 168.00000 | 168.00000 | 168.00000 |
| n_test_windows | 1 | 395.00000 | 395.00000 | 395.00000 |
| best_epoch | 1 | 22.00000 | 22.00000 | 22.00000 |


### CSV: `outputs/lopo/1dcnn/test_P02_seed42/predictions_recording.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **8**
- Kolom: `Source_File`, `Participant`, `Label`, `y_true`, `prob_incorrect_mean`, `prediction`, `correct_prediction`, `n_windows`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 20 | 0.00000 | 1.00000 | 0.50000 |
| prob_incorrect_mean | 20 | 0.14807 | 0.99754 | 0.33148 |
| prediction | 20 | 0.00000 | 1.00000 | 0.10000 |
| correct_prediction | 20 | 0.00000 | 1.00000 | 0.60000 |
| n_windows | 20 | 12.00000 | 29.00000 | 19.75000 |


### CSV: `outputs/lopo/1dcnn/test_P02_seed42/predictions_window.csv`

- Jumlah baris data: **395**
- Jumlah kolom: **8**
- Kolom: `y_true`, `prob_incorrect`, `prediction`, `Source_File`, `Participant`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 395 | 0.00000 | 1.00000 | 0.33671 |
| prob_incorrect | 395 | 0.00028 | 0.99995 | 0.31594 |
| prediction | 395 | 0.00000 | 1.00000 | 0.21519 |
| start_sample | 395 | 0.00000 | 1400.00000 | 525.31646 |
| end_sample | 395 | 99.00000 | 1499.00000 | 624.31646 |


### JSON: `outputs/lopo/1dcnn/test_P02_seed42/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| fitted_on_files | Array dengan 72 elemen |


### JSON: `outputs/lopo/1dcnn/test_P02_seed42/split.json`

| Key | Value |
| --- | --- |
| train_files | Array dengan 72 elemen |
| validation_files | Array dengan 8 elemen |
| test_files | Array dengan 20 elemen |


### CSV: `outputs/lopo/1dcnn/test_P02_seed42/training_log.csv`

- Jumlah baris data: **37**
- Jumlah kolom: **6**
- Kolom: `epoch`, `accuracy`, `loss`, `lr`, `val_accuracy`, `val_loss`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| epoch | 37 | 0.00000 | 36.00000 | 18.00000 |
| accuracy | 37 | 0.87206 | 0.99723 | 0.97882 |
| loss | 37 | 0.00961 | 0.34548 | 0.05794 |
| lr | 37 | 0.00013 | 0.00100 | 0.00067 |
| val_accuracy | 37 | 0.67262 | 0.98214 | 0.95174 |
| val_loss | 37 | 0.04702 | 0.54843 | 0.13563 |


### CSV: `outputs/lopo/1dcnn/test_P03_seed42/confusion_matrix.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **3**
- Kolom: ``, `pred_CORRECT`, `pred_INCORRECT`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| pred_CORRECT | 2 | 9.00000 | 86.00000 | 47.50000 |
| pred_INCORRECT | 2 | 110.00000 | 146.00000 | 128.00000 |


### CSV: `outputs/lopo/1dcnn/test_P03_seed42/history.csv`

- Jumlah baris data: **44**
- Jumlah kolom: **5**
- Kolom: `loss`, `accuracy`, `val_loss`, `val_accuracy`, `lr`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 44 | 0.00812 | 0.31730 | 0.03804 |
| accuracy | 44 | 0.88306 | 0.99866 | 0.98586 |
| val_loss | 44 | 0.03233 | 0.46948 | 0.08821 |
| val_accuracy | 44 | 0.90000 | 0.99412 | 0.97139 |
| lr | 44 | 0.00013 | 0.00100 | 0.00067 |


### CSV: `outputs/lopo/1dcnn/test_P03_seed42/metrics_recording.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **11**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.70000 | 0.70000 | 0.70000 |
| precision_incorrect | 1 | 0.62500 | 0.62500 | 0.62500 |
| recall_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| f1_incorrect | 1 | 0.76923 | 0.76923 | 0.76923 |
| macro_f1 | 1 | 0.67033 | 0.67033 | 0.67033 |
| balanced_accuracy | 1 | 0.70000 | 0.70000 | 0.70000 |
| roc_auc | 1 | 0.95000 | 0.95000 | 0.95000 |
| tn | 1 | 4.00000 | 4.00000 | 4.00000 |
| fp | 1 | 6.00000 | 6.00000 | 6.00000 |
| fn | 1 | 0.00000 | 0.00000 | 0.00000 |
| tp | 1 | 10.00000 | 10.00000 | 10.00000 |


### CSV: `outputs/lopo/1dcnn/test_P03_seed42/metrics_window.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.66097 | 0.66097 | 0.66097 |
| precision_incorrect | 1 | 0.57031 | 0.57031 | 0.57031 |
| recall_incorrect | 1 | 0.94194 | 0.94194 | 0.94194 |
| f1_incorrect | 1 | 0.71046 | 0.71046 | 0.71046 |
| macro_f1 | 1 | 0.65076 | 0.65076 | 0.65076 |
| balanced_accuracy | 1 | 0.69036 | 0.69036 | 0.69036 |
| roc_auc | 1 | 0.81076 | 0.81076 | 0.81076 |
| tn | 1 | 86.00000 | 86.00000 | 86.00000 |
| fp | 1 | 110.00000 | 110.00000 | 110.00000 |
| fn | 1 | 9.00000 | 9.00000 | 9.00000 |
| tp | 1 | 146.00000 | 146.00000 | 146.00000 |
| seed | 1 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 1 | 1488.00000 | 1488.00000 | 1488.00000 |
| n_val_windows | 1 | 170.00000 | 170.00000 | 170.00000 |
| n_test_windows | 1 | 351.00000 | 351.00000 | 351.00000 |
| best_epoch | 1 | 29.00000 | 29.00000 | 29.00000 |


### CSV: `outputs/lopo/1dcnn/test_P03_seed42/predictions_recording.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **8**
- Kolom: `Source_File`, `Participant`, `Label`, `y_true`, `prob_incorrect_mean`, `prediction`, `correct_prediction`, `n_windows`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 20 | 0.00000 | 1.00000 | 0.50000 |
| prob_incorrect_mean | 20 | 0.11251 | 0.99955 | 0.73659 |
| prediction | 20 | 0.00000 | 1.00000 | 0.80000 |
| correct_prediction | 20 | 0.00000 | 1.00000 | 0.70000 |
| n_windows | 20 | 13.00000 | 22.00000 | 17.55000 |


### CSV: `outputs/lopo/1dcnn/test_P03_seed42/predictions_window.csv`

- Jumlah baris data: **351**
- Jumlah kolom: **8**
- Kolom: `y_true`, `prob_incorrect`, `prediction`, `Source_File`, `Participant`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 351 | 0.00000 | 1.00000 | 0.44160 |
| prob_incorrect | 351 | 0.00000 | 1.00000 | 0.71992 |
| prediction | 351 | 0.00000 | 1.00000 | 0.72934 |
| start_sample | 351 | 0.00000 | 1100.00000 | 424.64387 |
| end_sample | 351 | 99.00000 | 1199.00000 | 523.64387 |


### JSON: `outputs/lopo/1dcnn/test_P03_seed42/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| fitted_on_files | Array dengan 72 elemen |


### JSON: `outputs/lopo/1dcnn/test_P03_seed42/split.json`

| Key | Value |
| --- | --- |
| train_files | Array dengan 72 elemen |
| validation_files | Array dengan 8 elemen |
| test_files | Array dengan 20 elemen |


### CSV: `outputs/lopo/1dcnn/test_P03_seed42/training_log.csv`

- Jumlah baris data: **44**
- Jumlah kolom: **6**
- Kolom: `epoch`, `accuracy`, `loss`, `lr`, `val_accuracy`, `val_loss`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| epoch | 44 | 0.00000 | 43.00000 | 21.50000 |
| accuracy | 44 | 0.88306 | 0.99866 | 0.98586 |
| loss | 44 | 0.00812 | 0.31730 | 0.03804 |
| lr | 44 | 0.00013 | 0.00100 | 0.00067 |
| val_accuracy | 44 | 0.90000 | 0.99412 | 0.97139 |
| val_loss | 44 | 0.03233 | 0.46948 | 0.08821 |


### CSV: `outputs/lopo/1dcnn/test_P04_seed42/confusion_matrix.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **3**
- Kolom: ``, `pred_CORRECT`, `pred_INCORRECT`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| pred_CORRECT | 2 | 22.00000 | 221.00000 | 121.50000 |
| pred_INCORRECT | 2 | 25.00000 | 141.00000 | 83.00000 |


### CSV: `outputs/lopo/1dcnn/test_P04_seed42/history.csv`

- Jumlah baris data: **31**
- Jumlah kolom: **5**
- Kolom: `loss`, `accuracy`, `val_loss`, `val_accuracy`, `lr`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 31 | 0.00655 | 0.36458 | 0.05671 |
| accuracy | 31 | 0.83310 | 0.99860 | 0.97867 |
| val_loss | 31 | 0.05506 | 0.56551 | 0.18656 |
| val_accuracy | 31 | 0.78571 | 0.98214 | 0.92281 |
| lr | 31 | 0.00025 | 0.00100 | 0.00083 |


### CSV: `outputs/lopo/1dcnn/test_P04_seed42/metrics_recording.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **11**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 1.00000 | 1.00000 | 1.00000 |
| precision_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| recall_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| f1_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| macro_f1 | 1 | 1.00000 | 1.00000 | 1.00000 |
| balanced_accuracy | 1 | 1.00000 | 1.00000 | 1.00000 |
| roc_auc | 1 | 1.00000 | 1.00000 | 1.00000 |
| tn | 1 | 10.00000 | 10.00000 | 10.00000 |
| fp | 1 | 0.00000 | 0.00000 | 0.00000 |
| fn | 1 | 0.00000 | 0.00000 | 0.00000 |
| tp | 1 | 10.00000 | 10.00000 | 10.00000 |


### CSV: `outputs/lopo/1dcnn/test_P04_seed42/metrics_window.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.88509 | 0.88509 | 0.88509 |
| precision_incorrect | 1 | 0.84940 | 0.84940 | 0.84940 |
| recall_incorrect | 1 | 0.86503 | 0.86503 | 0.86503 |
| f1_incorrect | 1 | 0.85714 | 0.85714 | 0.85714 |
| macro_f1 | 1 | 0.88051 | 0.88051 | 0.88051 |
| balanced_accuracy | 1 | 0.88170 | 0.88170 | 0.88170 |
| roc_auc | 1 | 0.93592 | 0.93592 | 0.93592 |
| tn | 1 | 221.00000 | 221.00000 | 221.00000 |
| fp | 1 | 25.00000 | 25.00000 | 25.00000 |
| fn | 1 | 22.00000 | 22.00000 | 22.00000 |
| tp | 1 | 141.00000 | 141.00000 | 141.00000 |
| seed | 1 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 1 | 1432.00000 | 1432.00000 | 1432.00000 |
| n_val_windows | 1 | 168.00000 | 168.00000 | 168.00000 |
| n_test_windows | 1 | 409.00000 | 409.00000 | 409.00000 |
| best_epoch | 1 | 16.00000 | 16.00000 | 16.00000 |


### CSV: `outputs/lopo/1dcnn/test_P04_seed42/predictions_recording.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **8**
- Kolom: `Source_File`, `Participant`, `Label`, `y_true`, `prob_incorrect_mean`, `prediction`, `correct_prediction`, `n_windows`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 20 | 0.00000 | 1.00000 | 0.50000 |
| prob_incorrect_mean | 20 | 0.01177 | 0.99959 | 0.49161 |
| prediction | 20 | 0.00000 | 1.00000 | 0.50000 |
| correct_prediction | 20 | 1.00000 | 1.00000 | 1.00000 |
| n_windows | 20 | 6.00000 | 26.00000 | 20.45000 |


### CSV: `outputs/lopo/1dcnn/test_P04_seed42/predictions_window.csv`

- Jumlah baris data: **409**
- Jumlah kolom: **8**
- Kolom: `y_true`, `prob_incorrect`, `prediction`, `Source_File`, `Participant`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 409 | 0.00000 | 1.00000 | 0.39853 |
| prob_incorrect | 409 | 0.00003 | 1.00000 | 0.41038 |
| prediction | 409 | 0.00000 | 1.00000 | 0.40587 |
| start_sample | 409 | 0.00000 | 1250.00000 | 519.92665 |
| end_sample | 409 | 99.00000 | 1349.00000 | 618.92665 |


### JSON: `outputs/lopo/1dcnn/test_P04_seed42/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| fitted_on_files | Array dengan 72 elemen |


### JSON: `outputs/lopo/1dcnn/test_P04_seed42/split.json`

| Key | Value |
| --- | --- |
| train_files | Array dengan 72 elemen |
| validation_files | Array dengan 8 elemen |
| test_files | Array dengan 20 elemen |


### CSV: `outputs/lopo/1dcnn/test_P04_seed42/training_log.csv`

- Jumlah baris data: **31**
- Jumlah kolom: **6**
- Kolom: `epoch`, `accuracy`, `loss`, `lr`, `val_accuracy`, `val_loss`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| epoch | 31 | 0.00000 | 30.00000 | 15.00000 |
| accuracy | 31 | 0.83310 | 0.99860 | 0.97867 |
| loss | 31 | 0.00655 | 0.36458 | 0.05671 |
| lr | 31 | 0.00025 | 0.00100 | 0.00083 |
| val_accuracy | 31 | 0.78571 | 0.98214 | 0.92281 |
| val_loss | 31 | 0.05506 | 0.56551 | 0.18656 |


### CSV: `outputs/lopo/1dcnn/test_P05_seed42/confusion_matrix.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **3**
- Kolom: ``, `pred_CORRECT`, `pred_INCORRECT`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| pred_CORRECT | 2 | 6.00000 | 124.00000 | 65.00000 |
| pred_INCORRECT | 2 | 134.00000 | 190.00000 | 162.00000 |


### CSV: `outputs/lopo/1dcnn/test_P05_seed42/history.csv`

- Jumlah baris data: **28**
- Jumlah kolom: **5**
- Kolom: `loss`, `accuracy`, `val_loss`, `val_accuracy`, `lr`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 28 | 0.01722 | 0.35405 | 0.07584 |
| accuracy | 28 | 0.85050 | 0.99428 | 0.97121 |
| val_loss | 28 | 0.11191 | 0.61768 | 0.19676 |
| val_accuracy | 28 | 0.60510 | 0.98089 | 0.93858 |
| lr | 28 | 0.00025 | 0.00100 | 0.00081 |


### CSV: `outputs/lopo/1dcnn/test_P05_seed42/metrics_recording.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **11**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.80000 | 0.80000 | 0.80000 |
| precision_incorrect | 1 | 0.71429 | 0.71429 | 0.71429 |
| recall_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| f1_incorrect | 1 | 0.83333 | 0.83333 | 0.83333 |
| macro_f1 | 1 | 0.79167 | 0.79167 | 0.79167 |
| balanced_accuracy | 1 | 0.80000 | 0.80000 | 0.80000 |
| roc_auc | 1 | 0.99000 | 0.99000 | 0.99000 |
| tn | 1 | 6.00000 | 6.00000 | 6.00000 |
| fp | 1 | 4.00000 | 4.00000 | 4.00000 |
| fn | 1 | 0.00000 | 0.00000 | 0.00000 |
| tp | 1 | 10.00000 | 10.00000 | 10.00000 |


### CSV: `outputs/lopo/1dcnn/test_P05_seed42/metrics_window.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.69163 | 0.69163 | 0.69163 |
| precision_incorrect | 1 | 0.58642 | 0.58642 | 0.58642 |
| recall_incorrect | 1 | 0.96939 | 0.96939 | 0.96939 |
| f1_incorrect | 1 | 0.73077 | 0.73077 | 0.73077 |
| macro_f1 | 1 | 0.68497 | 0.68497 | 0.68497 |
| balanced_accuracy | 1 | 0.72500 | 0.72500 | 0.72500 |
| roc_auc | 1 | 0.90849 | 0.90849 | 0.90849 |
| tn | 1 | 124.00000 | 124.00000 | 124.00000 |
| fp | 1 | 134.00000 | 134.00000 | 134.00000 |
| fn | 1 | 6.00000 | 6.00000 | 6.00000 |
| tp | 1 | 190.00000 | 190.00000 | 190.00000 |
| seed | 1 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 1 | 1398.00000 | 1398.00000 | 1398.00000 |
| n_val_windows | 1 | 157.00000 | 157.00000 | 157.00000 |
| n_test_windows | 1 | 454.00000 | 454.00000 | 454.00000 |
| best_epoch | 1 | 13.00000 | 13.00000 | 13.00000 |


### CSV: `outputs/lopo/1dcnn/test_P05_seed42/predictions_recording.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **8**
- Kolom: `Source_File`, `Participant`, `Label`, `y_true`, `prob_incorrect_mean`, `prediction`, `correct_prediction`, `n_windows`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 20 | 0.00000 | 1.00000 | 0.50000 |
| prob_incorrect_mean | 20 | 0.19285 | 0.99993 | 0.72334 |
| prediction | 20 | 0.00000 | 1.00000 | 0.70000 |
| correct_prediction | 20 | 0.00000 | 1.00000 | 0.80000 |
| n_windows | 20 | 15.00000 | 35.00000 | 22.70000 |


### CSV: `outputs/lopo/1dcnn/test_P05_seed42/predictions_window.csv`

- Jumlah baris data: **454**
- Jumlah kolom: **8**
- Kolom: `y_true`, `prob_incorrect`, `prediction`, `Source_File`, `Participant`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 454 | 0.00000 | 1.00000 | 0.43172 |
| prob_incorrect | 454 | 0.00011 | 1.00000 | 0.69221 |
| prediction | 454 | 0.00000 | 1.00000 | 0.71366 |
| start_sample | 454 | 0.00000 | 1700.00000 | 566.29956 |
| end_sample | 454 | 99.00000 | 1799.00000 | 665.29956 |


### JSON: `outputs/lopo/1dcnn/test_P05_seed42/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| fitted_on_files | Array dengan 72 elemen |


### JSON: `outputs/lopo/1dcnn/test_P05_seed42/split.json`

| Key | Value |
| --- | --- |
| train_files | Array dengan 72 elemen |
| validation_files | Array dengan 8 elemen |
| test_files | Array dengan 20 elemen |


### CSV: `outputs/lopo/1dcnn/test_P05_seed42/training_log.csv`

- Jumlah baris data: **28**
- Jumlah kolom: **6**
- Kolom: `epoch`, `accuracy`, `loss`, `lr`, `val_accuracy`, `val_loss`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| epoch | 28 | 0.00000 | 27.00000 | 13.50000 |
| accuracy | 28 | 0.85050 | 0.99428 | 0.97121 |
| loss | 28 | 0.01722 | 0.35405 | 0.07584 |
| lr | 28 | 0.00025 | 0.00100 | 0.00081 |
| val_accuracy | 28 | 0.60510 | 0.98089 | 0.93858 |
| val_loss | 28 | 0.11191 | 0.61768 | 0.19676 |


### CSV: `outputs/lopo/cnn_lstm/all_lopo_cnn_lstm_recording_metrics.csv`

- Jumlah baris data: **5**
- Jumlah kolom: **14**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 5 | 0.25000 | 1.00000 | 0.79000 |
| precision_incorrect | 5 | 0.14286 | 1.00000 | 0.74069 |
| recall_incorrect | 5 | 0.10000 | 1.00000 | 0.80000 |
| f1_incorrect | 5 | 0.11765 | 1.00000 | 0.76725 |
| macro_f1 | 5 | 0.23274 | 1.00000 | 0.78625 |
| balanced_accuracy | 5 | 0.25000 | 1.00000 | 0.79000 |
| roc_auc | 5 | 0.16000 | 1.00000 | 0.82200 |
| tn | 5 | 4.00000 | 10.00000 | 7.80000 |
| fp | 5 | 0.00000 | 6.00000 | 2.20000 |
| fn | 5 | 0.00000 | 9.00000 | 2.00000 |
| tp | 5 | 1.00000 | 10.00000 | 8.00000 |
| seed | 5 | 42.00000 | 42.00000 | 42.00000 |


### CSV: `outputs/lopo/cnn_lstm/all_lopo_cnn_lstm_window_metrics.csv`

- Jumlah baris data: **5**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 5 | 0.40000 | 0.93500 | 0.75062 |
| precision_incorrect | 5 | 0.21111 | 0.95172 | 0.66773 |
| recall_incorrect | 5 | 0.28571 | 0.95408 | 0.75587 |
| f1_incorrect | 5 | 0.24281 | 0.91391 | 0.70506 |
| macro_f1 | 5 | 0.37298 | 0.93085 | 0.74358 |
| balanced_accuracy | 5 | 0.37186 | 0.92509 | 0.74897 |
| roc_auc | 5 | 0.30488 | 0.98752 | 0.79653 |
| tn | 5 | 120.00000 | 236.00000 | 177.80000 |
| fp | 5 | 7.00000 | 142.00000 | 63.20000 |
| fn | 5 | 8.00000 | 95.00000 | 35.20000 |
| tp | 5 | 38.00000 | 187.00000 | 125.60000 |
| seed | 5 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 5 | 1398.00000 | 1488.00000 | 1440.60000 |
| n_val_windows | 5 | 157.00000 | 170.00000 | 166.60000 |
| n_test_windows | 5 | 351.00000 | 454.00000 | 401.80000 |
| best_epoch | 5 | 10.00000 | 27.00000 | 21.60000 |


### CSV: `outputs/lopo/cnn_lstm/summary_lopo_cnn_lstm_best_epoch.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **2**
- Kolom: `model`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| best_epoch | 1 | 24.00000 | 24.00000 | 24.00000 |


### CSV: `outputs/lopo/cnn_lstm/summary_lopo_cnn_lstm_recording.csv`

- Jumlah baris data: **3**
- Jumlah kolom: **15**
- Kolom: ``, `accuracy`, `accuracy`, `precision_incorrect`, `precision_incorrect`, `recall_incorrect`, `recall_incorrect`, `f1_incorrect`, `f1_incorrect`, `macro_f1`, `macro_f1`, `balanced_accuracy`, `balanced_accuracy`, `roc_auc`, `roc_auc`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.30700 | 0.30700 | 0.30700 |
| precision_incorrect | 1 | 0.34190 | 0.34190 | 0.34190 |
| recall_incorrect | 1 | 0.39370 | 0.39370 | 0.39370 |
| f1_incorrect | 1 | 0.36696 | 0.36696 | 0.36696 |
| macro_f1 | 1 | 0.31447 | 0.31447 | 0.31447 |
| balanced_accuracy | 1 | 0.30700 | 0.30700 | 0.30700 |
| roc_auc | 1 | 0.37070 | 0.37070 | 0.37070 |


### CSV: `outputs/lopo/cnn_lstm/summary_lopo_cnn_lstm_window.csv`

- Jumlah baris data: **3**
- Jumlah kolom: **15**
- Kolom: ``, `accuracy`, `accuracy`, `precision_incorrect`, `precision_incorrect`, `recall_incorrect`, `recall_incorrect`, `f1_incorrect`, `f1_incorrect`, `macro_f1`, `macro_f1`, `balanced_accuracy`, `balanced_accuracy`, `roc_auc`, `roc_auc`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.20892 | 0.20892 | 0.20892 |
| precision_incorrect | 1 | 0.27475 | 0.27475 | 0.27475 |
| recall_incorrect | 1 | 0.28092 | 0.28092 | 0.28092 |
| f1_incorrect | 1 | 0.26975 | 0.26975 | 0.26975 |
| macro_f1 | 1 | 0.21935 | 0.21935 | 0.21935 |
| balanced_accuracy | 1 | 0.22245 | 0.22245 | 0.22245 |
| roc_auc | 1 | 0.28138 | 0.28138 | 0.28138 |


### CSV: `outputs/lopo/cnn_lstm/test_P01_seed42/confusion_matrix.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **3**
- Kolom: ``, `pred_CORRECT`, `pred_INCORRECT`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| pred_CORRECT | 2 | 19.00000 | 236.00000 | 127.50000 |
| pred_INCORRECT | 2 | 7.00000 | 138.00000 | 72.50000 |


### CSV: `outputs/lopo/cnn_lstm/test_P01_seed42/history.csv`

- Jumlah baris data: **25**
- Jumlah kolom: **5**
- Kolom: `loss`, `accuracy`, `val_loss`, `val_accuracy`, `lr`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 25 | 0.00717 | 0.51264 | 0.07607 |
| accuracy | 25 | 0.73940 | 0.99861 | 0.97092 |
| val_loss | 25 | 0.12182 | 0.54968 | 0.19540 |
| val_accuracy | 25 | 0.71176 | 0.95882 | 0.93035 |
| lr | 25 | 0.00025 | 0.00100 | 0.00079 |


### CSV: `outputs/lopo/cnn_lstm/test_P01_seed42/metrics_recording.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **11**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 1.00000 | 1.00000 | 1.00000 |
| precision_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| recall_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| f1_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| macro_f1 | 1 | 1.00000 | 1.00000 | 1.00000 |
| balanced_accuracy | 1 | 1.00000 | 1.00000 | 1.00000 |
| roc_auc | 1 | 1.00000 | 1.00000 | 1.00000 |
| tn | 1 | 10.00000 | 10.00000 | 10.00000 |
| fp | 1 | 0.00000 | 0.00000 | 0.00000 |
| fn | 1 | 0.00000 | 0.00000 | 0.00000 |
| tp | 1 | 10.00000 | 10.00000 | 10.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P01_seed42/metrics_window.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.93500 | 0.93500 | 0.93500 |
| precision_incorrect | 1 | 0.95172 | 0.95172 | 0.95172 |
| recall_incorrect | 1 | 0.87898 | 0.87898 | 0.87898 |
| f1_incorrect | 1 | 0.91391 | 0.91391 | 0.91391 |
| macro_f1 | 1 | 0.93085 | 0.93085 | 0.93085 |
| balanced_accuracy | 1 | 0.92509 | 0.92509 | 0.92509 |
| roc_auc | 1 | 0.98752 | 0.98752 | 0.98752 |
| tn | 1 | 236.00000 | 236.00000 | 236.00000 |
| fp | 1 | 7.00000 | 7.00000 | 7.00000 |
| fn | 1 | 19.00000 | 19.00000 | 19.00000 |
| tp | 1 | 138.00000 | 138.00000 | 138.00000 |
| seed | 1 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 1 | 1439.00000 | 1439.00000 | 1439.00000 |
| n_val_windows | 1 | 170.00000 | 170.00000 | 170.00000 |
| n_test_windows | 1 | 400.00000 | 400.00000 | 400.00000 |
| best_epoch | 1 | 10.00000 | 10.00000 | 10.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P01_seed42/predictions_recording.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **8**
- Kolom: `Source_File`, `Participant`, `Label`, `y_true`, `prob_incorrect_mean`, `prediction`, `correct_prediction`, `n_windows`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 20 | 0.00000 | 1.00000 | 0.50000 |
| prob_incorrect_mean | 20 | 0.02611 | 0.95598 | 0.46535 |
| prediction | 20 | 0.00000 | 1.00000 | 0.50000 |
| correct_prediction | 20 | 1.00000 | 1.00000 | 1.00000 |
| n_windows | 20 | 14.00000 | 26.00000 | 20.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P01_seed42/predictions_window.csv`

- Jumlah baris data: **400**
- Jumlah kolom: **8**
- Kolom: `y_true`, `prob_incorrect`, `prediction`, `Source_File`, `Participant`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 400 | 0.00000 | 1.00000 | 0.39250 |
| prob_incorrect | 400 | 0.00324 | 0.99992 | 0.38154 |
| prediction | 400 | 0.00000 | 1.00000 | 0.36250 |
| start_sample | 400 | 0.00000 | 1250.00000 | 500.37500 |
| end_sample | 400 | 99.00000 | 1349.00000 | 599.37500 |


### JSON: `outputs/lopo/cnn_lstm/test_P01_seed42/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| fitted_on_files | Array dengan 72 elemen |


### JSON: `outputs/lopo/cnn_lstm/test_P01_seed42/split.json`

| Key | Value |
| --- | --- |
| train_files | Array dengan 72 elemen |
| validation_files | Array dengan 8 elemen |
| test_files | Array dengan 20 elemen |


### CSV: `outputs/lopo/cnn_lstm/test_P01_seed42/training_log.csv`

- Jumlah baris data: **25**
- Jumlah kolom: **6**
- Kolom: `epoch`, `accuracy`, `loss`, `lr`, `val_accuracy`, `val_loss`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| epoch | 25 | 0.00000 | 24.00000 | 12.00000 |
| accuracy | 25 | 0.73940 | 0.99861 | 0.97092 |
| loss | 25 | 0.00717 | 0.51264 | 0.07607 |
| lr | 25 | 0.00025 | 0.00100 | 0.00079 |
| val_accuracy | 25 | 0.71176 | 0.95882 | 0.93035 |
| val_loss | 25 | 0.12182 | 0.54968 | 0.19540 |


### CSV: `outputs/lopo/cnn_lstm/test_P02_seed42/confusion_matrix.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **3**
- Kolom: ``, `pred_CORRECT`, `pred_INCORRECT`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| pred_CORRECT | 2 | 95.00000 | 120.00000 | 107.50000 |
| pred_INCORRECT | 2 | 38.00000 | 142.00000 | 90.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P02_seed42/history.csv`

- Jumlah baris data: **39**
- Jumlah kolom: **5**
- Kolom: `loss`, `accuracy`, `val_loss`, `val_accuracy`, `lr`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 39 | 0.00311 | 0.41873 | 0.04682 |
| accuracy | 39 | 0.81259 | 1.00000 | 0.98214 |
| val_loss | 39 | 0.11574 | 0.51538 | 0.19129 |
| val_accuracy | 39 | 0.71429 | 0.96429 | 0.94475 |
| lr | 39 | 0.00013 | 0.00100 | 0.00068 |


### CSV: `outputs/lopo/cnn_lstm/test_P02_seed42/metrics_recording.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **11**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.25000 | 0.25000 | 0.25000 |
| precision_incorrect | 1 | 0.14286 | 0.14286 | 0.14286 |
| recall_incorrect | 1 | 0.10000 | 0.10000 | 0.10000 |
| f1_incorrect | 1 | 0.11765 | 0.11765 | 0.11765 |
| macro_f1 | 1 | 0.23274 | 0.23274 | 0.23274 |
| balanced_accuracy | 1 | 0.25000 | 0.25000 | 0.25000 |
| roc_auc | 1 | 0.16000 | 0.16000 | 0.16000 |
| tn | 1 | 4.00000 | 4.00000 | 4.00000 |
| fp | 1 | 6.00000 | 6.00000 | 6.00000 |
| fn | 1 | 9.00000 | 9.00000 | 9.00000 |
| tp | 1 | 1.00000 | 1.00000 | 1.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P02_seed42/metrics_window.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.40000 | 0.40000 | 0.40000 |
| precision_incorrect | 1 | 0.21111 | 0.21111 | 0.21111 |
| recall_incorrect | 1 | 0.28571 | 0.28571 | 0.28571 |
| f1_incorrect | 1 | 0.24281 | 0.24281 | 0.24281 |
| macro_f1 | 1 | 0.37298 | 0.37298 | 0.37298 |
| balanced_accuracy | 1 | 0.37186 | 0.37186 | 0.37186 |
| roc_auc | 1 | 0.30488 | 0.30488 | 0.30488 |
| tn | 1 | 120.00000 | 120.00000 | 120.00000 |
| fp | 1 | 142.00000 | 142.00000 | 142.00000 |
| fn | 1 | 95.00000 | 95.00000 | 95.00000 |
| tp | 1 | 38.00000 | 38.00000 | 38.00000 |
| seed | 1 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 1 | 1446.00000 | 1446.00000 | 1446.00000 |
| n_val_windows | 1 | 168.00000 | 168.00000 | 168.00000 |
| n_test_windows | 1 | 395.00000 | 395.00000 | 395.00000 |
| best_epoch | 1 | 24.00000 | 24.00000 | 24.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P02_seed42/predictions_recording.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **8**
- Kolom: `Source_File`, `Participant`, `Label`, `y_true`, `prob_incorrect_mean`, `prediction`, `correct_prediction`, `n_windows`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 20 | 0.00000 | 1.00000 | 0.50000 |
| prob_incorrect_mean | 20 | 0.09478 | 0.77258 | 0.40857 |
| prediction | 20 | 0.00000 | 1.00000 | 0.35000 |
| correct_prediction | 20 | 0.00000 | 1.00000 | 0.25000 |
| n_windows | 20 | 12.00000 | 29.00000 | 19.75000 |


### CSV: `outputs/lopo/cnn_lstm/test_P02_seed42/predictions_window.csv`

- Jumlah baris data: **395**
- Jumlah kolom: **8**
- Kolom: `y_true`, `prob_incorrect`, `prediction`, `Source_File`, `Participant`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 395 | 0.00000 | 1.00000 | 0.33671 |
| prob_incorrect | 395 | 0.00026 | 0.99980 | 0.43786 |
| prediction | 395 | 0.00000 | 1.00000 | 0.45570 |
| start_sample | 395 | 0.00000 | 1400.00000 | 525.31646 |
| end_sample | 395 | 99.00000 | 1499.00000 | 624.31646 |


### JSON: `outputs/lopo/cnn_lstm/test_P02_seed42/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| fitted_on_files | Array dengan 72 elemen |


### JSON: `outputs/lopo/cnn_lstm/test_P02_seed42/split.json`

| Key | Value |
| --- | --- |
| train_files | Array dengan 72 elemen |
| validation_files | Array dengan 8 elemen |
| test_files | Array dengan 20 elemen |


### CSV: `outputs/lopo/cnn_lstm/test_P02_seed42/training_log.csv`

- Jumlah baris data: **39**
- Jumlah kolom: **6**
- Kolom: `epoch`, `accuracy`, `loss`, `lr`, `val_accuracy`, `val_loss`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| epoch | 39 | 0.00000 | 38.00000 | 19.00000 |
| accuracy | 39 | 0.81259 | 1.00000 | 0.98214 |
| loss | 39 | 0.00311 | 0.41873 | 0.04682 |
| lr | 39 | 0.00013 | 0.00100 | 0.00068 |
| val_accuracy | 39 | 0.71429 | 0.96429 | 0.94475 |
| val_loss | 39 | 0.11574 | 0.51538 | 0.19129 |


### CSV: `outputs/lopo/cnn_lstm/test_P03_seed42/confusion_matrix.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **3**
- Kolom: ``, `pred_CORRECT`, `pred_INCORRECT`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| pred_CORRECT | 2 | 45.00000 | 147.00000 | 96.00000 |
| pred_INCORRECT | 2 | 49.00000 | 110.00000 | 79.50000 |


### CSV: `outputs/lopo/cnn_lstm/test_P03_seed42/history.csv`

- Jumlah baris data: **36**
- Jumlah kolom: **5**
- Kolom: `loss`, `accuracy`, `val_loss`, `val_accuracy`, `lr`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 36 | 0.00557 | 0.44095 | 0.04325 |
| accuracy | 36 | 0.78898 | 0.99866 | 0.98346 |
| val_loss | 36 | 0.03579 | 0.44234 | 0.09117 |
| val_accuracy | 36 | 0.81176 | 0.98824 | 0.96895 |
| lr | 36 | 0.00013 | 0.00100 | 0.00066 |


### CSV: `outputs/lopo/cnn_lstm/test_P03_seed42/metrics_recording.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **11**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.85000 | 0.85000 | 0.85000 |
| precision_incorrect | 1 | 0.81818 | 0.81818 | 0.81818 |
| recall_incorrect | 1 | 0.90000 | 0.90000 | 0.90000 |
| f1_incorrect | 1 | 0.85714 | 0.85714 | 0.85714 |
| macro_f1 | 1 | 0.84962 | 0.84962 | 0.84962 |
| balanced_accuracy | 1 | 0.85000 | 0.85000 | 0.85000 |
| roc_auc | 1 | 0.95000 | 0.95000 | 0.95000 |
| tn | 1 | 8.00000 | 8.00000 | 8.00000 |
| fp | 1 | 2.00000 | 2.00000 | 2.00000 |
| fn | 1 | 1.00000 | 1.00000 | 1.00000 |
| tp | 1 | 9.00000 | 9.00000 | 9.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P03_seed42/metrics_window.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.73219 | 0.73219 | 0.73219 |
| precision_incorrect | 1 | 0.69182 | 0.69182 | 0.69182 |
| recall_incorrect | 1 | 0.70968 | 0.70968 | 0.70968 |
| f1_incorrect | 1 | 0.70064 | 0.70064 | 0.70064 |
| macro_f1 | 1 | 0.72918 | 0.72918 | 0.72918 |
| balanced_accuracy | 1 | 0.72984 | 0.72984 | 0.72984 |
| roc_auc | 1 | 0.82209 | 0.82209 | 0.82209 |
| tn | 1 | 147.00000 | 147.00000 | 147.00000 |
| fp | 1 | 49.00000 | 49.00000 | 49.00000 |
| fn | 1 | 45.00000 | 45.00000 | 45.00000 |
| tp | 1 | 110.00000 | 110.00000 | 110.00000 |
| seed | 1 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 1 | 1488.00000 | 1488.00000 | 1488.00000 |
| n_val_windows | 1 | 170.00000 | 170.00000 | 170.00000 |
| n_test_windows | 1 | 351.00000 | 351.00000 | 351.00000 |
| best_epoch | 1 | 21.00000 | 21.00000 | 21.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P03_seed42/predictions_recording.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **8**
- Kolom: `Source_File`, `Participant`, `Label`, `y_true`, `prob_incorrect_mean`, `prediction`, `correct_prediction`, `n_windows`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 20 | 0.00000 | 1.00000 | 0.50000 |
| prob_incorrect_mean | 20 | 0.05462 | 0.95758 | 0.49339 |
| prediction | 20 | 0.00000 | 1.00000 | 0.55000 |
| correct_prediction | 20 | 0.00000 | 1.00000 | 0.85000 |
| n_windows | 20 | 13.00000 | 22.00000 | 17.55000 |


### CSV: `outputs/lopo/cnn_lstm/test_P03_seed42/predictions_window.csv`

- Jumlah baris data: **351**
- Jumlah kolom: **8**
- Kolom: `y_true`, `prob_incorrect`, `prediction`, `Source_File`, `Participant`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 351 | 0.00000 | 1.00000 | 0.44160 |
| prob_incorrect | 351 | 0.00005 | 0.99996 | 0.46551 |
| prediction | 351 | 0.00000 | 1.00000 | 0.45299 |
| start_sample | 351 | 0.00000 | 1100.00000 | 424.64387 |
| end_sample | 351 | 99.00000 | 1199.00000 | 523.64387 |


### JSON: `outputs/lopo/cnn_lstm/test_P03_seed42/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| fitted_on_files | Array dengan 72 elemen |


### JSON: `outputs/lopo/cnn_lstm/test_P03_seed42/split.json`

| Key | Value |
| --- | --- |
| train_files | Array dengan 72 elemen |
| validation_files | Array dengan 8 elemen |
| test_files | Array dengan 20 elemen |


### CSV: `outputs/lopo/cnn_lstm/test_P03_seed42/training_log.csv`

- Jumlah baris data: **36**
- Jumlah kolom: **6**
- Kolom: `epoch`, `accuracy`, `loss`, `lr`, `val_accuracy`, `val_loss`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| epoch | 36 | 0.00000 | 35.00000 | 17.50000 |
| accuracy | 36 | 0.78898 | 0.99866 | 0.98346 |
| loss | 36 | 0.00557 | 0.44095 | 0.04325 |
| lr | 36 | 0.00013 | 0.00100 | 0.00066 |
| val_accuracy | 36 | 0.81176 | 0.98824 | 0.96895 |
| val_loss | 36 | 0.03579 | 0.44234 | 0.09117 |


### CSV: `outputs/lopo/cnn_lstm/test_P04_seed42/confusion_matrix.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **3**
- Kolom: ``, `pred_CORRECT`, `pred_INCORRECT`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| pred_CORRECT | 2 | 8.00000 | 185.00000 | 96.50000 |
| pred_INCORRECT | 2 | 61.00000 | 155.00000 | 108.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P04_seed42/history.csv`

- Jumlah baris data: **41**
- Jumlah kolom: **5**
- Kolom: `loss`, `accuracy`, `val_loss`, `val_accuracy`, `lr`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 41 | 0.00155 | 0.46403 | 0.04302 |
| accuracy | 41 | 0.78701 | 1.00000 | 0.98414 |
| val_loss | 41 | 0.05424 | 0.52603 | 0.13248 |
| val_accuracy | 41 | 0.74405 | 0.98214 | 0.95398 |
| lr | 41 | 0.00013 | 0.00100 | 0.00070 |


### CSV: `outputs/lopo/cnn_lstm/test_P04_seed42/metrics_recording.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **11**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.90000 | 0.90000 | 0.90000 |
| precision_incorrect | 1 | 0.83333 | 0.83333 | 0.83333 |
| recall_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| f1_incorrect | 1 | 0.90909 | 0.90909 | 0.90909 |
| macro_f1 | 1 | 0.89899 | 0.89899 | 0.89899 |
| balanced_accuracy | 1 | 0.90000 | 0.90000 | 0.90000 |
| roc_auc | 1 | 1.00000 | 1.00000 | 1.00000 |
| tn | 1 | 8.00000 | 8.00000 | 8.00000 |
| fp | 1 | 2.00000 | 2.00000 | 2.00000 |
| fn | 1 | 0.00000 | 0.00000 | 0.00000 |
| tp | 1 | 10.00000 | 10.00000 | 10.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P04_seed42/metrics_window.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.83130 | 0.83130 | 0.83130 |
| precision_incorrect | 1 | 0.71759 | 0.71759 | 0.71759 |
| recall_incorrect | 1 | 0.95092 | 0.95092 | 0.95092 |
| f1_incorrect | 1 | 0.81794 | 0.81794 | 0.81794 |
| macro_f1 | 1 | 0.83038 | 0.83038 | 0.83038 |
| balanced_accuracy | 1 | 0.85148 | 0.85148 | 0.85148 |
| roc_auc | 1 | 0.93331 | 0.93331 | 0.93331 |
| tn | 1 | 185.00000 | 185.00000 | 185.00000 |
| fp | 1 | 61.00000 | 61.00000 | 61.00000 |
| fn | 1 | 8.00000 | 8.00000 | 8.00000 |
| tp | 1 | 155.00000 | 155.00000 | 155.00000 |
| seed | 1 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 1 | 1432.00000 | 1432.00000 | 1432.00000 |
| n_val_windows | 1 | 168.00000 | 168.00000 | 168.00000 |
| n_test_windows | 1 | 409.00000 | 409.00000 | 409.00000 |
| best_epoch | 1 | 26.00000 | 26.00000 | 26.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P04_seed42/predictions_recording.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **8**
- Kolom: `Source_File`, `Participant`, `Label`, `y_true`, `prob_incorrect_mean`, `prediction`, `correct_prediction`, `n_windows`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 20 | 0.00000 | 1.00000 | 0.50000 |
| prob_incorrect_mean | 20 | 0.07415 | 0.99948 | 0.60168 |
| prediction | 20 | 0.00000 | 1.00000 | 0.60000 |
| correct_prediction | 20 | 0.00000 | 1.00000 | 0.90000 |
| n_windows | 20 | 6.00000 | 26.00000 | 20.45000 |


### CSV: `outputs/lopo/cnn_lstm/test_P04_seed42/predictions_window.csv`

- Jumlah baris data: **409**
- Jumlah kolom: **8**
- Kolom: `y_true`, `prob_incorrect`, `prediction`, `Source_File`, `Participant`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 409 | 0.00000 | 1.00000 | 0.39853 |
| prob_incorrect | 409 | 0.00003 | 1.00000 | 0.52916 |
| prediction | 409 | 0.00000 | 1.00000 | 0.52812 |
| start_sample | 409 | 0.00000 | 1250.00000 | 519.92665 |
| end_sample | 409 | 99.00000 | 1349.00000 | 618.92665 |


### JSON: `outputs/lopo/cnn_lstm/test_P04_seed42/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| fitted_on_files | Array dengan 72 elemen |


### JSON: `outputs/lopo/cnn_lstm/test_P04_seed42/split.json`

| Key | Value |
| --- | --- |
| train_files | Array dengan 72 elemen |
| validation_files | Array dengan 8 elemen |
| test_files | Array dengan 20 elemen |


### CSV: `outputs/lopo/cnn_lstm/test_P04_seed42/training_log.csv`

- Jumlah baris data: **41**
- Jumlah kolom: **6**
- Kolom: `epoch`, `accuracy`, `loss`, `lr`, `val_accuracy`, `val_loss`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| epoch | 41 | 0.00000 | 40.00000 | 20.00000 |
| accuracy | 41 | 0.78701 | 1.00000 | 0.98414 |
| loss | 41 | 0.00155 | 0.46403 | 0.04302 |
| lr | 41 | 0.00013 | 0.00100 | 0.00070 |
| val_accuracy | 41 | 0.74405 | 0.98214 | 0.95398 |
| val_loss | 41 | 0.05424 | 0.52603 | 0.13248 |


### CSV: `outputs/lopo/cnn_lstm/test_P05_seed42/confusion_matrix.csv`

- Jumlah baris data: **2**
- Jumlah kolom: **3**
- Kolom: ``, `pred_CORRECT`, `pred_INCORRECT`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| pred_CORRECT | 2 | 9.00000 | 201.00000 | 105.00000 |
| pred_INCORRECT | 2 | 57.00000 | 187.00000 | 122.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P05_seed42/history.csv`

- Jumlah baris data: **42**
- Jumlah kolom: **5**
- Kolom: `loss`, `accuracy`, `val_loss`, `val_accuracy`, `lr`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| loss | 42 | 0.00448 | 0.44636 | 0.04818 |
| accuracy | 42 | 0.78326 | 0.99928 | 0.98047 |
| val_loss | 42 | 0.00868 | 0.58100 | 0.10887 |
| val_accuracy | 42 | 0.65605 | 1.00000 | 0.96012 |
| lr | 42 | 0.00025 | 0.00100 | 0.00087 |


### CSV: `outputs/lopo/cnn_lstm/test_P05_seed42/metrics_recording.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **11**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.95000 | 0.95000 | 0.95000 |
| precision_incorrect | 1 | 0.90909 | 0.90909 | 0.90909 |
| recall_incorrect | 1 | 1.00000 | 1.00000 | 1.00000 |
| f1_incorrect | 1 | 0.95238 | 0.95238 | 0.95238 |
| macro_f1 | 1 | 0.94987 | 0.94987 | 0.94987 |
| balanced_accuracy | 1 | 0.95000 | 0.95000 | 0.95000 |
| roc_auc | 1 | 1.00000 | 1.00000 | 1.00000 |
| tn | 1 | 9.00000 | 9.00000 | 9.00000 |
| fp | 1 | 1.00000 | 1.00000 | 1.00000 |
| fn | 1 | 0.00000 | 0.00000 | 0.00000 |
| tp | 1 | 10.00000 | 10.00000 | 10.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P05_seed42/metrics_window.csv`

- Jumlah baris data: **1**
- Jumlah kolom: **18**
- Kolom: `accuracy`, `precision_incorrect`, `recall_incorrect`, `f1_incorrect`, `macro_f1`, `balanced_accuracy`, `roc_auc`, `tn`, `fp`, `fn`, `tp`, `model`, `test_person`, `seed`, `n_train_windows`, `n_val_windows`, `n_test_windows`, `best_epoch`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.85463 | 0.85463 | 0.85463 |
| precision_incorrect | 1 | 0.76639 | 0.76639 | 0.76639 |
| recall_incorrect | 1 | 0.95408 | 0.95408 | 0.95408 |
| f1_incorrect | 1 | 0.85000 | 0.85000 | 0.85000 |
| macro_f1 | 1 | 0.85449 | 0.85449 | 0.85449 |
| balanced_accuracy | 1 | 0.86658 | 0.86658 | 0.86658 |
| roc_auc | 1 | 0.93486 | 0.93486 | 0.93486 |
| tn | 1 | 201.00000 | 201.00000 | 201.00000 |
| fp | 1 | 57.00000 | 57.00000 | 57.00000 |
| fn | 1 | 9.00000 | 9.00000 | 9.00000 |
| tp | 1 | 187.00000 | 187.00000 | 187.00000 |
| seed | 1 | 42.00000 | 42.00000 | 42.00000 |
| n_train_windows | 1 | 1398.00000 | 1398.00000 | 1398.00000 |
| n_val_windows | 1 | 157.00000 | 157.00000 | 157.00000 |
| n_test_windows | 1 | 454.00000 | 454.00000 | 454.00000 |
| best_epoch | 1 | 27.00000 | 27.00000 | 27.00000 |


### CSV: `outputs/lopo/cnn_lstm/test_P05_seed42/predictions_recording.csv`

- Jumlah baris data: **20**
- Jumlah kolom: **8**
- Kolom: `Source_File`, `Participant`, `Label`, `y_true`, `prob_incorrect_mean`, `prediction`, `correct_prediction`, `n_windows`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 20 | 0.00000 | 1.00000 | 0.50000 |
| prob_incorrect_mean | 20 | 0.02357 | 0.99998 | 0.60091 |
| prediction | 20 | 0.00000 | 1.00000 | 0.55000 |
| correct_prediction | 20 | 0.00000 | 1.00000 | 0.95000 |
| n_windows | 20 | 15.00000 | 35.00000 | 22.70000 |


### CSV: `outputs/lopo/cnn_lstm/test_P05_seed42/predictions_window.csv`

- Jumlah baris data: **454**
- Jumlah kolom: **8**
- Kolom: `y_true`, `prob_incorrect`, `prediction`, `Source_File`, `Participant`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| y_true | 454 | 0.00000 | 1.00000 | 0.43172 |
| prob_incorrect | 454 | 0.00002 | 1.00000 | 0.54645 |
| prediction | 454 | 0.00000 | 1.00000 | 0.53744 |
| start_sample | 454 | 0.00000 | 1700.00000 | 566.29956 |
| end_sample | 454 | 99.00000 | 1799.00000 | 665.29956 |


### JSON: `outputs/lopo/cnn_lstm/test_P05_seed42/scaler.json`

| Key | Value |
| --- | --- |
| features | Array dengan 6 elemen |
| mean | Array dengan 6 elemen |
| std | Array dengan 6 elemen |
| fitted_on_files | Array dengan 72 elemen |


### JSON: `outputs/lopo/cnn_lstm/test_P05_seed42/split.json`

| Key | Value |
| --- | --- |
| train_files | Array dengan 72 elemen |
| validation_files | Array dengan 8 elemen |
| test_files | Array dengan 20 elemen |


### CSV: `outputs/lopo/cnn_lstm/test_P05_seed42/training_log.csv`

- Jumlah baris data: **42**
- Jumlah kolom: **6**
- Kolom: `epoch`, `accuracy`, `loss`, `lr`, `val_accuracy`, `val_loss`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| epoch | 42 | 0.00000 | 41.00000 | 20.50000 |
| accuracy | 42 | 0.78326 | 0.99928 | 0.98047 |
| loss | 42 | 0.00448 | 0.44636 | 0.04818 |
| lr | 42 | 0.00025 | 0.00100 | 0.00087 |
| val_accuracy | 42 | 0.65605 | 1.00000 | 0.96012 |
| val_loss | 42 | 0.00868 | 0.58100 | 0.10887 |


### CSV: `outputs/selected_recordings_manifest.csv`

- Jumlah baris data: **100**
- Jumlah kolom: **7**
- Kolom: `Participant`, `Label`, `Record`, `Source_File`, `Path`, `Samples`, `Exercise`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| Samples | 100 | 708.00000 | 1816.00000 | 1101.58000 |


### CSV: `outputs/summary_lopo_recording.csv`

- Jumlah baris data: **3**
- Jumlah kolom: **15**
- Kolom: ``, `accuracy`, `accuracy`, `precision_incorrect`, `precision_incorrect`, `recall_incorrect`, `recall_incorrect`, `f1_incorrect`, `f1_incorrect`, `macro_f1`, `macro_f1`, `balanced_accuracy`, `balanced_accuracy`, `roc_auc`, `roc_auc`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.17889 | 0.17889 | 0.17889 |
| precision_incorrect | 1 | 0.18368 | 0.18368 | 0.18368 |
| recall_incorrect | 1 | 0.35777 | 0.35777 | 0.35777 |
| f1_incorrect | 1 | 0.27341 | 0.27341 | 0.27341 |
| macro_f1 | 1 | 0.20804 | 0.20804 | 0.20804 |
| balanced_accuracy | 1 | 0.17889 | 0.17889 | 0.17889 |
| roc_auc | 1 | 0.27135 | 0.27135 | 0.27135 |


### CSV: `outputs/summary_lopo_window.csv`

- Jumlah baris data: **3**
- Jumlah kolom: **15**
- Kolom: ``, `accuracy`, `accuracy`, `precision_incorrect`, `precision_incorrect`, `recall_incorrect`, `recall_incorrect`, `f1_incorrect`, `f1_incorrect`, `macro_f1`, `macro_f1`, `balanced_accuracy`, `balanced_accuracy`, `roc_auc`, `roc_auc`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| accuracy | 1 | 0.11452 | 0.11452 | 0.11452 |
| precision_incorrect | 1 | 0.15645 | 0.15645 | 0.15645 |
| recall_incorrect | 1 | 0.25303 | 0.25303 | 0.25303 |
| f1_incorrect | 1 | 0.17462 | 0.17462 | 0.17462 |
| macro_f1 | 1 | 0.13161 | 0.13161 | 0.13161 |
| balanced_accuracy | 1 | 0.12316 | 0.12316 | 0.12316 |
| roc_auc | 1 | 0.21326 | 0.21326 | 0.21326 |


### CSV: `outputs/window_manifest.csv`

- Jumlah baris data: **2009**
- Jumlah kolom: **6**
- Kolom: `Source_File`, `Participant`, `Record`, `Label`, `start_sample`, `end_sample`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| start_sample | 2009 | 0.00000 | 1700.00000 | 510.92583 |
| end_sample | 2009 | 99.00000 | 1799.00000 | 609.92583 |


### CSV: `outputs/window_qc.csv`

- Jumlah baris data: **100**
- Jumlah kolom: **4**
- Kolom: `Source_File`, `windows_saturation_rejected`, `windows_timestamp_rejected`, `record_shorter_than_window`

Ringkasan kolom numerik:
| Kolom | Jumlah nilai | Minimum | Maksimum | Rata-rata |
| --- | --- | --- | --- | --- |
| windows_saturation_rejected | 100 | 0.00000 | 9.00000 | 0.43000 |
| windows_timestamp_rejected | 100 | 0.00000 | 0.00000 | 0.00000 |
| record_shorter_than_window | 100 | 0.00000 | 0.00000 | 0.00000 |


### Dokumen: `PROJECT_HANDOVER.md`

```text
# OHP TINYML PROJECT HANDOVER

- Generated: 2026-12-11T17:02:57
- Project: `OHP_TinyML_ESP32C3_Project`
- Purpose: handover untuk melanjutkan eksperimen CNN-LSTM

Dokumen dibuat otomatis. Informasi yang tidak ditemukan tidak boleh dianggap sebagai konfigurasi yang sudah benar.

## 1. PROJECT STRUCTURE
- dataset/
  - Person 1/
    - Correct/
      - REC0077.CSV
      - REC0078.CSV
      - REC0079.CSV
      - REC0080.CSV
      - REC0081.CSV
      - REC0083.CSV
      - REC0084.CSV
      - REC0085.CSV
      - REC0086.CSV
      - REC0087.CSV
    - Incorrect/
      - REC0088.CSV
      - REC0089.CSV
      - REC0090.CSV
      - REC0091.CSV
      - REC0092.CSV
      - REC0093.CSV
      - REC0094.CSV
      - REC0096.CSV
      - REC0097.CSV
      - REC0098.CSV
  - Person 2/
    - Correct/
      - REC0030.CSV
      - REC0031.CSV
      - REC0032.CSV
      - REC0033.CSV
      - REC0038.CSV
      - REC0039.CSV
      - REC0040.CSV
      - REC0041.CSV
      - REC0120.CSV
      - REC0121.CSV
      - REC0122.CSV
    - Incorrect/
      - REC0034.CSV
      - REC0035.CSV
      - REC0036.CSV
      - REC0037.CSV
      - REC0042.CSV
      - REC0043.CSV
      - REC0044.CSV
      - REC0045.CSV
      - REC0123.CSV
      - REC0124.CSV
      - REC0125.CSV
  - Person 3/
    - Correct/
      - REC0046.CSV
      - REC0047.CSV
      - REC0048.CSV
      - REC0049.CSV
      - REC0050.CSV
      - REC0126.CSV
      - REC0127.CSV
      - REC0128.CSV
      - REC0129.CSV
      - REC0130.CSV
    - Incorrect/
      - REC0051.CSV
      - REC0052.CSV
      - REC0053.CSV
      - REC0054.CSV
      - REC0055.CSV
      - REC0131.CSV
      - REC0132.CSV
      - REC0133.CSV
      - REC0134.CSV
      - REC0135.CSV
  - Person 4/
    - Correct/
      - REC0056.CSV
      - REC0057.CSV
      - REC0058.CSV
      - REC0059.CSV
      - REC0060.CSV
      - REC0061.CSV
      - REC0062.CSV
      - REC0063.CSV
      - REC0064.CSV
      - REC0065.CSV
    - Incorrect/
      - REC0066.CSV
      - REC0067.CSV
      - REC0068.CSV
      - REC0069.CSV
      - REC0070.CSV
      - REC0071.CSV
      - REC0072.CSV
      - REC0073.CSV
      - REC0074.CSV
      - REC0075.CSV
  - Person 5/
    - Correct/
      - REC0100.CSV
      - REC0101.CSV
      - REC0102.CSV
      - REC0103.CSV
      - REC0104.CSV
      - REC0105.CSV
      - REC0106.CSV
      - REC0107.CSV
      - REC0108.CSV
      - REC0109.CSV
    - Incorrect/
      - REC0110.CSV
      - REC0111.CSV
      - REC0112.CSV
      - REC0113.CSV
      - REC0114.CSV
      - REC0115.CSV
      - REC0116.CSV
      - REC0117.CSV
      - REC0118.CSV
      - REC0119.CSV
- firmware/
  - ohp_tflm_test/
    - model_data.h
    - ohp_tflm_test.ino
    - test_vectors.h
- make_handover.py
- make_project_notes.py
- OHP_PROJECT_NOTES.txt
- outputs/
  - all_lopo_recording_metrics.csv
  - all_lopo_window_metrics.csv
  - excluded_recordings.csv
  - final_1dcnn/
    - excluded_recordings.csv
    - final_1dcnn.keras
    - final_1dcnn_float32.tflite
    - final_1dcnn_int8.tflite
    - int8_parity_comparison.csv
    - scaler.json
    - selected_recordings_manifest.csv
    - tflite_parity_comparison.csv
    - training_history.csv
    - training_summary.json
    - window_manifest.csv
    - window_qc.csv
  - lopo/
    - 1dcnn/
      - test_P01_seed42/
      - test_P02_seed42/
      - test_P03_seed42/
      - test_P04_seed42/
      - test_P05_seed42/
    - cnn_lstm/
      - test_P01_seed42/
      - test_P02_seed42/
      - test_P03_seed42/
      - test_P04_seed42/
      - test_P05_seed42/
  - selected_recordings_manifest.csv
  - summary_lopo_recording.csv
  - summary_lopo_window.csv
  - window_manifest.csv
  - window_qc.csv
- README.md
- requirements.txt
- src/
  - analyze_int8_parity.py
  - config.py
  - convert_tflite.py
  - convert_tflite_to_header.py
  - export_tflite.py
  - generate_test_vectors.py
  - inspect_tflite.py
  - models.py
  - preprocessing.py
  - quantize_int8.py
  - train.py
  - train_final_1dcnn.py

## 2. FILE INVENTORY
- code: 16 files
- config: 22 files
- csv: 187 files
- logs: 2 files
- models: 13 files

## 3. DATASET SUMMARY
**File:** `dataset/Person 1/Correct/REC0077.CSV`
- Rows: 1209
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1209}
- Conditions: {'OHP': 1209}

**File:** `dataset/Person 1/Correct/REC0078.CSV`
- Rows: 1179
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Accel_Z_g, Gyro_X_dps, Gyro_Y_dps, Gyro_Z_dps, Accel_Saturated, Gyro_Saturated
- Label distribution: {}
- Participants: {'P01': 1179}
- Conditions: {'OHP': 1179}

**File:** `dataset/Person 1/Correct/REC0079.CSV`
- Rows: 1183
- Columns: 15
- Column names: Session_ID, Participant_ID, Exercise, Set_ID, Sample_Index, Timestamp_us, Elapsed_us, Accel_X_g, Accel_Y_g, Acc
```
- Isi dipotong pada 5.000 karakter pertama.

### Dokumen: `README.md`

```text

# OHP Wearable TinyML — ESP32-C3 + MPU6050

Project ini berisi pipeline untuk:
1. Validasi dan preprocessing dataset CSV.
2. Training dan evaluasi 1D-CNN serta CNN-LSTM dengan Leave-One-Person-Out (LOPO).
3. Training ulang model deployment menggunakan seluruh data pengembangan.
4. Konversi TFLite INT8, pemeriksaan parity Keras–TFLite, dan pembuatan header C.
5. Firmware pembanding yang menjalankan kedua model secara berurutan dan menampilkan hasil serta latency pada OLED.

## 0. Struktur folder

```text
ohp_tinyml_project/
  dataset/                         # 5 folder Person, diekstrak dari ZIP
  src/
    config.py
    preprocessing.py
    models.py
    train.py
    train_final.py
    export_tflite.py
  outputs/                         # dibuat saat proses berjalan
  firmware/ESP32C3_OHP_Compare/
    ESP32C3_OHP_Compare.ino
    generated/                      # header hasil export diletakkan di sini
```

ZIP dataset terbaru telah diperiksa. Untuk menjalankan di komputer lain, ekstrak isi folder `Person dan Set` dari ZIP ke folder `dataset/` sehingga path menjadi `dataset/Person 1/Correct/*.CSV`, dan seterusnya.

## 1. Hasil audit dataset yang diberikan

- 102 CSV awal.
- Person 1, 3, 4, 5: 10 rekaman per label.
- Person 2: 11 rekaman per label.
- Balancing menggunakan seed 42 mempertahankan 10 rekaman per label per orang.
- Rekaman yang dikeluarkan dengan seed 42:
  - `Person02/CORRECT/REC0122`
  - `Person02/INCORRECT/REC0036`
- Total dataset terpilih: 100 rekaman (50 CORRECT, 50 INCORRECT).
- Total sampel mentah: 110,158.
- Audit timestamp: tidak ditemukan timestamp duplikat/mundur dan tidak ditemukan gap >40 ms.
- QC saturation menolak 43 window.
- Window valid: 2,009 (1,205 CORRECT dan 804 INCORRECT).

Meskipun jumlah rekaman seimbang, jumlah window tidak seimbang karena durasi rekaman berbeda. Class weight tetap diaktifkan. Jangan melakukan balancing window sebelum split karena berisiko menyebabkan leakage.

### Catatan format CSV

Header di arsip tidak konsisten: beberapa file kehilangan nama kolom `Label` dan beberapa menggabungkan `Gyro_Z_dps` dengan `Accel_Saturated`. Baris data tetap berisi 16 field dengan urutan yang konsisten. `preprocessing.py` memasang nama kolom kanonis berdasarkan urutan field, lalu memvalidasi Participant_ID, Exercise=OHP, dan Label terhadap folder. Jangan mengubah urutan kolom pada file mentah.

`REC0029` tidak ditemukan pada ZIP terbaru. Karena itu tidak ada pengecualian REC0029 yang diterapkan. Jika kelak file tersebut ada, tambahkan identitas lengkap seperti `Person02/CORRECT/REC0029` ke argumen `exclude_groups` pada `load_dataset`, bukan hanya nama REC.

## 2. Lingkungan Python

Direkomendasikan Python 3.10 (hindari Python 3.13 untuk TensorFlow 2.15).

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Preprocessing dan manifest

Dari root folder project:

```bash
python src/preprocessing.py --data dataset --out outputs --seed 42
```

File keluaran:
- `selected_recordings_manifest.csv`
- `excluded_recordings.csv`
- `window_manifest.csv`
- `window_qc.csv`

Windowing: 100 sampel (2 detik pada 50 Hz), stride 50 (overlap 50%). Window tidak pernah melewati batas file rekaman. Window yang mengandung saturation atau timestamp dt <=0 / >40 ms ditolak. Z-score scaler dihitung per fold hanya dari rekaman training.

## 4. Training dan LOPO testing dua model

Smoke test awal:

```bash
python src/train.py --data dataset --out outputs --seeds 42
```

Untuk hasil yang lebih stabil bila waktu komputasi memungkinkan:

```bash
python src/train.py --data dataset --out outputs --seeds 42,43,44
```

Default menjalankan kedua model. Parameter yang sama:
- Maksimum epoch 100
- Batch size 32
- Adam, learning rate 0.001
- Binary crossentropy
- Early stopping patience 15, restore best weights
- ReduceLROnPlateau patience 6
- Class weight balanced
- Window 100, stride 50

LOPO:
- Satu partisipan menjadi test.
- Dari masing-masing partisipan selain test, satu file per kelas dipilih sebagai validation.
- Rekaman sisanya menjadi training.
- Validation dan test tidak saling tumpang tindih.
- Scaler hanya fit pada file training.
- Kedua model menggunakan pembagian file dan seed yang sama.

Hasil disimpan pada `outputs/lopo/<model>/test_Pxx_seedYY/`:
- model.keras
- scaler.json
- split.json
- metrics_window.csv
- metrics_recording.csv
- predictions_window.csv
- predictions_recording.csv
- confusion_matrix.csv/png
- history.csv dan loss_curve.png

Ringkasan:
- `all_lopo_window_metrics.csv`
- `all_lopo_recording_metrics.csv`
- `summary_lopo_window.csv`
- `summary_lopo_recording.csv`

Metrik meliputi accuracy, precision/recall/F1 untuk INCORRECT, Macro F1, balanced accuracy, ROC-AUC, dan confusion matrix. Window-level adalah metrik utama per-window; recording-level menggabungkan probabilitas window dalam satu file menggunakan mean probability lalu threshold 0.5. Window sali
```
- Isi dipotong pada 5.000 karakter pertama.

### Dokumen: `requirements.txt`

```text
numpy==1.26.4
pandas==2.2.3
scikit-learn==1.5.2
matplotlib==3.9.2
tensorflow==2.15.1

```

### Python source: `src/analyze_int8_parity.py`

- Imports: `numpy`, `pandas`, `pathlib`
- Functions: Tidak ditemukan
- Classes: Tidak ditemukan

### Python source: `src/config.py`

- Imports: `pathlib`
- Functions: Tidak ditemukan
- Classes: Tidak ditemukan

### Python source: `src/convert_cnn_lstm_int8.py`

- Imports: `argparse`, `config`, `json`, `numpy`, `pandas`, `pathlib`, `preprocessing`, `tensorflow`
- Functions: `main`, `representative_dataset`, `serving_function`
- Classes: Tidak ditemukan

### Python source: `src/convert_tflite.py`

- Imports: `config`, `json`, `numpy`, `pandas`, `pathlib`, `preprocessing`, `tensorflow`
- Functions: `load_scaler`
- Classes: Tidak ditemukan

### Python source: `src/convert_tflite_to_header.py`

- Imports: `pathlib`
- Functions: Tidak ditemukan
- Classes: Tidak ditemukan

### Python source: `src/export_tflite.py`

- Imports: `argparse`, `config`, `json`, `numpy`, `pathlib`, `preprocessing`, `tensorflow`
- Functions: `main`, `representative`, `write_header`
- Classes: Tidak ditemukan

### Python source: `src/generate_1D_cnn_headers.py`

- Imports: `config`, `json`, `numpy`, `pandas`, `pathlib`, `preprocessing`, `tensorflow`
- Functions: Tidak ditemukan
- Classes: Tidak ditemukan

### Python source: `src/generate_cnn_lstm_headers.py`

- Imports: `argparse`, `config`, `json`, `numpy`, `pathlib`, `preprocessing`, `sys`, `tensorflow`
- Functions: `calculate_checksum`, `create_reference_interpreter`, `generate_model_header`, `generate_test_header`, `load_scaler`, `main`, `quantize_window`, `run_tflite_inference`, `write_array`
- Classes: Tidak ditemukan

### Python source: `src/inspect_tflite.py`

- Imports: `json`, `pathlib`, `tensorflow`
- Functions: Tidak ditemukan
- Classes: Tidak ditemukan

### Python source: `src/models.py`

- Imports: `tensorflow`, `tensorflow.keras`
- Functions: `build_model`
- Classes: Tidak ditemukan

### Python source: `src/preprocessing.py`

- Imports: `argparse`, `config`, `json`, `numpy`, `pandas`, `pathlib`, `re`
- Functions: `_person_num`, `fit_zscore`, `load_dataset`, `main`, `make_windows`, `save_manifest`
- Classes: Tidak ditemukan

### Python source: `src/quantize_int8.py`

- Imports: `config`, `json`, `numpy`, `pandas`, `pathlib`, `preprocessing`, `tensorflow`
- Functions: `load_scaler`, `representative_dataset`
- Classes: Tidak ditemukan

### Python source: `src/train.py`

- Imports: `argparse`, `config`, `json`, `matplotlib.pyplot`, `models`, `numpy`, `os`, `pandas`, `pathlib`, `preprocessing`, `random`, `sklearn.metrics`, `sklearn.utils.class_weight`, `tensorflow`
- Functions: `aggregate_recordings`, `main`, `make_lopo_splits`, `metrics`, `run_fold`, `set_seed`, `subset`
- Classes: Tidak ditemukan

### Python source: `src/train_final_1dcnn.py`

- Imports: `argparse`, `config`, `json`, `models`, `numpy`, `pandas`, `pathlib`, `preprocessing`, `random`, `tensorflow`
- Functions: `calculate_class_weights`, `main`, `set_seed`
- Classes: Tidak ditemukan

### Python source: `src/train_final_cnn_lstm.py`

- Imports: `argparse`, `config`, `json`, `models`, `numpy`, `pandas`, `pathlib`, `preprocessing`, `random`, `tensorflow`
- Functions: `calculate_class_weights`, `main`, `set_seed`
- Classes: Tidak ditemukan

## 16. Kesimpulan Status Penelitian

Pipeline utama penelitian telah terbentuk mulai dari pengambilan data, preprocessing, pelatihan model, evaluasi LOPO, konversi INT8, hingga implementasi awal pada ESP32-C3.

Model CNN-LSTM telah berhasil dijalankan pada ESP32-C3 dalam pengujian terisolasi dan firmware awal. Namun, pengujian tersebut belum cukup untuk menyatakan keseluruhan sistem telah tervalidasi.

Fokus pekerjaan berikutnya adalah memastikan konsistensi sliding window firmware, menginvestigasi sensor read error, memperbaiki ground truth pengujian transisi, serta melengkapi pengukuran performa dan reliabilitas sistem.