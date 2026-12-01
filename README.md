# 🕵️‍♂️ Deepfake Face Detection using MobileNetV2

[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Keras](https://img.shields.io/badge/Keras-v3-D00000?logo=keras&logoColor=white)](https://keras.io)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Repositori ini berisi implementasi proyek **Deteksi Deepfake Wajah (Real vs Fake)** berbasis pembelajaran mendalam (Deep Learning) menggunakan arsitektur **MobileNetV2**. Proyek ini dikembangkan sebagai bagian dari penelitian Tugas Akhir / Skripsi dengan fokus pada efisiensi komputasi menggunakan teknik *Transfer Learning* dan *Fine-Tuning*, serta berhasil mencapai akurasi pengujian sebesar **92.01%**.

---

## 📌 Ringkasan Proyek

- **Arsitektur Model:** MobileNetV2 (Pre-trained on ImageNet) + Custom Fully Connected Layers
- **Ukuran Input:** $224 \times 224 \times 3$ (RGB)
- **Dataset:** 140k Real and Fake Faces (Kaggle Dataset)
- **Ukuran Data Latih:** 60,000 Gambar (Seimbang)
- **Ukuran Data Uji:** 20,000 Gambar (Seimbang)
- **Akurasi Akhir:** **92.01%** pada Data Uji (Test Set)
- **Metode Optimasi:** Mixed Precision (`mixed_float16`) untuk efisiensi VRAM/GPU, Global Average Pooling, Dropout (0.3), Adam Optimizer.

---

## 📊 Hasil Evaluasi Model

Model dievaluasi secara komprehensif menggunakan metrik klasifikasi standar industri:

### 1. Metrik Klasifikasi (Classification Report)

| Kelas | Precision | Recall | F1-Score | Jumlah Sampel (Support) |
|---|---|---|---|---|
| **FAKE** | 0.95 | 0.89 | 0.92 | 10,000 |
| **REAL** | 0.89 | 0.95 | 0.92 | 10,000 |
| **Rata-rata / Total** | **0.92** | **0.92** | **0.92** | **20,000** |
| **Akurasi Global** | | | **92.01%** | |

### 2. Analisis Kelemahan (Error Analysis)
- **False Negatives (FN):** Gambar wajah palsu (Fake) yang lolos dideteksi sebagai wajah asli (Real).
- **False Positives (FP):** Gambar wajah asli (Real) yang teridentifikasi secara salah sebagai manipulasi (Fake).

---

## ⚙️ Metodologi Eksperimen

Eksperimen dilakukan dalam dua fase training utama:
1. **Fase 1: Feature Extraction**
   Membekukan (*freeze*) bobot dasar MobileNetV2 dan hanya melatih lapisan klasifikasi atas (*Dense Layers*) selama 10 epoch dengan Adam optimizer standar.
2. **Fase 2: Fine-Tuning**
   Membuka (*unfreeze*) 50 layer terakhir dari MobileNetV2 untuk beradaptasi secara spesifik dengan karakteristik deteksi artefak visual palsu pada wajah, menggunakan *learning rate* yang sangat kecil ($10^{-5}$) guna menghindari kerusakan bobot fitur yang sudah matang.

---

## 🛠️ Cara Menggunakan Model

### Prasyarat
Install pustaka yang dibutuhkan:
```bash
pip install tensorflow numpy matplotlib
```

### Deteksi Citra Tunggal
```python
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np

# 1. Muat Model
model = tf.keras.models.load_model('model_skripsi_92persen.keras')

# 2. Pra-pemrosesan Gambar
def prediksi_gambar(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    # Inferensi
    score = model.predict(img_batch)[0][0]

    if score > 0.5:
        print(f"Hasil: REAL (Asli) | Keyakinan: {score * 100:.2f}%")
    else:
        print(f"Hasil: FAKE (Deepfake) | Keyakinan: {(1 - score) * 100:.2f}%")

prediksi_gambar('path_foto_anda.jpg')
```

---

## 👥 Kontribusi & Lisensi
Proyek ini bersifat open-source di bawah lisensi **MIT License**. Jika Anda menggunakan model ini untuk penelitian akademis Anda, harap berikan atribusi ke repositori ini.
