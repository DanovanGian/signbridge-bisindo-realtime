<div align="center">

# 🤟 SignBridge BISINDO

**Pengenalan Bahasa Isyarat Indonesia (BISINDO) real-time di browser**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Hand%20Landmarks-0097A7)
![scikit-learn](https://img.shields.io/badge/scikit--learn-SVM-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-API-000000?logo=flask&logoColor=white)

Peragakan huruf BISINDO di depan kamera, tahan 1 detik, dan huruf otomatis tersusun menjadi kata dan kalimat.

</div>

![Demo SignBridge](docs/demo.png)

---

## ✨ Fitur

- **Deteksi tangan real-time** dengan MediaPipe (21 titik landmark per tangan, hingga 2 tangan)
- **Klasifikasi huruf A-Z** dengan SVM (akurasi uji 0,91)
- **Penyusun kata**: tahan satu huruf selama 1 detik untuk memasukkannya ke kalimat
- **Kontrol lengkap**: Spasi, Hapus, Bersihkan, Ucapkan (suara), Salin
- **Spasi otomatis** saat tangan hilang 2,5 detik (bisa dimatikan)
- **Rangkuman kata**: daftar semua kata yang pernah dibentuk beserta jumlahnya, tersimpan di browser, bisa diunduh `.txt`
- **Privasi terjaga**: video diproses di browser, hanya koordinat landmark yang dikirim ke server

## 🧠 Cara kerja

Kamera ──► Browser (MediaPipe JS: deteksi 21 landmark/tangan)
              │ kirim koordinat (bukan video)
              ▼
        Flask /predict ──► normalisasi (84 fitur) ──► SVM ──► huruf + keyakinan
              │
              ▼
        Browser: tahan 1 detik ──► susun kata ──► kalimat + rangkuman


**Normalisasi fitur:** koordinat dikurangi titik pergelangan tangan, lalu dibagi nilai absolut maksimum, sehingga hasilnya tidak bergantung pada posisi dan ukuran tangan di frame. Dua tangan diurutkan dari kiri ke kanan, lalu digabung menjadi vektor 84 angka (diisi 0 bila hanya satu tangan).

## 🚀 Menjalankan

Prasyarat: **Python 3.11**, Git, webcam, dan koneksi internet (pustaka dan model MediaPipe dimuat dari CDN saat halaman dibuka).

**Mac / Linux**
```bash
git clone https://github.com/DanovanGian/signbridge-bisindo-realtime.git
cd signbridge-bisindo-realtime
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/app.py
```

**Windows**
```bash
git clone https://github.com/DanovanGian/signbridge-bisindo-realtime.git
cd signbridge-bisindo-realtime
py -3.11 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src/app.py
```

Buka **http://127.0.0.1:8000** dan izinkan akses kamera.

> Instalasi hanya sekali. Berikutnya cukup aktifkan venv lalu `python src/app.py`.
> Jangan mengubah versi paket di `requirements.txt`, karena model disimpan dengan scikit-learn 1.9.1.

## 🎮 Cara memakai

1. Peragakan satu huruf BISINDO di depan kamera.
2. Tahan sampai bar hijau penuh (1 detik), lalu huruf masuk ke kalimat.
3. Untuk huruf ganda, turunkan tangan sebentar lalu ulangi.
4. Tekan **Spasi** untuk menyelesaikan kata (tombol atau keyboard). Kata masuk ke Rangkuman.
5. Gunakan **Hapus**, **Ucapkan**, **Salin**, atau **Unduh .txt** sesuai kebutuhan.

## 📊 Hasil

Data uji: kondisi foto *body dot* (91 gambar, latar dan pakaian berbeda dari data latih).

| Model | Akurasi (tanpa augmentasi) | Akurasi (+ augmentasi) | F1 makro (+ augmentasi) |
|---|---|---|---|
| Random Forest | 0,802 | 0,868 | 0,805 |
| **SVM** | 0,802 | **0,912** | **0,851** |
| MLP | 0,747 | 0,912 | 0,848 |

- **Augmentasi landmark** (rotasi ±15°, skala 0,9-1,1, noise) dikenakan hanya pada data latih; 203 sampel menjadi 6.293.
- **Model terpilih:** SVM (kernel RBF, C=10) dengan standardisasi fitur.
- **20 dari 25 huruf** memiliki F1 ≥ 0,89.
- **Catatan jujur:** 4 gambar uji huruf Z gagal terdeteksi tangannya sehingga tidak ikut dinilai. Bila gambar yang gagal terdeteksi dihitung sebagai salah, akurasi efektif sekitar **0,80**.

## ⚠️ Keterbatasan

- Data kecil: **312 gambar** (12 per huruf), 18 di antaranya gagal terdeteksi tangannya
- Huruf **A sering tertukar dengan C**, dan **T dengan X**
- Variasi orang, latar, dan pencahayaan terbatas
- Hanya huruf statis A-Z, belum mengenali kata atau gerakan
- Selisih SVM dan MLP belum bisa dianggap berbeda karena data uji hanya 91 gambar
- Alat bantu belajar dan demonstrasi, **bukan pengganti juru bahasa isyarat**

## 🗂️ Struktur proyek

signbridge-bisindo-realtime/
├── src/
│ ├── extract_landmarks.py # gambar -> 84 fitur landmark (CSV)
│ ├── train_models.py # bandingkan Random Forest, SVM, MLP
│ ├── train_aug.py # eksperimen augmentasi landmark
│ ├── analyze.py # analisis kesalahan + confusion matrix
│ ├── check_dataset.py # cek jumlah gambar per huruf
│ ├── test_hand.py # uji webcam + MediaPipe (OpenCV)
│ ├── realtime.py # demo real-time versi OpenCV
│ └── app.py # server Flask (/predict) + penyaji web
├── web/
│ ├── index.html # antarmuka
│ └── app.js # MediaPipe JS, penyusun kata, rangkuman
├── data/landmarks/kaggle.csv # fitur landmark hasil ekstraksi
├── models/ # model terlatih + hasil eksperimen
├── docs/ # tangkapan layar
└── requirements.txt


## 🔁 Melatih ulang (opsional)

Dataset gambar tidak disertakan di repo. Unduh **"Bahasa Isyarat Indonesia (BISINDO) Alphabets"** dari Kaggle dan letakkan di `data/raw/kaggle/Citra BISINDO/` (satu folder per huruf).

```bash
python src/check_dataset.py "data/raw/kaggle/Citra BISINDO"
python src/extract_landmarks.py
python src/train_models.py
python src/train_aug.py
python src/analyze.py
```

Untuk mengganti model, ubah nama berkas pada `src/app.py` (`models/best_model_aug.joblib`).

## 🔒 Etika dan privasi

- Video **tidak pernah dikirim ke server**; hanya koordinat landmark yang diproses, dan tidak ada gambar yang disimpan.
- Rangkuman kata hanya tersimpan di browser pengguna (`localStorage`) dan dapat direset kapan saja.
- Dirancang untuk **inklusivitas dan aksesibilitas**, sejalan dengan SE Menkominfo No. 9 Tahun 2023 tentang Etika Kecerdasan Artifisial.
- Sistem bisa salah, terutama pada huruf yang bentuk tangannya mirip, sehingga hasilnya tidak boleh dijadikan satu-satunya dasar komunikasi penting.

## 🛣️ Rencana pengembangan

- [ ] Menambah dataset (orang, latar, dan pencahayaan lebih beragam) dan evaluasi pada orang baru
- [ ] Pengenalan kata dengan LSTM pada urutan landmark
- [ ] Perbaikan huruf A/C dan T/X (fitur 3D atau fitur jarak antar-titik)
- [ ] Deploy ke Hugging Face Spaces

## 🙏 Referensi

- Dataset: *Bahasa Isyarat Indonesia (BISINDO) Alphabets* (Kaggle). Periksa lisensi pada halaman dataset.
- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- Kemendikbudristek (2024). *Panduan Penggunaan Generative Artificial Intelligence pada Pembelajaran di Perguruan Tinggi.*
- Kemenkominfo (2023). *Surat Edaran Menteri Nomor 9 Tahun 2023 tentang Etika Kecerdasan Artifisial.*

## 👤 Penulis

**Gian Danovan** ([@DanovanGian](https://github.com/DanovanGian)): proyek mata kuliah Kecerdasan Buatan.
