# SignBridge BISINDO

Pengenalan huruf Bahasa Isyarat Indonesia (BISINDO) real-time di browser. Tangan dideteksi dengan MediaPipe (landmark 21 titik), lalu diklasifikasikan dengan SVM menjadi huruf A-Z. Huruf yang ditahan 1 detik disusun menjadi kata dan kalimat.

## Menjalankan
Butuh Python 3.11.

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/app.py
```
Buka http://127.0.0.1:8000 dan izinkan kamera.

## Alur
1. `src/extract_landmarks.py`: gambar -> 84 fitur landmark (maks. 2 tangan, dinormalisasi)
2. `src/train_models.py`: bandingkan Random Forest, SVM, MLP
3. `src/train_aug.py`: augmentasi landmark (rotasi, skala, noise)
4. `src/analyze.py`: analisis kesalahan
5. `src/app.py` + `web/`: aplikasi web (MediaPipe JS di browser, Flask untuk klasifikasi)

Dataset tidak disertakan di repo. Gunakan dataset "Bahasa Isyarat Indonesia (BISINDO) Alphabets" (Kaggle), taruh di `data/raw/kaggle/`.

## Hasil (data uji: kondisi "body dot", 91 gambar)
| Model | Akurasi (tanpa augmentasi) | Akurasi (augmentasi) | F1 makro (augmentasi) |
|---|---|---|---|
| Random Forest | 0,802 | 0,868 | 0,805 |
| SVM | 0,802 | **0,912** | **0,851** |
| MLP | 0,747 | 0,912 | 0,848 |

## Keterbatasan
- Data kecil: 312 gambar (12 per huruf), 18 gambar gagal terdeteksi tangannya
- Huruf A sering tertukar dengan C, dan T dengan X
- Variasi orang, latar, dan pencahayaan terbatas
- Alat bantu, bukan pengganti juru bahasa isyarat

## Etika
Video diproses di browser, hanya koordinat landmark yang dikirim ke server. Tidak ada gambar yang disimpan.
