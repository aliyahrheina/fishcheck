# 🐟 FishCheck — Panduan Setup di MacBook

## Struktur Folder

```
fishcheck/
├── app.py               ← Backend Flask (server utama)
├── requirements.txt     ← Library Python yang dibutuhkan
├── save_model.py        ← Script untuk ekspor model dari Google Colab
├── templates/
│   └── index.html       ← Tampilan website (UI)
└── model/               ← Letakkan file model di sini
    ├── knn_model.pkl    ← Model KNN (dari Google Colab)
    ├── scaler.pkl       ← Scaler MinMaxScaler (dari Google Colab)
    └── fish_eye_yolo.pt ← Model YOLO deteksi mata ikan
```

---

## Langkah 1 — Simpan Model dari Google Colab

Buka notebook Google Colab kamu, tambahkan **cell baru di paling bawah** dan paste kode dari file `save_model.py`:

```python
import pickle, os
SAVE_DIR = '/content/drive/MyDrive/fishcheck_model'
os.makedirs(SAVE_DIR, exist_ok=True)

with open(os.path.join(SAVE_DIR, 'knn_model.pkl'), 'wb') as f:
    pickle.dump(knn, f)

with open(os.path.join(SAVE_DIR, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)

print('Model tersimpan!')
```

Lalu unduh `knn_model.pkl` dan `scaler.pkl` dari Google Drive ke folder `fishcheck/model/`.
Salin juga file `fish_eye_yolo.pt` ke folder `fishcheck/model/`.

---

## Langkah 2 — Install Python & Library

Buka **Terminal** di MacBook, lalu jalankan:

```bash
# Pindah ke folder fishcheck
cd /path/ke/folder/fishcheck

# Install semua library
pip install -r requirements.txt
```

---

## Langkah 3 — Jalankan Server

```bash
python app.py
```

Jika berhasil, akan muncul:
```
==================================================
  FishCheck — Backend Flask
  Buka browser: http://localhost:5000
==================================================
```

---

## Langkah 4 — Buka Website

Buka browser (Chrome/Safari) dan ketik:
```
http://localhost:5000
```

Website FishCheck siap digunakan! ✅

---

## Catatan Penting

- Kamera di MacBook akan menggunakan **webcam bawaan** (kamera depan)
- Untuk pengujian dengan foto ikan, gunakan tombol **Upload Gambar**
- Jika YOLO tidak dimuat, sistem tetap berjalan dengan **crop default** (area tengah gambar)
- Status koneksi model terlihat di halaman beranda (indikator hijau/merah)

---

## Troubleshooting

| Masalah | Solusi |
|---------|--------|
| `ModuleNotFoundError` | Jalankan `pip install -r requirements.txt` |
| Model tidak ditemukan | Pastikan file `.pkl` ada di folder `model/` |
| Kamera tidak bisa diakses | Buka System Preferences → Security → Camera → izinkan browser |
| Port 5000 sudah dipakai | Ganti `port=5000` di `app.py` menjadi `port=5001` |
