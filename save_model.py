"""
save_model.py — Jalankan script ini di Google Colab SETELAH training selesai.

Tambahkan cell baru di notebook kamu dan paste kode ini,
lalu jalankan untuk menyimpan model ke Google Drive.
"""

import pickle
import os

# ─── Pastikan variabel ini sudah ada dari training sebelumnya ───
# knn    = grid_search.best_estimator_  (dari cell Training)
# scaler = MinMaxScaler yang sudah fit   (dari cell Split Data)

SAVE_DIR = '/content/drive/MyDrive/fishcheck_model'
os.makedirs(SAVE_DIR, exist_ok=True)

# Simpan KNN model
with open(os.path.join(SAVE_DIR, 'knn_model.pkl'), 'wb') as f:
    pickle.dump(knn, f)
print('✓ knn_model.pkl tersimpan')

# Simpan scaler
with open(os.path.join(SAVE_DIR, 'scaler.pkl'), 'wb') as f:
    pickle.dump(scaler, f)
print('✓ scaler.pkl tersimpan')

print(f'\nFile tersimpan di: {SAVE_DIR}')
print('Unduh kedua file ke folder  fishcheck/model/  di MacBook kamu.')
