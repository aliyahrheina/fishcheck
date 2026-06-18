"""
FishCheck — Backend Flask
Menggabungkan model YOLO + KNN untuk klasifikasi kesegaran ikan tongkol.
"""

from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
import cv2
import numpy as np
import pickle
import os
import base64
from io import BytesIO
from PIL import Image

app = Flask(__name__)
CORS(app)

# ─── Load Model ───────────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')
KNN_PATH    = os.path.join(MODEL_DIR, 'knn_model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
YOLO_PATH   = os.path.join(MODEL_DIR, 'fish_eye_yolo.pt')

knn_model   = None
scaler      = None
yolo_model  = None
CATEGORIES  = ['ikan_tidaksegar', 'ikan_segar']

def load_models():
    global knn_model, scaler, yolo_model
    print("Memuat model...")

    if os.path.exists(KNN_PATH):
        with open(KNN_PATH, 'rb') as f:
            knn_model = pickle.load(f)
        print("✓ KNN model dimuat")
    else:
        print("✗ knn_model.pkl tidak ditemukan di folder model/")

    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        print("✓ Scaler dimuat")
    else:
        print("✗ scaler.pkl tidak ditemukan di folder model/")

    if os.path.exists(YOLO_PATH):
        try:
            from ultralytics import YOLO
	    import torch
            torch.serialization.add_safe_globals(['ultralytics.nn.tasks.DetectionModel'])
	    yolo_model = YOLO(YOLO_PATH)
            print("✓ YOLO model dimuat")
        except ImportError:
            print("✗ ultralytics belum terinstall. Jalankan: pip install ultralytics")
    else:
        print("⚠ fish_eye_yolo.pt tidak ditemukan — menggunakan crop default (center)")

load_models()

# ─── Helper Functions ─────────────────────────────────────────────────────────

def crop_mata_yolo(image):
    """Crop area mata ikan menggunakan YOLO. Fallback ke crop tengah jika YOLO tidak ada."""
    h, w = image.shape[:2]
    if yolo_model is not None:
        boxes = yolo_model.predict(image, conf=0.25, verbose=False)[0].boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy().astype(int)
            best = xyxy[np.argmax([(x2-x1)*(y2-y1) for x1,y1,x2,y2 in xyxy])]
            x1, y1, x2, y2 = best
            px, py = int((x2-x1)*0.1), int((y2-y1)*0.1)
            x1, y1 = max(0, x1-px), max(0, y1-py)
            x2, y2 = min(w, x2+px), min(h, y2+py)
            return image[y1:y2, x1:x2], (x1, y1, x2, y2)
    # Fallback crop
    cx1, cy1 = int(w*0.3), int(h*0.2)
    cx2, cy2 = int(w*0.7), int(h*0.5)
    return image[cy1:cy2, cx1:cx2], (cx1, cy1, cx2, cy2)


def extract_features(image):
    """Ekstrak 32 fitur: 30 statistik warna (RGB+HSV) + sharpness + contrast."""
    rgb  = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    hsv  = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    features = []
    for ch in [rgb[:,:,0], rgb[:,:,1], rgb[:,:,2],
               hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]]:
        features.extend([
            np.mean(ch), np.std(ch), np.median(ch),
            np.percentile(ch, 90), np.percentile(ch, 10)
        ])
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    contrast  = np.std(gray.astype(float))
    features.append(sharpness)
    features.append(contrast)
    return features


def decode_base64_image(b64_string):
    """Decode base64 string menjadi OpenCV image (BGR)."""
    if ',' in b64_string:
        b64_string = b64_string.split(',')[1]
    img_bytes = base64.b64decode(b64_string)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    return image


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Endpoint prediksi.
    Menerima: JSON { "image": "<base64_string>" }
    Mengembalikan: JSON hasil prediksi
    """
    if knn_model is None or scaler is None:
        return jsonify({
            'success': False,
            'error': 'Model belum dimuat. Pastikan knn_model.pkl dan scaler.pkl ada di folder model/'
        }), 500

    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'success': False, 'error': 'Tidak ada gambar yang dikirim'}), 400

    try:
        # Decode gambar
        image = decode_base64_image(data['image'])
        if image is None:
            return jsonify({'success': False, 'error': 'Gagal membaca gambar'}), 400

        # Resize
        image = cv2.resize(image, (200, 200))

        # Crop mata dengan YOLO
        roi, bbox = crop_mata_yolo(image)

        # Ekstraksi fitur (crop + full = 64 fitur)
        features = extract_features(roi) + extract_features(image)
        features_scaled = scaler.transform(np.array(features).reshape(1, -1))

        # Prediksi
        pred  = knn_model.predict(features_scaled)[0]
        proba = knn_model.predict_proba(features_scaled)[0]

        label     = CATEGORIES[pred]
        is_fresh  = pred == 1
        confidence = float(proba[pred] * 100)

        return jsonify({
            'success'   : True,
            'label'     : label,
            'is_fresh'  : is_fresh,
            'status'    : 'SEGAR' if is_fresh else 'TIDAK SEGAR',
            'confidence': round(confidence, 1),
            'bbox'      : bbox,
            'probabilities': {
                'segar'      : round(float(proba[1]) * 100, 1),
                'tidak_segar': round(float(proba[0]) * 100, 1),
            }
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/status', methods=['GET'])
def status():
    """Cek apakah model sudah dimuat."""
    return jsonify({
        'knn_loaded'  : knn_model is not None,
        'scaler_loaded': scaler is not None,
        'yolo_loaded' : yolo_model is not None,
    })


if __name__ == '__main__':
    print("\n" + "="*50)
    print("  FishCheck — Backend Flask")
    print("  Buka browser: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
