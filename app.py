"""
FishCheck — Backend Flask (Fitur HSV saja)
YOLO threshold: 60% | KNN threshold: 60%
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import cv2
import numpy as np
import pickle
import os
import base64

app = Flask(__name__)
CORS(app)

MODEL_DIR   = os.path.join(os.path.dirname(__file__), 'model')
KNN_PATH    = os.path.join(MODEL_DIR, 'knn_model.pkl')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')
YOLO_PATH   = os.path.join(MODEL_DIR, 'fish_eye_yolo.pt')

YOLO_CONF_THRESHOLD = 0.60
KNN_CONF_THRESHOLD  = 0.60

knn_model  = None
scaler     = None
yolo_model = None
CATEGORIES = ['ikan_tidaksegar', 'ikan_segar']

def load_models():
    global knn_model, scaler, yolo_model
    print("Memuat model...")

    if os.path.exists(KNN_PATH):
        with open(KNN_PATH, 'rb') as f:
            knn_model = pickle.load(f)
        print("✓ KNN model dimuat")
    else:
        print("✗ knn_model.pkl tidak ditemukan")

    if os.path.exists(SCALER_PATH):
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
        print("✓ Scaler dimuat")
    else:
        print("✗ scaler.pkl tidak ditemukan")

    if os.path.exists(YOLO_PATH):
        try:
            from ultralytics import YOLO
            import torch
            original_load = torch.load
            def patched_load(f, *args, **kwargs):
                kwargs['weights_only'] = False
                return original_load(f, *args, **kwargs)
            torch.load = patched_load
            yolo_model = YOLO(YOLO_PATH)
            torch.load = original_load
            print("✓ YOLO model dimuat")
        except Exception as e:
            print(f"✗ YOLO gagal dimuat: {e}")
    else:
        print("⚠ fish_eye_yolo.pt tidak ditemukan")

load_models()

def crop_mata_yolo(image):
    h, w = image.shape[:2]
    yolo_confidence = 0.0
    mata_terdeteksi = False

    if yolo_model is not None:
        results = yolo_model.predict(image, conf=0.25, verbose=False)[0]
        boxes = results.boxes
        if boxes is not None and len(boxes) > 0:
            confs = boxes.conf.cpu().numpy()
            xyxys = boxes.xyxy.cpu().numpy().astype(int)
            areas = [(x2-x1)*(y2-y1) for x1,y1,x2,y2 in xyxys]
            best_idx = int(np.argmax(areas))
            yolo_confidence = float(confs[best_idx])

            if yolo_confidence >= YOLO_CONF_THRESHOLD:
                x1, y1, x2, y2 = xyxys[best_idx]
                px, py = int((x2-x1)*0.1), int((y2-y1)*0.1)
                x1, y1 = max(0, x1-px), max(0, y1-py)
                x2, y2 = min(w, x2+px), min(h, y2+py)
                mata_terdeteksi = True
                return image[y1:y2, x1:x2], (x1, y1, x2, y2), mata_terdeteksi, yolo_confidence

    cx1, cy1 = int(w*0.3), int(h*0.2)
    cx2, cy2 = int(w*0.7), int(h*0.5)
    return image[cy1:cy2, cx1:cx2], (cx1, cy1, cx2, cy2), mata_terdeteksi, yolo_confidence


def extract_features(image):
    """Ekstraksi fitur HSV saja: 3 kanal x 5 statistik = 15 fitur, + sharpness + contrast = 17 fitur."""
    hsv  = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    features = []
    for ch in [hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]]:
        features.extend([np.mean(ch), np.std(ch), np.median(ch),
                         np.percentile(ch, 90), np.percentile(ch, 10)])
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    contrast  = np.std(gray.astype(float))
    features.append(sharpness)
    features.append(contrast)
    return features


def decode_base64_image(b64_string):
    if ',' in b64_string:
        b64_string = b64_string.split(',')[1]
    img_bytes = base64.b64decode(b64_string)
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(img_array, cv2.IMREAD_COLOR)


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def predict():
    if knn_model is None or scaler is None:
        return jsonify({'success': False, 'error': 'Model belum dimuat'}), 500

    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({'success': False, 'error': 'Tidak ada gambar'}), 400

    try:
        image = decode_base64_image(data['image'])
        if image is None:
            return jsonify({'success': False, 'error': 'Gagal membaca gambar'}), 400

        image = cv2.resize(image, (200, 200))
        roi, bbox, mata_terdeteksi, yolo_conf = crop_mata_yolo(image)

        if not mata_terdeteksi:
            return jsonify({
                'success'        : True,
                'warning'        : True,
                'warning_type'   : 'yolo',
                'yolo_confidence': round(yolo_conf * 100, 1),
                'message'        : f'Mata ikan tidak terdeteksi dengan jelas (confidence YOLO: {yolo_conf*100:.1f}% < 60%). Pastikan gambar ikan jelas dan area mata terlihat.',
            })

        # Ekstraksi fitur HSV saja (ROI + full = 34 fitur)
        features = extract_features(roi) + extract_features(image)
        features_scaled = scaler.transform(np.array(features).reshape(1, -1))

        pred  = int(knn_model.predict(features_scaled)[0])
        proba = knn_model.predict_proba(features_scaled)[0]

        label      = CATEGORIES[pred]
        is_fresh   = pred == 1
        confidence = float(proba[pred] * 100)

        if confidence < KNN_CONF_THRESHOLD * 100:
            return jsonify({
                'success'        : True,
                'warning'        : True,
                'warning_type'   : 'knn',
                'confidence'     : round(confidence, 1),
                'yolo_confidence': round(yolo_conf * 100, 1),
                'message'        : f'Hasil klasifikasi tidak meyakinkan (confidence: {confidence:.1f}% < 60%). Coba foto ulang dengan pencahayaan lebih baik.',
            })

        return jsonify({
            'success'        : True,
            'warning'        : False,
            'label'          : label,
            'is_fresh'       : is_fresh,
            'status'         : 'SEGAR' if is_fresh else 'TIDAK SEGAR',
            'confidence'     : round(confidence, 1),
            'yolo_confidence': round(yolo_conf * 100, 1),
            'mata_terdeteksi': mata_terdeteksi,
            'bbox'           : [int(x) for x in bbox],
            'probabilities'  : {
                'segar'      : round(float(proba[1]) * 100, 1),
                'tidak_segar': round(float(proba[0]) * 100, 1),
            }
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/status', methods=['GET'])
def status():
    return jsonify({
        'knn_loaded'   : knn_model is not None,
        'scaler_loaded': scaler is not None,
        'yolo_loaded'  : yolo_model is not None,
    })


if __name__ == '__main__':
    print("\n" + "="*50)
    print("  FishCheck — Backend Flask (Fitur HSV)")
    print("  Buka browser: http://localhost:5000")
    print("="*50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
