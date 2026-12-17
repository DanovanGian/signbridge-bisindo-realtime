import joblib
import numpy as np
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__, static_folder="../web", static_url_path="")
model = joblib.load("models/best_model_aug.joblib")


def to_features(hands):
    hands = [np.array(h, dtype=float) for h in hands][:2]
    hands.sort(key=lambda h: h[0][0])
    pts = np.concatenate(hands, axis=0)
    pts = pts - hands[0][0]
    scale = np.abs(pts).max()
    if scale > 0:
        pts = pts / scale
    feat = np.zeros(84)
    feat[: pts.size] = pts.flatten()
    return feat.reshape(1, -1)


@app.post("/predict")
def predict():
    hands = request.get_json().get("hands", [])
    if not hands:
        return jsonify(label=None, confidence=0.0)
    proba = model.predict_proba(to_features(hands))[0]
    i = int(proba.argmax())
    return jsonify(label=str(model.classes_[i]), confidence=float(proba[i]))


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


if __name__ == "__main__":
    app.run(debug=True, port=8000)
