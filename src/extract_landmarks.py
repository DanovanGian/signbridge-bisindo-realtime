import os
import sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

root = sys.argv[1] if len(sys.argv) > 1 else "data/raw/kaggle/Citra BISINDO"
out_csv = sys.argv[2] if len(sys.argv) > 2 else "data/landmarks/kaggle.csv"
exts = (".jpg", ".jpeg", ".png")

mp_hands = mp.solutions.hands


def to_features(result):
    hands = []
    for hl in result.multi_hand_landmarks:
        hands.append(np.array([[p.x, p.y] for p in hl.landmark]))
    # urutkan tangan dari kiri ke kanan pada gambar agar urutan konsisten
    hands.sort(key=lambda h: h[0][0])
    pts = np.concatenate(hands, axis=0)          # (21 atau 42, 2)
    origin = hands[0][0]                          # pergelangan tangan pertama
    pts = pts - origin
    scale = np.abs(pts).max()
    if scale > 0:
        pts = pts / scale
    feat = np.zeros(84)
    feat[: pts.size] = pts.flatten()
    return feat, len(hands)


rows, failed = [], {}
with mp_hands.Hands(static_image_mode=True, max_num_hands=2,
                    min_detection_confidence=0.3) as hands:
    for label in sorted(os.listdir(root)):
        folder = os.path.join(root, label)
        if not os.path.isdir(folder):
            continue
        for fname in sorted(os.listdir(folder)):
            if not fname.lower().endswith(exts):
                continue
            img = cv2.imread(os.path.join(folder, fname))
            if img is None:
                continue
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not res.multi_hand_landmarks:
                failed[label] = failed.get(label, 0) + 1
                continue
            feat, n = to_features(res)
            rows.append([label, fname, n] + feat.tolist())

cols = ["label", "file", "n_hands"] + [f"f{i}" for i in range(84)]
os.makedirs(os.path.dirname(out_csv), exist_ok=True)
pd.DataFrame(rows, columns=cols).to_csv(out_csv, index=False)

print("Berhasil:", len(rows), "| Gagal:", sum(failed.values()))
print("Gagal per huruf:", failed)
print("Disimpan ke", out_csv)
