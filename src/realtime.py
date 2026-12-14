import cv2
import joblib
import numpy as np
import mediapipe as mp
from collections import deque, Counter

model = joblib.load("models/best_model_aug.joblib")
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

history = deque(maxlen=7)
THRESH = 0.35


def to_features(result):
    hands = []
    for hl in result.multi_hand_landmarks:
        hands.append(np.array([[p.x, p.y] for p in hl.landmark]))
    hands = hands[:2]
    hands.sort(key=lambda h: h[0][0])
    pts = np.concatenate(hands, axis=0)
    pts = pts - hands[0][0]
    scale = np.abs(pts).max()
    if scale > 0:
        pts = pts / scale
    feat = np.zeros(84)
    feat[: pts.size] = pts.flatten()
    return feat.reshape(1, -1)


cap = cv2.VideoCapture(0)
with mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.5,
                    min_tracking_confidence=0.5) as hands:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        text = "-"
        if res.multi_hand_landmarks:
            for hl in res.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
            proba = model.predict_proba(to_features(res))[0]
            i = proba.argmax()
            if proba[i] >= THRESH:
                history.append(model.classes_[i])
            if history:
                text = Counter(history).most_common(1)[0][0]
                text = f"{text} ({proba[i]:.2f})"
        else:
            history.clear()

        frame = cv2.flip(frame, 1)
        cv2.putText(frame, f"Huruf: {text}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 3)
        cv2.imshow("SignBridge BISINDO", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
cap.release()
cv2.destroyAllWindows()
