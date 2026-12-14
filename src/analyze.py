import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix

rng = np.random.default_rng(42)
root = "data/raw/kaggle/Citra BISINDO"
feat = [f"f{i}" for i in range(84)]
df = pd.read_csv("data/landmarks/kaggle.csv")
df["cond"] = df["file"].str.split(" \\(").str[0]

# 1. gambar yang tangannya tidak terdeteksi
ok = set(zip(df["label"], df["file"]))
gagal = []
for lab in sorted(os.listdir(root)):
    d = os.path.join(root, lab)
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")) and (lab, f) not in ok:
                gagal.append((lab, f))
print(f"== Gagal terdeteksi: {len(gagal)} gambar ==")
print(Counter(l for l, _ in gagal))
print(Counter(f.split(" (")[0] for _, f in gagal))
print("Sebaran n_hands berhasil:", df["n_hands"].value_counts().to_dict())


def augment(f, n):
    pts = f.reshape(42, 2).copy()
    real = 21 * n
    p = pts[:real]
    a = np.deg2rad(rng.uniform(-15, 15))
    c, s = np.cos(a), np.sin(a)
    p = p @ np.array([[c, -s], [s, c]]).T * rng.uniform(0.9, 1.1)
    p = p + rng.normal(0, 0.02, p.shape)
    p[0] = pts[0]
    out = np.zeros((42, 2)); out[:real] = p
    return out.flatten()


train, test = df[df["cond"] != "body dot"], df[df["cond"] == "body dot"]
X, y = [], []
for _, r in train.iterrows():
    f = r[feat].values.astype(float)
    X.append(f); y.append(r["label"])
    for _ in range(30):
        X.append(augment(f, int(r["n_hands"]))); y.append(r["label"])

m = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))
m.fit(np.array(X), np.array(y))
pred = m.predict(test[feat].values)

print("\n== Laporan per huruf (uji) ==")
print(classification_report(test["label"], pred, zero_division=0))

print("== Pasangan huruf yang tertukar ==")
for (a, p), n in Counter((a, p) for a, p in zip(test["label"], pred) if a != p).most_common(10):
    print(f"{a} -> {p}: {n}x")

# akurasi berdasarkan jumlah tangan
test = test.assign(benar=(test["label"].values == pred))
print("\n== Akurasi per jumlah tangan ==")
print(test.groupby("n_hands")["benar"].agg(["mean", "count"]).round(3))

labels = sorted(df["label"].unique())
plt.figure(figsize=(11, 9))
sns.heatmap(confusion_matrix(test["label"], pred, labels=labels), annot=True,
            fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
plt.title("Confusion Matrix - SVM + augmentasi (uji: body dot)")
plt.xlabel("Prediksi"); plt.ylabel("Aktual"); plt.tight_layout()
plt.savefig("models/confusion_matrix_svm_aug.png", dpi=150)
print("Disimpan: models/confusion_matrix_svm_aug.png")
