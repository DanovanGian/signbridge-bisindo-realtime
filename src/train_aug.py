import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

rng = np.random.default_rng(42)
N_AUG = 30
feat = [f"f{i}" for i in range(84)]

df = pd.read_csv("data/landmarks/kaggle.csv")
df["cond"] = df["file"].str.split(" \\(").str[0]
train = df[df["cond"] != "body dot"].reset_index(drop=True)
test = df[df["cond"] == "body dot"]


def augment(row_feat, n_hands):
    pts = row_feat.reshape(42, 2).copy()
    real = 21 * n_hands
    p = pts[:real]
    ang = np.deg2rad(rng.uniform(-15, 15))
    c, s = np.cos(ang), np.sin(ang)
    p = p @ np.array([[c, -s], [s, c]]).T
    p = p * rng.uniform(0.9, 1.1)
    p = p + rng.normal(0, 0.02, p.shape)
    p[0] = pts[0]  # pergelangan tangan tetap di titik asal
    out = np.zeros((42, 2))
    out[:real] = p
    return out.flatten()


X, y = [], []
for _, r in train.iterrows():
    f = r[feat].values.astype(float)
    X.append(f); y.append(r["label"])
    for _ in range(N_AUG):
        X.append(augment(f, int(r["n_hands"]))); y.append(r["label"])
X, y = np.array(X), np.array(y)
print("Latih sebelum:", len(train), "| sesudah augmentasi:", len(X), "| uji:", len(test))

models = {
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale", probability=True)),
    "MLP": make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42)),
}

rows, best = [], (-1, None, None)
for name, m in models.items():
    m.fit(X, y)
    pred = m.predict(test[feat].values)
    acc = accuracy_score(test["label"], pred)
    p, r, f1, _ = precision_recall_fscore_support(
        test["label"], pred, average="macro", zero_division=0)
    rows.append([name, acc, p, r, f1])
    if f1 > best[0]:
        best = (f1, name, m)

res = pd.DataFrame(rows, columns=["model", "test_acc", "precision", "recall", "f1"]).round(3)
print(res.to_string(index=False))
res.to_csv("models/hasil_augmentasi.csv", index=False)

# model final: latih ulang dengan SEMUA data (latih + uji) yang diaugmentasi
Xa, ya = list(X), list(y)
for _, r in test.iterrows():
    f = r[feat].values.astype(float)
    Xa.append(f); ya.append(r["label"])
    for _ in range(N_AUG):
        Xa.append(augment(f, int(r["n_hands"]))); ya.append(r["label"])
best[2].fit(np.array(Xa), np.array(ya))
joblib.dump(best[2], "models/best_model_aug.joblib")
print("Model terbaik:", best[1], "-> models/best_model_aug.joblib")
