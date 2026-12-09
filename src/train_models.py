import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)

df = pd.read_csv("data/landmarks/kaggle.csv")
df["cond"] = df["file"].str.split(" \\(").str[0]
feat = [f"f{i}" for i in range(84)]

train = df[df["cond"] != "body dot"]
test = df[df["cond"] == "body dot"]
Xtr, ytr = train[feat].values, train["label"].values
Xte, yte = test[feat].values, test["label"].values
print("Train:", len(train), "| Test:", len(test), "| Kondisi:", df["cond"].unique())

models = {
    "RandomForest": RandomForestClassifier(n_estimators=300, random_state=42),
    "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale")),
    "MLP": make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42)),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows, best_name, best_f1, best_model = [], None, -1, None

for name, m in models.items():
    cv = cross_val_score(m, df[feat].values, df["label"].values, cv=skf).mean()
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    acc = accuracy_score(yte, pred)
    p, r, f1, _ = precision_recall_fscore_support(
        yte, pred, average="macro", zero_division=0)
    rows.append([name, cv, acc, p, r, f1])
    if f1 > best_f1:
        best_name, best_f1, best_model, best_pred = name, f1, m, pred

res = pd.DataFrame(rows, columns=["model", "cv5_acc", "test_acc",
                                  "precision", "recall", "f1"]).round(3)
print(res.to_string(index=False))

os.makedirs("models", exist_ok=True)
res.to_csv("models/hasil_perbandingan.csv", index=False)

labels = sorted(df["label"].unique())
cm = confusion_matrix(yte, best_pred, labels=labels)
plt.figure(figsize=(11, 9))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.title(f"Confusion Matrix - {best_name} (data uji: body dot)")
plt.xlabel("Prediksi"); plt.ylabel("Aktual")
plt.tight_layout()
plt.savefig("models/confusion_matrix.png", dpi=150)

# model final dilatih ulang pada semua data untuk demo
best_model.fit(df[feat].values, df["label"].values)
joblib.dump(best_model, "models/best_model.joblib")
print("Model terbaik:", best_name, "-> models/best_model.joblib")
