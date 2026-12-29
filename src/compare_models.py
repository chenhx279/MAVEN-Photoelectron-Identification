# -*- coding: utf-8 -*-
"""Compare extra model families on the fixed 70/15/15 dataset (single thread)."""
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["LOKY_MAX_CPU_COUNT"] = "2"

import csv
import time

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, recall_score, precision_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs", "metrics")
os.makedirs(OUT, exist_ok=True)

d = np.load(os.path.join(ROOT, "dataset", "swea26_seed42.npz"))
Xtr, ytr = d["X_train"], d["y_train"]
Xva, yva = d["X_val"], d["y_val"]
Xte, yte = d["X_test"], d["y_test"]

models = {
    "LogisticRegression C=1": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        LogisticRegression(C=1, max_iter=2000)),
    "RandomForest 500": make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=500, n_jobs=1, random_state=42)),
    "ExtraTrees 500": make_pipeline(
        SimpleImputer(strategy="median"),
        ExtraTreesClassifier(n_estimators=500, n_jobs=1, random_state=42)),
    "HGB lr=0.1 leaf=15": make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=15,
                                       random_state=42)),
    "MLP 128-64": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), early_stopping=True,
                      max_iter=300, random_state=42)),
    "kNN k=25": make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        KNeighborsClassifier(n_neighbors=25, weights="distance", n_jobs=1)),
}

rows = []
for name, clf in models.items():
    t0 = time.time()
    clf.fit(Xtr, ytr)
    fit_s = time.time() - t0
    pv, pt = clf.predict(Xva), clf.predict(Xte)
    rows.append({
        "model": name,
        "val_macro_f1": round(f1_score(yva, pv, average="macro"), 4),
        "test_macro_f1": round(f1_score(yte, pt, average="macro"), 4),
        "test_recall_photo": round(recall_score(yte, pt), 4),
        "test_precision_photo": round(precision_score(yte, pt), 4),
        "fit_seconds": round(fit_s, 1),
    })
    print(rows[-1])

path = os.path.join(OUT, "extra_models.csv")
with open(path, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
print("saved", path)
