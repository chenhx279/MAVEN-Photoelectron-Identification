# -*- coding: utf-8 -*-
"""Fit the final MLP with the best hyper-parameters and report test metrics.

By default the final model is refit on train+val (val was only used to pick
hyper-parameters); a train-only reference fit is evaluated too so the number
stays comparable with other models trained on the train split alone.

Run:  python mlp/train.py
"""
import argparse
import json
import os
import platform
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

import joblib
import numpy as np
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

with open(os.path.join(HERE, "config.json"), encoding="utf-8") as fh:
    CFG = json.load(fh)
with open(os.path.join(RESULTS, "best_params.json"), encoding="utf-8") as fh:
    BEST = json.load(fh)

d = np.load(os.path.join(HERE, CFG["data"]))
Xtr, ytr = d["X_train"], d["y_train"]
Xva, yva = d["X_val"], d["y_val"]
Xte, yte = d["X_test"], d["y_test"]


def build():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=tuple(BEST["hidden_layer_sizes"]),
                      alpha=BEST["alpha"],
                      learning_rate_init=BEST["learning_rate_init"],
                      random_state=BEST["seed"],
                      **CFG["fixed_params"]),
    )


def evaluate(clf, X, y):
    p = clf.predict(X)
    proba = clf.predict_proba(X)[:, 1]
    cm = confusion_matrix(y, p).tolist()
    return {
        "accuracy": round(float(accuracy_score(y, p)), 4),
        "macro_f1": round(float(f1_score(y, p, average="macro")), 4),
        "photoelectron_precision": round(float(precision_score(y, p)), 4),
        "photoelectron_recall": round(float(recall_score(y, p)), 4),
        "photoelectron_f1": round(float(f1_score(y, p)), 4),
        "confusion_matrix": cm,
        "n": int(len(y)),
    }, p, proba


parser = argparse.ArgumentParser()
parser.add_argument("--train-on", choices=["train+val", "train"], default="train+val")
args = parser.parse_args()

if args.train_on == "train+val":
    Xfit = np.vstack([Xtr, Xva])
    yfit = np.concatenate([ytr, yva])
else:
    Xfit, yfit = Xtr, ytr

t0 = time.time()
model = build()
model.fit(Xfit, yfit)
fit_s = time.time() - t0
test_metrics, pred, proba = evaluate(model, Xte, yte)

reference = {}
if args.train_on == "train+val":
    ref = build()
    ref.fit(Xtr, ytr)
    reference = {"trained_on": "train", "n_train": int(len(ytr)),
                 "test": evaluate(ref, Xte, yte)[0]}

metrics = {
    "model": "MLPClassifier",
    "params": {
        "hidden_layer_sizes": BEST["hidden_layer_sizes"],
        "alpha": BEST["alpha"],
        "learning_rate_init": BEST["learning_rate_init"],
        "fixed_params": CFG["fixed_params"],
        "seed": BEST["seed"],
    },
    "selection": {
        "criterion": "highest val Macro-F1 on a train-only fit",
        "val_macro_f1": BEST["val_macro_f1"],
        "val_accuracy": BEST["val_accuracy"],
    },
    "trained_on": args.train_on,
    "n_train": int(len(yfit)),
    "n_test": int(len(yte)),
    "fit_seconds": round(fit_s, 1),
    "test": test_metrics,
    "reference_train_only": reference if reference else None,
    "environment": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "platform": platform.platform(),
    },
}

with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as fh:
    json.dump(metrics, fh, ensure_ascii=False, indent=2)

with open(os.path.join(RESULTS, "confusion_matrix.csv"), "w", encoding="utf-8", newline="") as fh:
    fh.write("true\\pred,0,1\n")
    for i, row in enumerate(test_metrics["confusion_matrix"]):
        fh.write(f"{i},{row[0]},{row[1]}\n")

test_index = d["source_index_test"]
with open(os.path.join(RESULTS, "test_predictions.csv"), "w", encoding="utf-8", newline="") as fh:
    fh.write("row,source_index,y_true,y_pred,score_photoelectron\n")
    for i in range(len(yte)):
        fh.write(f"{i},{int(test_index[i])},{int(yte[i])},{int(pred[i])},{proba[i]:.6f}\n")

joblib.dump(model, os.path.join(RESULTS, "mlp_model.joblib"))

print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
print("trained_on:", args.train_on, "| fit %.1fs" % fit_s)
if reference:
    print("reference (train-only) test:", reference["test"]["macro_f1"])
print("saved model ->", os.path.join(RESULTS, "mlp_model.joblib"))
