# -*- coding: utf-8 -*-
"""Ensemble comparison: MLP + HGB + RBF-SVM on the fixed train/val/test split.

Protocol
  - base models are fit on X_train only
  - SVM (C, gamma) is chosen on X_val
  - ensemble weights / stacking meta-learner are chosen on X_val
  - X_test is evaluated once, for every method
  - the final model refits nothing on val (keeps the comparison honest)

Run:  python ensemble/run.py
"""
import itertools
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

d = np.load(os.path.join(ROOT, "dataset", "swea26_seed42.npz"))
Xtr, ytr = d["X_train"], d["y_train"]
Xva, yva = d["X_val"], d["y_val"]
Xte, yte = d["X_test"], d["y_test"]

with open(os.path.join(ROOT, "mlp", "results", "best_params.json"), encoding="utf-8") as fh:
    MLP_BEST = json.load(fh)


def make_mlp():
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        MLPClassifier(hidden_layer_sizes=tuple(MLP_BEST["hidden_layer_sizes"]),
                      alpha=MLP_BEST["alpha"],
                      learning_rate_init=MLP_BEST["learning_rate_init"],
                      random_state=MLP_BEST["seed"],
                      **MLP_BEST["fixed_params"]))


def make_hgb():
    return make_pipeline(
        SimpleImputer(strategy="median"),
        HistGradientBoostingClassifier(learning_rate=0.1, max_leaf_nodes=15,
                                       random_state=42))


def make_svm(C, gamma):
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(),
        SVC(C=C, gamma=gamma, probability=True, random_state=42))


def metrics(y, pred):
    return {
        "macro_f1": round(float(f1_score(y, pred, average="macro")), 4),
        "accuracy": round(float(accuracy_score(y, pred)), 4),
        "photoelectron_precision": round(float(precision_score(y, pred)), 4),
        "photoelectron_recall": round(float(recall_score(y, pred)), 4),
        "confusion_matrix": confusion_matrix(y, pred).tolist(),
    }


# ---------------- base models ----------------
def fit_base(name, clf):
    t0 = time.time()
    clf.fit(Xtr, ytr)
    return {"name": name, "clf": clf, "fit_seconds": round(time.time() - t0, 1),
            "val_pred": clf.predict(Xva), "val_proba": clf.predict_proba(Xva)[:, 1],
            "test_pred": clf.predict(Xte), "test_proba": clf.predict_proba(Xte)[:, 1]}


mlp = fit_base("MLP", make_mlp())
hgb = fit_base("HGB", make_hgb())

# small grid for the SVM, per the course slide: C in {1,10}, gamma in {scale, 0.1}
svm_grid = []
for C in (1, 10):
    for gamma in ("scale", 0.1):
        t0 = time.time()
        clf = make_svm(C, gamma)
        clf.fit(Xtr, ytr)
        pv = clf.predict(Xva)
        svm_grid.append({"C": C, "gamma": gamma,
                         "fit_seconds": round(time.time() - t0, 1),
                         "val_macro_f1": round(float(f1_score(yva, pv, average="macro")), 4),
                         "clf": clf})
svm_grid.sort(key=lambda r: -r["val_macro_f1"])
best_svm = svm_grid[0]
svm = {"name": "SVM", "clf": best_svm["clf"], "fit_seconds": best_svm["fit_seconds"],
       "val_pred": best_svm["clf"].predict(Xva),
       "val_proba": best_svm["clf"].predict_proba(Xva)[:, 1],
       "test_pred": best_svm["clf"].predict(Xte),
       "test_proba": best_svm["clf"].predict_proba(Xte)[:, 1]}

bases = {"MLP": mlp, "HGB": hgb, "SVM": svm}
P_val = np.column_stack([bases[k]["val_proba"] for k in bases])
P_test = np.column_stack([bases[k]["test_proba"] for k in bases])

methods = {}
for k in bases:
    methods[k] = {"val": metrics(yva, bases[k]["val_pred"]),
                  "test": metrics(yte, bases[k]["test_pred"]),
                  "fit_seconds": bases[k]["fit_seconds"]}

# ---------------- hard vote ----------------
hard = lambda P, t=0.5: (P >= t).astype(int)
hv_val = (np.column_stack([bases[k]["val_pred"] for k in bases]).sum(axis=1) >= 2).astype(int)
hv_test = (np.column_stack([bases[k]["test_pred"] for k in bases]).sum(axis=1) >= 2).astype(int)
methods["HardVote"] = {"val": metrics(yva, hv_val), "test": metrics(yte, hv_test),
                       "fit_seconds": 0.0}

# ---------------- soft vote, equal weights ----------------
sv_val = (P_val.mean(axis=1) >= 0.5).astype(int)
sv_test = (P_test.mean(axis=1) >= 0.5).astype(int)
methods["SoftVote(equal)"] = {"val": metrics(yva, sv_val), "test": metrics(yte, sv_test),
                              "fit_seconds": 0.0}

# ---------------- soft vote, weights tuned on val ----------------
grid = [0.0, 0.5, 1.0, 2.0]
best = (-1, None)
for w in itertools.product(grid, repeat=3):
    if sum(w) == 0:
        continue
    w = np.asarray(w, dtype=float) / sum(w)
    f = f1_score(yva, (P_val @ w >= 0.5).astype(int), average="macro")
    if f > best[0]:
        best = (f, w)
w_best = best[1]
sw_val = (P_val @ w_best >= 0.5).astype(int)
sw_test = (P_test @ w_best >= 0.5).astype(int)
methods["SoftVote(weighted)"] = {"val": metrics(yva, sw_val), "test": metrics(yte, sw_test),
                                 "fit_seconds": 0.0,
                                 "weights": dict(zip(bases, [float(x) for x in w_best])),
                                 "note": "weights selected on val -> val score is optimistic"}

# ---------------- stacking (LR meta on base probabilities) ----------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
meta = LogisticRegression(max_iter=1000)
meta_val = cross_val_predict(meta, P_val, yva, cv=skf, method="predict")
meta.fit(P_val, yva)
meta_test = meta.predict(P_test)
methods["Stacking(LR)"] = {"val": metrics(yva, meta_val), "test": metrics(yte, meta_test),
                           "fit_seconds": 0.0,
                           "coef": dict(zip(bases, [float(x) for x in meta.coef_[0]])),
                           "note": "meta trained on val; val score is 5-fold CV"}

# ---------------- diversity on test ----------------
base_pred = np.column_stack([bases[k]["test_pred"] for k in bases])
disagree = {}
for a, b in itertools.combinations(bases, 2):
    disagree[f"{a}-{b}"] = round(float((base_pred[:, list(bases).index(a)] !=
                                        base_pred[:, list(bases).index(b)]).mean()), 4)
all_wrong = int(((base_pred != yte[:, None]).all(axis=1)).sum())
any_correct = int(((base_pred == yte[:, None]).any(axis=1)).sum())

# ---------------- write results ----------------
rows = []
for name, m in methods.items():
    rows.append({
        "method": name,
        "val_macro_f1": m["val"]["macro_f1"],
        "test_macro_f1": m["test"]["macro_f1"],
        "test_accuracy": m["test"]["accuracy"],
        "test_photo_precision": m["test"]["photoelectron_precision"],
        "test_photo_recall": m["test"]["photoelectron_recall"],
        "fit_seconds": m["fit_seconds"],
        "val_in_sample": "yes" if name == "SoftVote(weighted)" else ("cv" if name == "Stacking(LR)" else "no"),
    })
import csv
csv_path = os.path.join(RESULTS, "results.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# per-sample predictions
with open(os.path.join(RESULTS, "test_predictions.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["row", "source_index", "y_true", "p_mlp", "p_hgb", "p_svm",
                "pred_hard", "pred_soft_equal", "pred_soft_weighted", "pred_stacking"])
    for i in range(len(yte)):
        w.writerow([i, int(d["source_index_test"][i]), int(yte[i]),
                    f"{P_test[i,0]:.6f}", f"{P_test[i,1]:.6f}", f"{P_test[i,2]:.6f}",
                    int(hv_test[i]), int(sv_test[i]), int(sw_test[i]), int(meta_test[i])])

payload = {
    "protocol": "bases fit on train; SVM grid, weights and meta selected on val; test evaluated once",
    "mlp_params": {k: MLP_BEST[k] for k in ("hidden_layer_sizes", "alpha", "learning_rate_init")},
    "hgb_params": {"learning_rate": 0.1, "max_leaf_nodes": 15, "random_state": 42},
    "svm_grid": [{"C": r["C"], "gamma": r["gamma"], "val_macro_f1": r["val_macro_f1"],
                  "fit_seconds": r["fit_seconds"]} for r in svm_grid],
    "svm_best": {"C": best_svm["C"], "gamma": best_svm["gamma"]},
    "methods": methods,
    "soft_weights": dict(zip(bases, [float(x) for x in w_best])),
    "stacking_coef": dict(zip(bases, [float(x) for x in meta.coef_[0]])),
    "diversity_test": {
        "pairwise_disagreement": disagree,
        "all_three_wrong": all_wrong,
        "at_least_one_correct": any_correct,
        "n_test": int(len(yte)),
    },
    "environment": {
        "python": __import__("sys").version.split()[0],
        "numpy": np.__version__,
        "scikit_learn": __import__("sklearn").__version__,
    },
}
with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as fh:
    json.dump(payload, fh, ensure_ascii=False, indent=2)
with open(os.path.join(RESULTS, "best_weights.json"), "w", encoding="utf-8") as fh:
    json.dump({"weights": payload["soft_weights"], "stacking_coef": payload["stacking_coef"],
               "svm_best": payload["svm_best"]}, fh, ensure_ascii=False, indent=2)

joblib.dump({"bases": {k: bases[k]["clf"] for k in bases},
             "soft_weights": payload["soft_weights"],
             "stacker": meta,
             "protocol": payload["protocol"]},
            os.path.join(RESULTS, "ensemble_model.joblib"))

# ---------------- figure ----------------
order = ["MLP", "HGB", "SVM", "HardVote", "SoftVote(equal)",
         "SoftVote(weighted)", "Stacking(LR)"]
val_vals = [methods[k]["val"]["macro_f1"] for k in order]
test_vals = [methods[k]["test"]["macro_f1"] for k in order]
fig, ax = plt.subplots(figsize=(9.6, 4.6), dpi=160)
y = np.arange(len(order))
ax.hlines(y, val_vals, test_vals, color="0.75", lw=1.5, zorder=1)
ax.scatter(val_vals, y, s=55, color="#95a5a6", label="val (n=3899)", zorder=2)
ax.scatter(test_vals, y, s=55, color="#2e86de", label="test (n=3899)", zorder=3)
for i, (v, t) in enumerate(zip(val_vals, test_vals)):
    ax.text(max(v, t) + 0.0006, i, f"test {t:.4f}", va="center", fontsize=8)
ax.set_yticks(y)
ax.set_yticklabels(order, fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0.9925, 1.0015)
ax.set_xlabel("Macro-F1  (axis starts at 0.9925)")
ax.set_title("Single models vs ensembles: validation vs test Macro-F1")
ax.grid(alpha=0.25, axis="x")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "comparison.png"), bbox_inches="tight")

for r in rows:
    print("{:<22s} val {:.4f}  test {:.4f}".format(r["method"], r["val_macro_f1"], r["test_macro_f1"]))
print("svm best:", payload["svm_best"], "| weights:", payload["soft_weights"])
print("stacking coef:", payload["stacking_coef"])
print("disagreement:", disagree, "| all wrong:", all_wrong, "| any correct:", any_correct)
