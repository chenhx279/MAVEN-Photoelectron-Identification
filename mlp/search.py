# -*- coding: utf-8 -*-
"""Grid-search MLP hyper-parameters on the validation split.

Fits on X_train, selects by val Macro-F1, writes results/search_results.csv,
results/best_params.json and a bar chart. Single-threaded (sandbox friendly).

Run:  python mlp/search.py
"""
import csv
import itertools
import json
import os
import platform
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

with open(os.path.join(HERE, "config.json"), encoding="utf-8") as fh:
    CFG = json.load(fh)

d = np.load(os.path.join(HERE, CFG["data"]))
Xtr, ytr = d["X_train"], d["y_train"]
Xva, yva = d["X_val"], d["y_val"]


def build(hidden_layer_sizes, alpha, learning_rate_init):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=tuple(hidden_layer_sizes), alpha=alpha,
                      learning_rate_init=learning_rate_init, random_state=CFG["seed"],
                      **CFG["fixed_params"]),
    )


keys = ["hidden_layer_sizes", "alpha", "learning_rate_init"]
grid = list(itertools.product(*(CFG["search_space"][k] for k in keys)))
rows = []
for i, combo in enumerate(grid, 1):
    params = dict(zip(keys, combo))
    t0 = time.time()
    clf = build(**params)
    clf.fit(Xtr, ytr)
    fit_s = time.time() - t0
    p = clf.predict(Xva)
    row = {
        **{k: ("-".join(map(str, v)) if isinstance(v, list) else v) for k, v in params.items()},
        "val_macro_f1": round(float(f1_score(yva, p, average="macro")), 4),
        "val_accuracy": round(float(accuracy_score(yva, p)), 4),
        "val_recall_photo": round(float(recall_score(yva, p)), 4),
        "val_precision_photo": round(float(precision_score(yva, p)), 4),
        "n_iter": int(clf[-1].n_iter_),
        "fit_seconds": round(fit_s, 1),
    }
    rows.append(row)
    print(f"[{i:2d}/{len(grid)}] {params} -> val Macro-F1 {row['val_macro_f1']:.4f} "
          f"({row['fit_seconds']}s, {row['n_iter']} iter)", flush=True)

rows.sort(key=lambda r: (-r["val_macro_f1"], r["fit_seconds"]))
csv_path = os.path.join(RESULTS, "search_results.csv")
with open(csv_path, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

best = rows[0]
best_params = {
    "hidden_layer_sizes": [int(x) for x in best["hidden_layer_sizes"].split("-")],
    "alpha": best["alpha"],
    "learning_rate_init": best["learning_rate_init"],
    "fixed_params": CFG["fixed_params"],
    "seed": CFG["seed"],
    "val_macro_f1": best["val_macro_f1"],
    "val_accuracy": best["val_accuracy"],
}
with open(os.path.join(RESULTS, "best_params.json"), "w", encoding="utf-8") as fh:
    json.dump(best_params, fh, ensure_ascii=False, indent=2)

# bar chart of the top configurations
top = rows[:12][::-1]
labels = [f"{r['hidden_layer_sizes']} | a={r['alpha']:g} | lr={r['learning_rate_init']:g}" for r in top]
fig, ax = plt.subplots(figsize=(8.4, 5.2), dpi=160)
colors = ["#2e86de" if r is not rows[0] else "#e67e22" for r in top]
ax.barh(range(len(top)), [r["val_macro_f1"] for r in top], color=colors, alpha=0.9)
ax.set_yticks(range(len(top)))
ax.set_yticklabels(labels, fontsize=8)
ax.set_xlim(min(r["val_macro_f1"] for r in top) - 0.01, 1.0)
ax.set_xlabel("Validation Macro-F1")
ax.set_title("MLP grid search: top 12 configurations (orange = best)")
for i, r in enumerate(top):
    ax.text(r["val_macro_f1"] + 0.0005, i, f"{r['val_macro_f1']:.4f}", va="center", fontsize=7.5)
ax.grid(alpha=0.25, axis="x")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "search_val_f1.png"), bbox_inches="tight")

summary = {
    "n_configs": len(grid),
    "best": best_params,
    "selection_rule": "highest val Macro-F1, tie -> shorter fit time",
    "environment": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scikit_learn": __import__("sklearn").__version__,
        "platform": platform.platform(),
    },
}
with open(os.path.join(RESULTS, "search_summary.json"), "w", encoding="utf-8") as fh:
    json.dump(summary, fh, ensure_ascii=False, indent=2)

print("\nbest:", best_params)
print("wrote", csv_path)
