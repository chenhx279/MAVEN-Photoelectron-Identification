# -*- coding: utf-8 -*-
"""
MAVEN SWEA 光电子/非光电子二分类 —— RBF-SVM 超参数比较
输入: dataset/swea26_seed42.npz (25,990 条去重样本, 26 个能道, 70/15/15 分层划分)
流程: SimpleImputer(median) -> StandardScaler -> SVC(RBF)
      在 val 上比较 C∈{1,10} × γ∈{scale,0.1}，按 Macro-F1 选型；
      最优模型在 train+val 上重训，只在 test 上报告一次。
输出: outputs/metrics/*, outputs/models/*, outputs/misclassified_cases.csv
"""
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

PROJ = Path(__file__).resolve().parents[1]
DATA = PROJ / "data" / "swea26_seed42.npz"
if not DATA.exists():
    DATA = Path(r"D:\课程与比赛材料\课程\人工智能导论\大作业\dataset\swea26_seed42.npz")
OUT = PROJ / "outputs"
(OUT / "metrics").mkdir(parents=True, exist_ok=True)
(OUT / "models").mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
GRID = [
    {"C": 1.0, "gamma": "scale"},
    {"C": 1.0, "gamma": 0.1},
    {"C": 10.0, "gamma": "scale"},
    {"C": 10.0, "gamma": 0.1},
]


def make_pipeline(C, gamma):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "svm",
                SVC(
                    kernel="rbf",
                    C=C,
                    gamma=gamma,
                    cache_size=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def score_all(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], average=None, zero_division=0
    )
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "precision_photoelectron": float(p[1]),
        "recall_photoelectron": float(r[1]),
        "f1_photoelectron": float(f1[1]),
        "precision_nonphotoelectron": float(p[0]),
        "recall_nonphotoelectron": float(r[0]),
        "f1_nonphotoelectron": float(f1[0]),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def main():
    d = np.load(DATA)
    X_tr, y_tr = d["X_train"], d["y_train"]
    X_va, y_va = d["X_val"], d["y_val"]
    X_te, y_te = d["X_test"], d["y_test"]
    feature_names = [str(s) for s in d["feature_names"]]
    print(f"train={X_tr.shape} val={X_va.shape} test={X_te.shape}")

    rows = []
    fitted = {}
    for cfg in GRID:
        t0 = time.time()
        pipe = make_pipeline(cfg["C"], cfg["gamma"])
        pipe.fit(X_tr, y_tr)
        val_pred = pipe.predict(X_va)
        val_metrics = score_all(y_va, val_pred)
        dt = time.time() - t0
        name = f"C={cfg['C']:g}, gamma={cfg['gamma']}"
        fitted[name] = pipe
        rows.append(
            {
                "model": "RBF-SVM",
                "params": name,
                "C": cfg["C"],
                "gamma": str(cfg["gamma"]),
                **{k: v for k, v in val_metrics.items()},
                "n_support_vectors": int(pipe.named_steps["svm"].n_support_.sum()),
                "fit_seconds": round(dt, 1),
            }
        )
        print(
            f"val  {name:22s} acc={val_metrics['accuracy']:.4f} "
            f"macroF1={val_metrics['macro_f1']:.4f} "
            f"P={val_metrics['precision_photoelectron']:.4f} "
            f"R={val_metrics['recall_photoelectron']:.4f}  ({dt:.1f}s)"
        )

    cmp_df = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    cmp_path = OUT / "metrics" / "svm_param_comparison_val.csv"
    cmp_df.to_csv(cmp_path, index=False, encoding="utf-8-sig")

    best = cmp_df.iloc[0]
    best_name = best["params"]
    print(f"\nbest on val: {best_name}  macroF1={best['macro_f1']:.4f}")

    # 最终模型: 用 train+val 重训，test 只报告一次
    X_fit = np.vstack([X_tr, X_va])
    y_fit = np.concatenate([y_tr, y_va])
    t0 = time.time()
    best_gamma = "scale" if str(best["gamma"]) == "scale" else float(best["gamma"])
    final = make_pipeline(float(best["C"]), best_gamma)
    final.fit(X_fit, y_fit)
    fit_sec = time.time() - t0
    test_pred = final.predict(X_te)
    test_metrics = score_all(y_te, test_pred)
    print(
        f"test {best_name:22s} acc={test_metrics['accuracy']:.4f} "
        f"macroF1={test_metrics['macro_f1']:.4f} "
        f"P={test_metrics['precision_photoelectron']:.4f} "
        f"R={test_metrics['recall_photoelectron']:.4f}  ({fit_sec:.1f}s)"
    )

    # 保存模型与指标
    model_path = OUT / "models" / "rbf_svm_best.joblib"
    joblib.dump(final, model_path)

    test_df = pd.DataFrame(
        [
            {
                "model": "RBF-SVM",
                "selection_metric": "val Macro-F1",
                "selected_params": best_name,
                "C": float(best["C"]),
                "gamma": str(best["gamma"]),
                "fit_on": "train+val",
                "n_train": int(len(y_fit)),
                "n_test": int(len(y_te)),
                **test_metrics,
                "fit_seconds": round(fit_sec, 1),
                "n_support_vectors": int(final.named_steps["svm"].n_support_.sum()),
            }
        ]
    )
    test_df.to_csv(OUT / "metrics" / "final_test_metrics.csv", index=False, encoding="utf-8-sig")

    # 混淆矩阵
    cm = confusion_matrix(y_te, test_pred, labels=[0, 1])
    pd.DataFrame(
        cm, index=["true_nonphotoelectron", "true_photoelectron"],
        columns=["pred_nonphotoelectron", "pred_photoelectron"],
    ).to_csv(OUT / "metrics" / "confusion_matrix_test.csv", encoding="utf-8-sig")

    # 误分类案例: 各取 2 个 FP / FN
    fp_idx = np.where((y_te == 0) & (test_pred == 1))[0]
    fn_idx = np.where((y_te == 1) & (test_pred == 0))[0]
    chosen = np.concatenate([fp_idx[:2], fn_idx[:2]])
    case_rows = []
    for rank, i in enumerate(chosen):
        row = {
            "case_type": "FP" if y_te[i] == 0 else "FN",
            "test_index": int(i),
            "true_label": int(y_te[i]),
            "pred_label": int(test_pred[i]),
        }
        for j, fn_ in enumerate(feature_names):
            row[fn_] = float(X_te[i, j]) if np.isfinite(X_te[i, j]) else np.nan
        case_rows.append(row)
    pd.DataFrame(case_rows).to_csv(
        OUT / "misclassified_cases.csv", index=False, encoding="utf-8-sig"
    )

    # 全部误分类索引 + 决策分数(便于后续分析)
    svm = final.named_steps["svm"]
    dec = final.decision_function(X_te)
    all_cases = pd.DataFrame(
        {
            "test_index": np.arange(len(y_te)),
            "true_label": y_te.astype(int),
            "pred_label": test_pred.astype(int),
            "decision_function": dec,
        }
    )
    all_cases.to_csv(OUT / "metrics" / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # model card
    card = {
        "task": "MAVEN SWEA photoelectron binary classification",
        "dataset": "swea26_seed42.npz (25,990 deduplicated spectra, 26 channels 199.05-10.81 eV, 70/15/15 stratified split, seed=42)",
        "features": "26 energy channels (already |log10 J|, no further log)",
        "preprocessing": "SimpleImputer(median, fitted on train fold) -> StandardScaler",
        "model": "sklearn.svm.SVC(kernel='rbf')",
        "selected_params": {"C": float(best["C"]), "gamma": str(best["gamma"])},
        "model_selection": "4-combination grid evaluated on validation Macro-F1; refit on train+val",
        "test_metrics": test_metrics,
        "random_state": RANDOM_STATE,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "platform": platform.platform(),
        },
        "notes": [
            "Training spectra are direction-averaged while 2017 inference spectra are single-direction (~0 deg PA), a domain shift.",
            "The test set was used only once for the final reported metrics.",
        ],
    }
    (OUT / "models" / "model_card.json").write_text(
        json.dumps(card, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nSaved outputs to", OUT)
    print(json.dumps(test_metrics, indent=2))


if __name__ == "__main__":
    main()
