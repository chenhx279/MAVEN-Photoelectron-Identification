# MAVEN SWEA 光电子识别 —— RBF-SVM 二分类

按课程 PPT 的第二种方法（RBF-SVM）完成光电子 / 非光电子二分类，并外推到 2017 年全量数据做空间统计。

## 主要结果

| 阶段 | 结果 |
|---|---|
| 数据 | 25,990 条去重能谱（26 能道，10–200 eV），70/15/15 分层划分，seed=42 |
| 超参数网格 | C ∈ {1, 10}，γ ∈ {scale, 0.1}，共 4 组，在 val 上按 Macro-F1 选型 |
| 最优参数 | **C=10, γ=0.1**，val Macro-F1 = 0.9945 |
| 测试集（train+val 重训） | Accuracy 0.9982，Macro-F1 0.9982，光电子 Precision 0.9988 / Recall 0.9970 |
| 混淆矩阵 | TN=2220, FP=2, FN=5, TP=1672 |
| 2017 全量推理 | 2,130,169 条中可分类 941,252 条（44.19%），判为光电子 295,382 条（31.38%） |
| 与库内旧模型 | 在可分类样本上一致率 93.30%；旧模型 `prediction==-1` 1,188,917 条与清洗规则对齐 |

## 目录结构

```
MAVEN光电子识别_RBF-SVM/
├─ 实验报告_RBF-SVM光电子分类.docx / .pdf   # 完整报告（含图、表、结论）
├─ README.md
├─ data/                    # 解压后的原始数据 + swea26_seed42.npz
├─ src/
│  ├─ train_svm.py          # 4 组超参数比较、选型、测试集评估、模型保存
│  ├─ infer_year.py         # 2017 全量逐日推理
│  ├─ make_figures.py       # 统计与绘图
│  └─ make_report.py        # 误分类示例图 + Word 报告
└─ outputs/
   ├─ metrics/              # 参数对比、测试集指标、混淆矩阵、误分类案例
   ├─ models/               # rbf_svm_best.joblib、model_card.json
   ├─ figures/              # 8 张图
   ├─ predictions/          # classified_rows.npz、daily_summary.csv、year_summary.json
   └─ stats/                # 高度-SZA 网格、边际剖面、新旧模型一致性
```

## 复现

环境：Python 3.12.14、numpy 2.3.5、pandas 3.0.1、scikit-learn 1.10.0、h5py 3.16.0、matplotlib 3.11.2、python-docx 1.2.0。

```bash
python src/train_svm.py      # ~几秒
python src/infer_year.py     # ~2 分钟（356 天）
python src/make_figures.py
python src/make_report.py
```

## 说明

- 特征已经是 `|log10 J|`，不再取对数；中位数插补与标准化都在 Pipeline 内、只用训练折拟合。
- 训练集是方向平均谱，2017 推理集是近 0° 单方向谱，存在域差异，指标和发生率应结合这一局限理解。
- 测试集只用于最终报告一次；val 用于选择超参数。
- 论文（Wan et al., 2026）使用 31 个 200 eV 以下能道与二阶多项式核，并加了 PP/DP 物理校准；本实验按课程要求用 26 能道 + RBF-SVM，未做校准。
