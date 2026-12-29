# MAVEN SWEA 光电子能谱识别工程包

《人工智能导论》课程实验的工程文件与核心结果。任务为 MAVEN SWEA 光电子（PHE）/非光电子（nPHE）二分类，包含四类模型对比、等权软投票集成、五能段 Shapley 归因与 2017 年全量统计。

本包只保留代码、处理后的数据和结果；最终 PPT、实验报告、原始 H5、文档与参考文献目录未放入。

## 1. 目录结构

```text
MAVEN光电子识别_工程包/
├─ README.md
├─ requirements.txt
├─ dataset/                 处理后的 26 能道数据与固定划分
├─ src/                     主流程：建数据集、模型对比、高度–SZA 统计
├─ mlp/                     MLP 网格搜索与最终训练
├─ ensemble/                MLP + HGB + RBF-SVM 集成实验
├─ RBF-SVM/                 RBF-SVM 子项目：源码、模型、指标、预测和统计
└─ outputs/
   ├─ metrics/              额外模型对比指标
   ├─ stats/                2017 高度–SZA–|B| 统计结果
   └─ figures/              2017 年 MLP 与库内旧模型出现率图
```

## 2. 数据

`dataset/` 已包含最终使用的处理结果，可直接运行训练、集成和统计脚本：

| 文件 | 内容 |
|---|---|
| `swea26_seed42.npz` | 25,990 条去重样本 × 26 能道；含 `X_train/X_val/X_test`、`y_*`、`valid_frac_*`、`n_valid_*`、`source_index_*`、`energy_eV`、`channel_index`、`feature_names`、`train_median` |
| `swea26_seed42.csv` | 等价长表，含 `sample_id`、`split`、`label`、`source_index` 和 26 个能量特征列 |
| `manifest.json` | 去重、划分、缺失值、SHA256 与环境记录 |
| `README.md` | 字段和处理流程说明 |

处理口径：

- 从 64 能道选择 10–200 eV 的 26 道（实际 10.8–199.1 eV，原列 27–52）。
- 特征已保存为 `abs(log10(方向平均差分能量通量))`，训练时不再取对数。
- 26 维完全相等（包括 NaN 位置）去重：28,529 → 25,990 条。
- 去重后 PHE/nPHE：11,182/14,808（43:57）。
- 分层 70/15/15，seed=42：train/val/test 为 18,192/3,899/3,899。
- 缺失值保留 NaN，中位数插补和标准化均在 Pipeline 内、只用训练折拟合。

**原始 H5 未包含在本包中。** 若要从头重建数据集或重跑 2017 全量推理，请将原始文件放回以下位置：

```text
实验数据与说明/SWEA_training.h5
实验数据与说明/SWEA_2017_PA0_below1000km.h5
```

其中 2017 年全量 H5 约 500 MB，包含 `quality`、`binning`、高度、SZA、背景磁场与库内旧模型预测字段。2017 年全量筛选口径为 `quality==2`、`binning==1`、26 道有效值≥80%；可分类 941,252 条（44.2%），其余 1,188,917 条记为 `-1`（有效性标记，不是第三类）。

## 3. 核心结果

测试集 3,899 条，PHE/nPHE 为 1,677/2,222。最终等权软投票模型的混淆矩阵：

|  | 预测 nPHE | 预测 PHE |
|---|---:|---:|
| 实际 nPHE | 2,220 | 2 |
| 实际 PHE | 5 | 1,672 |

对应指标：Accuracy 0.9982、Precision (PHE) 0.9988、Recall (PHE) 0.9970、Specificity 0.9991、Macro-F1 0.9982、AUC 0.9999。

四类模型最优参数：

- LR：`C=1`
- RBF-SVM：`C=10, gamma=0.1`
- HGB：`learning_rate=0.1, max_leaf_nodes=15`
- MLP：`hidden_layer_sizes=(64,), alpha=1e-4, learning_rate_init=3e-3`

2017 年全量推理中，MLP 判为 PHE 313,737 条，占可分类样本 33.3%。

## 4. 环境与复现

### 环境

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

原实验在 Python 3.12 下完成。`dataset/manifest.json` 记录了构建数据时的 Python 3.12.15、NumPy 2.5.4、h5py 3.14.0、scikit-learn 1.9.1；RBF-SVM 子项目另有自己的 `requirements.txt`。不同依赖版本可能带来低位数差异。

### 主流程

在工程包根目录运行：

```powershell
# 可选：如需从原始训练 H5 重建 dataset/
python src\build_dataset.py

# MLP 网格搜索与最终训练
python mlp\search.py
python mlp\train.py

# 集成实验
python ensemble\run.py

# LR/HGB 等额外模型
python src\compare_models.py

# 2017 全量高度–SZA–|B| 统计（需要 2017 原始 H5）
python src\make_alt_sza_map.py
```

说明：

- `dataset/` 已含处理结果，通常可从 MLP 搜索开始。
- `ensemble/run.py` 需要 `mlp/results/best_params.json`，应在 MLP 搜索后运行。
- `src/make_alt_sza_map.py` 需要 `mlp/results/mlp_model.joblib` 和 2017 原始 H5。
- `src/build_dataset.py` 和 `src/make_alt_sza_map.py` 需要先按第 2 节放置原始 H5；其余训练/评估脚本使用包内 `dataset/` 即可。

### RBF-SVM 子项目

`RBF-SVM/` 可直接运行训练和测试集评估：

```powershell
cd RBF-SVM
python src\train_svm.py
```

全量推理需要 2017 原始 H5（本包未包含）。请先将 `SWEA_2017_PA0_below1000km.h5` 放入 `RBF-SVM/data/`，然后运行：

```powershell
python src\infer_year.py
python src\make_figures.py
```

`RBF-SVM/data/README_DATA.md` 说明了数据路径；`RBF-SVM/README.md` 给出完整模块说明。

## 5. 关键结果文件

- `ensemble/results/`：等权/硬投票/调权/堆叠指标、测试预测、集成模型和对比图。
- `mlp/results/`：最优参数、24 组搜索结果、最终模型、指标、混淆矩阵与测试预测。
- `RBF-SVM/outputs/`：超参数对比、最终模型、测试指标、2017 预测行、统计结果与图件。
- `outputs/metrics/extra_models.csv`：额外模型基线指标。
- `outputs/stats/alt_sza_occ.npz`、`alt_sza_summary.json`：2017 年高度–SZA–|B| 统计与覆盖率。
- `outputs/figures/`：2017 年 MLP 与库内旧模型的出现率图。

## 6. 注意事项

1. 训练集为方向平均谱，2017 全量推理为近 0° 单方向谱，存在域偏移；2017 年发生率是条件统计，不是逐条人工验证精度。
2. 2017 年发生率的分母是 941,252 条可分类样本，不是 2,130,169 条原始记录。
3. 本工程未实现 Wan 等（2026）的 PP/DP 校准、局地模板、RBA void 与 PEB 判定链。
4. 原始 H5 未包含；请勿将 `outputs/` 中的统计结果当作原始样本数。
