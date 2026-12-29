# MLP 训练与调参

用 26 能道能谱做光电子二分类的 MLP 方案：网格搜索选参 → 最终训练 → 测试集评估。
数据来自 `../dataset/swea26_seed42.npz`（25,990 条，70/15/15，seed=42）。

**结果速览**

| 项 | 数值 |
|---|---|
| 最优参数 | 隐藏层 `(64,)`、`alpha=1e-4`、`lr=3e-3` |
| 验证集 Macro-F1（仅 train 训练） | 0.9956 |
| 最终模型（train+val 重训）测试 Macro-F1 | **0.9969** |
| 仅 train 训练的对照测试 Macro-F1 | 0.9958 |
| 训练耗时 | 2.2 s（CPU 单线程） |

---

## 目录结构

```
mlp/
├─ README.md              本说明
├─ config.json            搜索空间、固定参数、数据路径
├─ search.py              网格搜索（写 results/）
├─ train.py               用最优参数训练并评估
├─ requirements.txt       依赖
└─ results/
   ├─ search_results.csv  24 组配置的完整结果
   ├─ search_summary.json 搜索摘要与环境版本
   ├─ best_params.json    最优参数
   ├─ search_val_f1.png   前 12 名柱状图
   ├─ metrics.json        最终模型的全部指标
   ├─ confusion_matrix.csv
   ├─ test_predictions.csv 测试集逐条预测（可做误分类分析）
   └─ mlp_model.joblib   可直接加载的最终模型
```

---

## 快速开始

```bash
pip install -r mlp/requirements.txt

python mlp/search.py     # 网格搜索，约 1.5 分钟
python mlp/train.py      # 用最优参数训练并评估，约 5 秒
```

两个脚本都按项目根目录解析路径，可在任意目录执行。

---

## 参数选择

### 搜索空间（24 组）

| 超参数 | 取值 |
|---|---|
| `hidden_layer_sizes` | `(64,)`、`(128,)`、`(128, 64)`、`(256, 128)` |
| `alpha`（L2 正则） | 1e-4、1e-3、1e-2 |
| `learning_rate_init` | 1e-3、3e-3 |

### 固定参数

| 参数 | 取值 | 理由 |
|---|---|---|
| `activation` | relu | 常规选择，26 维输入无需特殊激活 |
| `solver` | adam | 小网络收敛快、对学习率不敏感 |
| `batch_size` | 256 | 18k 样本约 70 步/轮，兼顾速度与稳定 |
| `max_iter` | 400 | 配合早停，足够收敛 |
| `early_stopping` | True | 从**训练集**内部划 10% 做早停，不碰验证集 |
| `validation_fraction` | 0.1 | 早停用，属于训练数据 |
| `n_iter_no_change` | 20 | 连续 20 轮无提升即停 |
| `tol` | 1e-4 | 训练损失收敛阈值 |
| `random_state` | 42 | 可复现 |

### 选择规则

只看**验证集 Macro-F1**；同分时取训练更快的配置（更小的网络）。
验证集不参与梯度更新，测试集只在最终评估时用一次。

### 搜索结果（前 5）

| 隐藏层 | alpha | lr | val Macro-F1 | 训练耗时 |
|---|---|---|---:|---:|
| **(64,)** | **1e-4** | **3e-3** | **0.9956** | **1.4 s** |
| (64,) | 1e-3 | 3e-3 | 0.9956 | 1.5 s |
| (256, 128) | 1e-4 | 3e-3 | 0.9956 | 15.1 s |
| (64,) | 1e-2 | 3e-3 | 0.9953 | 1.4 s |
| (256, 128) | 1e-3 | 3e-3 | 0.9943 | 6.3 s |

![搜索结果](results/search_val_f1.png)

**为什么最优是只有 64 个隐藏单元？** 三种配置在验证集上同为 0.9956，按"更小更快"选了 `(64,)`。数据只有 26 维、1.8 万条，信号主要是谱形对比，加大网络没有收益（`(256,128)` 反而略低），只增加过拟合与训练成本。学习率 3e-3 明显优于 1e-3；`alpha` 在 1e-4–1e-3 之间几乎无差别。

---

## 最终模型

用最优参数在 **train + val**（22,091 条）上重训，测试集评估一次：

| 指标 | 数值 |
|---|---:|
| 准确率 | 0.9969 |
| Macro-F1 | **0.9969** |
| 光电子精确率 | 0.9964 |
| 光电子召回率 | 0.9964 |
| 混淆矩阵 [[TN, FP], [FN, TP]] | [[2216, 6], [6, 1671]] |

作为对照，同样参数只用 **train**（18,192 条）训练：测试 Macro-F1 0.9958，混淆矩阵 [[2218, 4], [12, 1665]]——召回略低、误报略少。两个数都记在 `metrics.json` 里。

> 注意：0.9969 与 0.9958 的差别包含"多用了验证集数据"，不是单纯的调参收益；与其他模型比较时应使用仅 train 的口径（0.9958）。

加载模型直接推理（输入需为 26 列、能量降序，NaN 可保留）：

```python
import joblib, numpy as np
model = joblib.load("mlp/results/mlp_model.joblib")
X = np.load("dataset/swea26_seed42.npz")["X_test"][:5]
print(model.predict(X))                  # 0/1
print(model.predict_proba(X)[:, 1])      # 光电子概率
```

---

## 设计说明

1. **预处理在 Pipeline 内**：`SimpleImputer(median)` → `StandardScaler` → MLP。中位数、均值、方差只在拟合数据上计算，避免验证/测试信息泄漏。
2. **早停不碰验证集**：`early_stopping` 用的是训练集内部再切 10%，所以 `X_val` 始终独立，可以放心用来选参。
3. **选参后重训**：确定超参后把 val 并入训练集，测试集保持完全未参与。
4. **单线程设置**：脚本里设了 `OMP_NUM_THREADS=1`、`LOKY_MAX_CPU_COUNT=2`，便于在受限环境运行；在普通机器上可以删掉以获得更快速度。
5. **随机性**：MLP 初始化与批次顺序受 `random_state=42` 控制，同一环境重跑结果基本一致，但不是逐位相同（浮点并行顺序）。

---

## 与 HGB 的对比

| 模型 | 训练数据 | 测试 Macro-F1 |
|---|---|---:|
| HGB（lr=0.1，15 叶） | train | 0.9961 |
| MLP（本方案） | train | 0.9958 |
| MLP（本方案） | train+val | 0.9969 |

同口径下两者基本打平（差 0.0003，约 1–2 条样本），都在噪声范围内。MLP 的优势是模型小、推理快；HGB 的优势是无需标准化、训练更快。报告里可以把两者并列，说明"在该数据上已进入平台期"。

---

## 复现

- 环境：Python 3.12、scikit-learn 1.9.1、numpy 2.5.4（见 `metrics.json`）。
- 数据：`dataset/swea26_seed42.npz`，划分固定，不要改动。
- 结果如与本文档有出入，以 `results/*.json` 为准（重新运行会覆盖）。
