# SWEA 光电子 26 能道训练集（v1.0）

> 从 `实验数据与说明/SWEA_training.h5` 构建的可直接训练数据集。
> 25,990 条去重样本 × 26 个能道，固定 70/15/15 分层划分，NaN 原样保留。
> 构建脚本：[`src/build_dataset.py`](../src/build_dataset.py)　校验清单：[`manifest.json`](manifest.json)

---

## 1. 文件清单

| 文件 | 大小 | 用途 |
|---|---:|---|
| `swea26_seed42.npz` | 2.3 MB | **主文件**，numpy 直接加载，含划分好的数组 |
| `swea26_seed42.csv` | 6.6 MB | 通用长表，pandas / Excel 可读，含 `split` 列 |
| `manifest.json` | 8 KB | 源文件与产物的 SHA256、计数、类别比例、环境版本 |
| `README.md` | — | 本说明 |

两个数据文件内容等价，任选其一；npz 加载快，csv 便于查看和跨工具使用。

---

## 2. 构建流程

原始池 28,529 条 → 最终 25,990 条，五步：

| 步 | 操作 | 规则 |
|---|---|---|
| 1 | 选道 | 取 `10 ≤ E ≤ 200 eV` 的 26 个能道（原 64 道中的下标 27–52），保持**能量降序** |
| 2 | 去重 | 26 维数值完全相等即视为重复（NaN 位置也计入），保留首次出现；删除 2,539 条 |
| 3 | 有效性检查 | 26 道中有效值 ≥80% 才保留；本数据集 **25,990 条全部通过**（最少 21/26 道） |
| 4 | 划分 | 按标签分层，70% / 15% / 15%，`random_state=42`，先删重后划分 |
| 5 | 写盘 | 同时输出 npz 与 csv，并记录 SHA256 |

**没有做的事**：不重新取对数（`X` 本来就是 `|log₁₀J|`）、不填补、不标准化、不裁剪、不改变 float32 数值。

---

## 3. 划分与统计

| 划分 | 样本数 | 光电子 | 非光电子 | 光电子占比 | 平均有效能道 |
|---|---:|---:|---:|---:|---:|
| train | 18,192 | 7,827 | 10,365 | 43.0% | 25.66 / 26 |
| val | 3,899 | 1,678 | 2,221 | 43.0% | 25.66 / 26 |
| test | 3,899 | 1,677 | 2,222 | 43.0% | 25.69 / 26 |
| **合计** | **25,990** | 11,182 | 14,808 | 43.0% | — |

缺失情况：26 道矩阵共 675,740 个元素，其中 8,696 个为 NaN（**1.29%**）；有 4,919 条样本（18.9%）至少缺一个能道。三个划分的缺失率一致。

---

## 4. 字段说明

### 4.1 `swea26_seed42.npz`

| 键 | 形状 / 类型 | 含义 |
|---|---|---|
| `X_train` `X_val` `X_test` | (n, 26) float32 | 特征，`X = |log₁₀J|`，NaN 表示缺测 |
| `y_train` `y_val` `y_test` | (n,) uint8 | 1 = 光电子，0 = 非光电子 |
| `valid_frac_*` | (n,) float32 | 每条样本 26 道中的有效比例（均 ≥0.8） |
| `n_valid_*` | (n,) int8 | 有效能道数（21–26） |
| `source_index_*` | (n,) int32 | 对应原始 `SWEA_training.h5` 中 `X` 的行号（去重前） |
| `energy_eV` | (26,) float32 | 能量轴，**降序** 199.05 → 10.81 eV |
| `channel_index` | (26,) int32 | 在原 64 道中的列下标，27–52 |
| `feature_names` | (26,) 字符串 | 如 `E199.1`、`E10.8`，与列顺序一致 |
| `train_median` | (26,) float32 | **只在训练折**上算的每道中位数，用于填补 |

### 4.2 `swea26_seed42.csv`

31 列：`sample_id, split, label, source_index, n_valid, E199.1, E177.2, …, E10.8`。

- `sample_id`：本数据集内的行号（0–25,989）。
- `split`：`train` / `val` / `test`。
- 特征列按能量**降序**排列，空字段即 NaN。
- 浮点保留 6 位小数，与 npz 的 float32 差异 <1e-5。

---

## 5. 快速上手

### 5.1 直接训练（npz）

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

d = np.load("dataset/swea26_seed42.npz")

clf = make_pipeline(
    SimpleImputer(strategy="median"),   # 只在训练折拟合
    StandardScaler(),
    LogisticRegression(C=1, max_iter=2000),
)
clf.fit(d["X_train"], d["y_train"])

val_pred = clf.predict(d["X_val"])      # 调参用
test_pred = clf.predict(d["X_test"])    # 只在最后看一次
print("test Macro-F1:", f1_score(d["y_test"], test_pred, average="macro"))
```

树模型（HGB）不需要 `StandardScaler`，其余相同。

### 5.2 用 pandas（csv）

```python
import pandas as pd
df = pd.read_csv("dataset/swea26_seed42.csv")
feat = [c for c in df.columns if c.startswith("E")]
train = df[df.split == "train"]
print(train.shape, train.label.value_counts().to_dict())
```

### 5.3 两个可直接跑的基线（默认参数，未调参）

| 模型 | val Macro-F1 | test Macro-F1 |
|---|---:|---:|
| 逻辑回归（C=1，标准化） | 0.9749 | 0.9764 |
| HGB（lr=0.1，15 叶） | 0.9963 | 0.9961 |

说明数据集可用；正式比较仍需按 PPT 的模型/超参网格在 val 上选型。

---

## 6. 与原始数据的对应

- `source_index` 指向 `SWEA_training.h5` 的 `X` 行号（28,529 行中去重前的位置），可直接回查原始 64 道能谱与标签。
- `sample_id` 只在本数据集内有意义。
- 回查示例：

```python
import h5py, numpy as np
d = np.load("dataset/swea26_seed42.npz")
with h5py.File("实验数据与说明/SWEA_training.h5", "r") as f:
    i = int(d["source_index_test"][0])
    print(f["X"][i][d["channel_index"]])   # 与 X_test[0] 相同
```

---

## 7. 复现与校验

```bash
python src/build_dataset.py
```

输出确定（固定 seed），重复运行得到相同数组；`manifest.json` 里的 `sha256` 可用于核对产物是否被改动。构建环境：Python 3.12、numpy、h5py 3.14、scikit-learn。

---

## 8. 限制与注意事项

1. **不要再取对数**：`X` 已是 `|log₁₀J|`，再取会变成 `log|log|`。
2. **NaN 是有意义的缺测**，不要填 0；填补只能在训练折拟合（`train_median` 已提供）。
3. **训练集没有时间/高度/轨道信息**，只能随机划分；同一轨道的样本可能跨 train/test，指标略偏乐观。
4. **训练谱是方向平均，推理谱是单方向（≈0° PA）**，存在域差异；这个数据集只用于训练，推理要走 2017 库。
5. **类别不平衡 43:57**，主指标用 Macro-F1，同时看光电子召回率。
6. 标签来自源数据 `YY_new/YY_no_new`，不是本实验重新标注的。
7. 26 个能道之外的 38 道（尤其 >2 keV）几乎全是缺测，已按课程规则舍弃。

---

## 9. 常见问题

**为什么是 25,990 而不是 28,529？**
26 个能道上有 2,539 条完全重复的谱，去重后 25,990；没有跨类别的重复，所以去重不改变标签含义。

**为什么不用 64 个能道？**
高能道几乎全是 NaN（第 0 道 90% 缺测）。「≥80% 有效」若按 64 道算只剩 3,138 条（11%），按 26 道算全部通过。课程也把分类能段限定在 10–200 eV。

**为什么保留 NaN 而不直接填好？**
填补值依赖训练折统计量；预先填好会泄漏验证/测试信息，也会让使用者无法选择填补策略。`train_median` 提供了安全的中位数。

**为什么是 70/15/15 而不是 80/20？**
课程要求「训练、调参、留出评价」三段：train 拟合、val 选模型与超参、test 只报告一次。若只想二划分，用 `split` 列合并 val+test 即可，但要在报告里说明。

**CSV 里的空字段是什么？**
是 NaN（缺测），不是 0。pandas 默认会读成 NaN。
