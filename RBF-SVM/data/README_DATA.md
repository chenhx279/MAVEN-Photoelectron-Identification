# RBF-SVM 数据目录说明

本目录保留：

- `swea26_seed42.npz`：25,990 条去重样本、26 能道、固定 70/15/15 划分；`src/train_svm.py` 可直接使用。
- `energy_eV.txt`、`terminator.txt`：能道与昼夜终止线元数据。
- `README_SWEA_*.txt`：原始数据说明。

原始 H5 未包含在工程包中。若要运行 2017 年全量推理，请先将 `SWEA_2017_PA0_below1000km.h5`（约 500 MB）复制到本目录，然后执行：

```powershell
python src\infer_year.py
python src\make_figures.py
```

如果只需复现训练/测试集指标，`src/train_svm.py` 不依赖该 2017 原始 H5。
