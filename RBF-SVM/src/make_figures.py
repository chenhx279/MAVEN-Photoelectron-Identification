# -*- coding: utf-8 -*-
"""RBF-SVM 结果统计与绘图：混淆矩阵、参数对比、能谱示例、2017 高度-太阳天顶角发生率。"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
STATS = OUT / "stats"
STATS.mkdir(parents=True, exist_ok=True)
DATA_NPZ = PROJ / "data" / "swea26_seed42.npz"
if not DATA_NPZ.exists():
    DATA_NPZ = Path(r"D:\课程与比赛材料\课程\人工智能导论\大作业\dataset\swea26_seed42.npz")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

# ---------- 1. 参数对比 ----------
cmp_df = pd.read_csv(OUT / "metrics" / "svm_param_comparison_val.csv")
fig, ax = plt.subplots(figsize=(7.5, 4.2))
x = np.arange(len(cmp_df))
metrics = [
    ("accuracy", "准确率"),
    ("macro_f1", "Macro-F1"),
    ("precision_photoelectron", "光电子精确率"),
    ("recall_photoelectron", "光电子召回率"),
]
w = 0.2
for i, (col, lab) in enumerate(metrics):
    ax.bar(x + (i - 1.5) * w, cmp_df[col], width=w, label=lab)
ax.set_xticks(x)
ax.set_xticklabels(cmp_df["params"], rotation=12)
ax.set_ylim(0.985, 1.0)
ax.set_ylabel("验证集指标")
ax.set_title("RBF-SVM 四组超参数的验证集表现")
ax.legend(ncol=2, fontsize=8, loc="lower center")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "fig_param_comparison.png")
plt.close(fig)

# ---------- 2. 混淆矩阵 ----------
cm = pd.read_csv(OUT / "metrics" / "confusion_matrix_test.csv", index_col=0)
fig, ax = plt.subplots(figsize=(4.8, 4.0))
im = ax.imshow(cm.values, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm.values[i, j]:,}", ha="center", va="center",
                color="white" if cm.values[i, j] > cm.values.max() / 2 else "black", fontsize=13)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["预测非光电子", "预测光电子"])
ax.set_yticklabels(["真实非光电子", "真实光电子"])
ax.set_title("RBF-SVM 测试集混淆矩阵")
fig.colorbar(im, ax=ax, label="样本数")
fig.tight_layout()
fig.savefig(FIG / "fig_confusion_matrix.png")
plt.close(fig)

# ---------- 3. 能谱示例 ----------
d = np.load(DATA_NPZ)
energy = d["energy_eV"].astype(float)
order = np.argsort(energy)
X_te, y_te = d["X_test"], d["y_test"]
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for label, color, name in [(0, "#d62728", "非光电子"), (1, "#1f77b4", "光电子")]:
    m = X_te[y_te == label][:, order]
    med = np.nanmedian(m, axis=0)
    q1, q3 = np.nanpercentile(m, [25, 75], axis=0)
    ax.fill_between(energy[order], q1, q3, color=color, alpha=0.18)
    ax.plot(energy[order], med, color=color, lw=1.8, label=f"{name}（中位数±IQR）")
ax.axvspan(19, 27, color="orange", alpha=0.12, label="He-II 峰区 19–27 eV")
ax.axvspan(60, 70, color="green", alpha=0.10, label="光电子膝 60–70 eV")
ax.set_xscale("log")
ax.set_xlabel("能量 (eV)")
ax.set_ylabel(r"$|\log_{10} J|$")
ax.set_title("测试集两类能谱统计")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "fig_spectra_examples.png")
plt.close(fig)

# ---------- 4. 2017 高度-SZA 发生率 ----------
pred = np.load(OUT / "predictions" / "classified_rows.npz")
alt = pred["altitude_km"].astype(float)
sza = pred["sza_deg"].astype(float)
lab = pred["label"].astype(int)
pa = pred["representative_pa_deg"].astype(float)
ls = pred["solar_longitude_deg"].astype(float)

alt_edges = np.arange(100, 1001, 50)
sza_edges = np.arange(0, 181, 10)
counts, _, _ = np.histogram2d(alt, sza, bins=[alt_edges, sza_edges])
pos, _, _ = np.histogram2d(alt[lab == 1], sza[lab == 1], bins=[alt_edges, sza_edges])
with np.errstate(invalid="ignore", divide="ignore"):
    rate = pos / counts
rate_masked = np.where(counts >= 30, rate, np.nan)
A, S = np.meshgrid(alt_edges[:-1], sza_edges[:-1], indexing="ij")

grid = pd.DataFrame({
    "alt_lo_km": np.repeat(alt_edges[:-1], len(sza_edges) - 1),
    "alt_hi_km": np.repeat(alt_edges[1:], len(sza_edges) - 1),
    "sza_lo_deg": np.tile(sza_edges[:-1], len(alt_edges) - 1),
    "sza_hi_deg": np.tile(sza_edges[1:], len(alt_edges) - 1),
    "n_classified": counts.ravel().astype(int),
    "n_photoelectron": pos.ravel().astype(int),
    "occurrence_rate": rate.ravel(),
})
grid.to_csv(STATS / "height_sza_grid.csv", index=False, encoding="utf-8-sig")

term = np.loadtxt(PROJ / "data" / "terminator.txt", comments="#")
term = term[np.argsort(term[:, 1])]

fig, ax = plt.subplots(figsize=(7.6, 5.2))
mesh = ax.pcolormesh(S, A, rate_masked, cmap="viridis", vmin=0, vmax=0.8, shading="auto")
ax.plot(term[:, 0], term[:, 1], "w--", lw=1.5, label="EUV 晨昏线")
ax.set_xlabel("太阳天顶角 SZA (deg)")
ax.set_ylabel("高度 (km)")
ax.set_xlim(0, 180); ax.set_ylim(100, 1000)
ax.set_title("2017 年光电子发生率（高度–SZA，RBF-SVM）")
ax.legend(loc="upper right")
cb = fig.colorbar(mesh, ax=ax)
cb.set_label("光电子发生率（发生率 = 光电子数 / 可分类数）")
fig.tight_layout()
fig.savefig(FIG / "fig_height_sza_occurrence.png")
plt.close(fig)

# 样本量图
fig, ax = plt.subplots(figsize=(7.6, 5.2))
mesh = ax.pcolormesh(S, A, np.where(counts > 0, counts, np.nan), cmap="magma", shading="auto",
                     norm=matplotlib.colors.LogNorm())
ax.set_xlabel("太阳天顶角 SZA (deg)")
ax.set_ylabel("高度 (km)")
ax.set_xlim(0, 180); ax.set_ylim(100, 1000)
ax.set_title("高度–SZA 网格内可分类样本数")
cb = fig.colorbar(mesh, ax=ax)
cb.set_label("可分类样本数")
fig.tight_layout()
fig.savefig(FIG / "fig_height_sza_counts.png")
plt.close(fig)

# ---------- 5. 边际剖面（带 Wilson 95% CI） ----------
def wilson(k, n, z=1.96):
    n = np.asarray(n, float); k = np.asarray(k, float)
    p = np.divide(k, n, out=np.full_like(k, np.nan), where=n > 0)
    den = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return center, center - half, center + half


fig, axes = plt.subplots(2, 2, figsize=(11, 8))
def profile(values, edges, ax, xlabel, title):
    k, _ = np.histogram(values[lab == 1], bins=edges)
    n, _ = np.histogram(values, bins=edges)
    c, lo, hi = wilson(k, n)
    centers = (edges[:-1] + edges[1:]) / 2
    ok = n >= 30
    ax.errorbar(centers[ok], c[ok], yerr=[(c - lo)[ok], (hi - c)[ok]], fmt="o-", ms=4, capsize=3)
    ax.set_xlabel(xlabel); ax.set_ylabel("光电子发生率"); ax.set_title(title)
    ax.grid(alpha=0.3); ax.set_ylim(0, 1)

profile(sza, np.arange(0, 181, 10), axes[0, 0], "太阳天顶角 SZA (deg)", "发生率随 SZA 变化")
profile(alt, np.arange(100, 1001, 50), axes[0, 1], "高度 (km)", "发生率随高度变化")
profile(pa, np.arange(0, 91, 5), axes[1, 0], "代表性投掷角 PA (deg)", "发生率随 PA 变化")
profile(ls, np.arange(0, 361, 30), axes[1, 1], "太阳经度 Ls (deg)", "发生率随季节 Ls 变化")
fig.suptitle("2017 年光电子发生率边际剖面（误差棒为 Wilson 95% CI，仅显示 n≥30 的箱）")
fig.tight_layout()
fig.savefig(FIG / "fig_occurrence_profiles.png")
plt.close(fig)

# 输出边际统计表
rows = []
for name, values, edges in [
    ("SZA", sza, np.arange(0, 181, 10)),
    ("height", alt, np.arange(100, 1001, 50)),
    ("PA", pa, np.arange(0, 91, 5)),
    ("Ls", ls, np.arange(0, 361, 30)),
]:
    k, _ = np.histogram(values[lab == 1], bins=edges)
    n, _ = np.histogram(values, bins=edges)
    c, lo, hi = wilson(k, n)
    for i in range(len(k)):
        rows.append({
            "variable": name, "bin_lo": edges[i], "bin_hi": edges[i + 1],
            "n_classified": int(n[i]), "n_photoelectron": int(k[i]),
            "occurrence_rate": float(c[i]) if n[i] else np.nan,
            "ci_low": float(lo[i]) if n[i] else np.nan,
            "ci_high": float(hi[i]) if n[i] else np.nan,
        })
pd.DataFrame(rows).to_csv(STATS / "occurrence_profiles.csv", index=False, encoding="utf-8-sig")

# ---------- 6. 与旧模型的一致性 ----------
old = pred["prediction"].astype(int)
agree = pd.crosstab(pd.Series(lab, name="RBF-SVM"), pd.Series(old, name="库内旧模型"))
agree.to_csv(STATS / "agreement_with_old_model.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(4.6, 4.0))
ax.imshow(agree.values, cmap="Greens")
for i in range(agree.shape[0]):
    for j in range(agree.shape[1]):
        ax.text(j, i, f"{agree.values[i, j]:,}", ha="center", va="center",
                color="white" if agree.values[i, j] > agree.values.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(agree.columns); ax.set_yticklabels(agree.index)
ax.set_xlabel("库内旧模型 prediction"); ax.set_ylabel("RBF-SVM prediction")
ax.set_title("2017 可分类样本：新旧模型一致性")
fig.tight_layout()
fig.savefig(FIG / "fig_agreement_old_model.png")
plt.close(fig)

print("figures saved to", FIG)
