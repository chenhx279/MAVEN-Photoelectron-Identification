# -*- coding: utf-8 -*-
"""生成误分类示例图与实验报告（Word）。"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

PROJ = Path(__file__).resolve().parents[1]
OUT = PROJ / "outputs"
FIG = OUT / "figures"
DATA_NPZ = PROJ / "data" / "swea26_seed42.npz"
if not DATA_NPZ.exists():
    DATA_NPZ = Path(r"D:\课程与比赛材料\课程\人工智能导论\大作业\dataset\swea26_seed42.npz")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130


# ---------- 误分类示例图 ----------
def case_figure():
    d = np.load(DATA_NPZ)
    energy = d["energy_eV"].astype(float)
    order = np.argsort(energy)
    cases = pd.read_csv(OUT / "misclassified_cases.csv")
    feat_cols = [c for c in cases.columns if c.startswith("E")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    for ax, (_, row) in zip(axes.ravel(), cases.iterrows()):
        vals = row[feat_cols].values.astype(float)
        ax.plot(energy[order], vals[order], "o-", ms=3, lw=1.2)
        kind = "假阳性 FP（真非光电子→判光电子）" if row["case_type"] == "FP" else "假阴性 FN（真光电子→判非光电子）"
        ax.set_title(f"{kind}\ntest_index={int(row['test_index'])}", fontsize=9)
        ax.grid(alpha=0.3)
    axes[0, 0].set_xscale("log")
    for ax in axes.ravel():
        ax.set_xlabel("能量 (eV)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$|\log_{10} J|$")
    fig.suptitle("RBF-SVM 测试集误分类案例能谱")
    fig.tight_layout()
    fig.savefig(FIG / "fig_misclassified_cases.png")
    plt.close(fig)


# ---------- Word 报告 ----------
def set_cell_text(cell, text):
    cell.text = str(text)
    for p in cell.paragraphs:
        for r in p.runs:
            r.font.size = Pt(9)


def add_table(doc, headers, rows, widths=None):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(headers):
        set_cell_text(t.rows[0].cells[i], h)
        for r in t.rows[0].cells[i].paragraphs[0].runs:
            r.font.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            set_cell_text(cells[i], v)
    if widths:
        for i, w in enumerate(widths):
            for row in t.rows:
                row.cells[i].width = Cm(w)
    return t


def add_figure(doc, path, caption, width_cm=15.0):
    doc.add_picture(str(path), width=Cm(width_cm))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph(caption)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for r in p.runs:
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def build_docx():
    cmp_df = pd.read_csv(OUT / "metrics" / "svm_param_comparison_val.csv")
    test_row = pd.read_csv(OUT / "metrics" / "final_test_metrics.csv").iloc[0]
    year = json.loads((OUT / "predictions" / "year_summary.json").read_text(encoding="utf-8"))

    doc = Document()
    section = doc.sections[0]
    section.left_margin = section.right_margin = Cm(2.2)
    section.top_margin = section.bottom_margin = Cm(2.2)

    # 字体设置
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    for sname in ["Title", "Heading 1", "Heading 2"]:
        st = doc.styles[sname]
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")

    title = doc.add_heading("MAVEN SWEA 光电子能谱识别：RBF-SVM 二分类实验报告", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph("人工智能导论大作业 · 结果汇总")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_heading("1  实验目标与数据", level=1)
    doc.add_paragraph(
        "目标：对 MAVEN SWEA 电子能谱做近 0° 方向的光电子（PHE）/非光电子（nPHE）二分类，"
        "比较 RBF-SVM 的 C 与 γ 两组超参数，并给出测试集指标与 2017 年全量数据的空间统计。"
    )
    doc.add_paragraph(
        "训练数据为 SWEA_training.h5 构建的 26 能道数据集（10–200 eV，能量降序）。原始 28,529 条光电子/非光电子"
        "标注谱（13,095 : 15,434），在 26 维上精确去重删除 2,539 条后剩 25,990 条（11,182 : 14,808，光电子占 43.0%），"
        "按标签分层以 70%/15%/15% 划分为 train/val/test（seed=42）：train 18,192、val 3,899、test 3,899。"
        "特征已为 |log10 J|，不再取对数；缺测为 NaN，中位数插补只在训练折拟合。"
    )
    doc.add_paragraph(
        "2017 年全量库 SWEA_2017_PA0_below1000km.h5 共 356 天、2,130,169 条 64 能道谱，"
        "为线性通量，需按能量轴对齐取 26 道后做 |log10 J| 变换（非正/缺测→NaN）。"
    )

    doc.add_heading("2  方法", level=1)
    doc.add_paragraph(
        "预处理与模型封装在同一个 Pipeline 中：SimpleImputer(strategy='median') → StandardScaler → "
        "SVC(kernel='rbf')。超参数网格为 C∈{1, 10}、γ∈{scale, 0.1}，共 4 组；在验证集上以 Macro-F1 为主指标选型，"
        "选中后把 train 与 val 合并重训，test 只在最后评估一次。"
    )
    doc.add_paragraph(
        "评价指标：准确率、光电子精确率与召回率、Macro-F1、混淆矩阵。类别比例 43:57 接近平衡，"
        "但仍以 Macro-F1 为主，并单独报告光电子召回率（漏检更值得关注）。"
    )

    doc.add_heading("3  RBF-SVM 训练与验证结果", level=1)
    rows = []
    for _, r in cmp_df.iterrows():
        rows.append([
            f"C={r['C']:g}, γ={r['gamma']}",
            f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}",
            f"{r['precision_photoelectron']:.4f}", f"{r['recall_photoelectron']:.4f}",
            f"{int(r['n_support_vectors'])}", f"{r['fit_seconds']:.1f}",
        ])
    add_table(
        doc,
        ["超参数", "准确率", "Macro-F1", "光电子精确率", "光电子召回率", "支持向量数", "拟合时间/s"],
        rows,
        widths=[3.2, 1.9, 2.0, 2.5, 2.5, 2.0, 1.8],
    )
    doc.add_paragraph("表 1  RBF-SVM 四组超参数在验证集上的表现（按验证集 Macro-F1 降序）。")
    doc.add_paragraph(
        "C=10, γ=0.1 的验证集 Macro-F1 最高（0.9945），因此被选为最终模型。相比 γ=scale，"
        "固定 γ=0.1 略优；C 从 1 增至 10 也带来小幅提升，说明在本数据上适当放宽间隔惩罚、"
        "并使用较窄的 RBF 核宽度更有利。四组差异都在 0.003 以内，模型对超参数不敏感。"
    )
    add_figure(doc, FIG / "fig_param_comparison.png", "图 1  RBF-SVM 四组超参数的验证集指标对比。", 14.5)

    doc.add_heading("4  最终测试集结果", level=1)
    doc.add_paragraph(
        f"用 C={test_row['C']:g}、γ={test_row['gamma']} 在合并后的 train+val（{int(test_row['n_train'])} 条）"
        f"上重训，在 test（{int(test_row['n_test'])} 条）上得到："
        f"准确率 {test_row['accuracy']:.4f}，Macro-F1 {test_row['macro_f1']:.4f}，"
        f"光电子精确率 {test_row['precision_photoelectron']:.4f}，光电子召回率 {test_row['recall_photoelectron']:.4f}，"
        f"非光电子精确率 {test_row['precision_nonphotoelectron']:.4f}、召回率 {test_row['recall_nonphotoelectron']:.4f}。"
    )
    add_table(
        doc,
        ["指标", "数值"],
        [
            ["准确率 Accuracy", f"{test_row['accuracy']:.4f}"],
            ["Macro-F1", f"{test_row['macro_f1']:.4f}"],
            ["光电子精确率 Precision", f"{test_row['precision_photoelectron']:.4f}"],
            ["光电子召回率 Recall", f"{test_row['recall_photoelectron']:.4f}"],
            ["非光电子精确率 / 召回率",
             f"{test_row['precision_nonphotoelectron']:.4f} / {test_row['recall_nonphotoelectron']:.4f}"],
            ["混淆矩阵 TN / FP / FN / TP",
             f"{int(test_row['tn'])} / {int(test_row['fp'])} / {int(test_row['fn'])} / {int(test_row['tp'])}"],
        ],
        widths=[7.0, 6.0],
    )
    doc.add_paragraph("表 2  最终模型在独立测试集上的指标。")
    add_figure(doc, FIG / "fig_confusion_matrix.png", "图 2  测试集混淆矩阵。", 11.5)
    doc.add_paragraph(
        "测试集 3,899 条中仅 7 条误分（2 个假阳性、5 个假阴性），漏检较少。误分类样例见 outputs/misclassified_cases.csv，"
        "图 3 给出其中 2 个 FP 与 2 个 FN 的能谱：这些谱在 He-II 峰或 60–70 eV 拐点处的特征较弱或缺失，"
        "与训练集中典型光电子谱有一定形态差异。"
    )
    add_figure(doc, FIG / "fig_misclassified_cases.png", "图 3  测试集误分类案例能谱（2 FP + 2 FN）。", 14.5)
    add_figure(doc, FIG / "fig_spectra_examples.png", "图 4  测试集两类能谱的中位数与四分位区间；光电子在 19–27 eV 有 He-II 峰、60–70 eV 下降更陡。", 14.5)

    doc.add_heading("5  2017 年全量推理与空间分布", level=1)
    doc.add_paragraph(
        "对 356 天逐日读取 flux，按能量轴对齐取 26 道，执行 quality==2、binning==1、代表性 PA 有效、"
        "26 道有效比例≥80% 的清洗规则。结果与库内记录的统计一致：总记录 2,130,169 条，"
        f"可分类 {year['n_classified']:,} 条（{year['classification_fraction']:.2%}），"
        f"其中 RBF-SVM 判为光电子 {year['n_photoelectron']:,} 条，发生率为 {year['photoelectron_rate']:.2%}。"
        f"库内旧模型 prediction==-1 为 {year['old_model_prediction_minus1']:,} 条，"
        "正好对应被清洗掉的不可分类样本。"
    )
    doc.add_paragraph(
        f"在可分类样本上，RBF-SVM 与库内旧模型的分类一致率为 {year['agreement_with_old_model_on_classified']:.2%}，"
        "说明两者给出的总体分布高度接近；差异主要体现在少量边界谱上。"
    )
    add_figure(doc, FIG / "fig_height_sza_occurrence.png", "图 5  光电子发生率随高度与太阳天顶角 SZA 的二维分布（白虚线为 EUV 晨昏线）。", 15.0)
    doc.add_paragraph(
        "图 5 显示：发生率随高度升高而降低（100–150 km 约 0.7–0.8，600 km 以上低于 0.2）；"
        "日侧（SZA<90°）整体高于夜侧，且夜侧随 SZA 增大迅速下降；低高度、近日侧区域是光电子出现概率最高的区域。"
    )
    add_figure(doc, FIG / "fig_height_sza_counts.png", "图 6  高度–SZA 网格内的可分类样本数（对数色标），用于判断统计量是否有足够的样本支撑。", 15.0)
    add_figure(doc, FIG / "fig_occurrence_profiles.png", "图 7  发生率随 SZA、高度、PA、Ls 的边际剖面（Wilson 95% 置信区间，仅显示 n≥30 的箱）。", 15.5)
    doc.add_paragraph(
        "边际剖面中，发生率随高度单调下降；随 SZA 在 45–90° 附近较高、夜侧降低；随 PA 在 35° 以内近似平坦、"
        "之后下降；随 Ls 在年初和年末较高。注意边际剖面混合了高度等协变量：SZA<30° 的样本多位于高高度，"
        "因此其边际发生率反而低于 45–90° 区间，二维分布（图 5）更可靠。"
    )

    doc.add_heading("6  结论与局限", level=1)
    doc.add_paragraph(
        "RBF-SVM 在该 26 能道可去重数据集上表现很好：验证集 Macro-F1 0.9945，测试集 Macro-F1 0.9982，"
        "光电子召回率 0.9970，说明 He-II 峰与光电子膝两类谱形特征可被有效区分。"
        "2017 年全量外推得到的光电子发生率 31.4% 与库内旧模型约 30.2% 接近，高度、SZA 分布趋势与既有认识一致。"
    )
    doc.add_paragraph("局限：")
    for txt in [
        "训练集是方向平均谱，而 2017 推理集是单方向（近 0°）谱，存在域差异；模型在真实观测上可能偏乐观或出现系统性偏差。",
        "训练集没有时间/轨道信息，随机分层划分可能让同一轨道的样本跨 train/test，测试指标偏乐观。",
        "仅实现 PPT 中的 RBF-SVM，未加入论文中的 PP/DP 物理校准；夜侧/晨昏线附近的假阳性仍需人工或物理规则复核。",
        "论文使用 31 个 200 eV 以下能道与二阶多项式核，本实验按课程要求使用 26 能道与 RBF 核，两者指标不可直接等同。",
    ]:
        doc.add_paragraph(txt, style="List Bullet")

    doc.add_heading("7  复现方式", level=1)
    doc.add_paragraph("项目目录：")
    for txt in [
        "src/train_svm.py —— 读取 swea26_seed42.npz，运行 4 组超参数比较、选型、测试集评估，输出指标与模型。",
        "src/infer_year.py —— 对 2017 年 HDF5 逐日推理，输出 classified_rows.npz 与年度汇总。",
        "src/make_figures.py —— 生成参数对比、混淆矩阵、能谱示例、高度–SZA 分布等图与统计表。",
        "src/make_report.py —— 生成本报告与误分类示例图。",
    ]:
        doc.add_paragraph(txt, style="List Bullet")
    doc.add_paragraph(
        "运行环境：Python 3.12.14、numpy 2.3.5、pandas 3.0.1、scikit-learn 1.10.0、h5py 3.16.0、"
        "matplotlib 3.11.2、python-docx 1.2.0。按 train_svm.py → infer_year.py → make_figures.py → make_report.py 顺序运行即可从原始数据复现全部结果。"
    )

    out_path = PROJ / "实验报告_RBF-SVM光电子分类.docx"
    doc.save(out_path)
    print("saved", out_path)


if __name__ == "__main__":
    case_figure()
    build_docx()
