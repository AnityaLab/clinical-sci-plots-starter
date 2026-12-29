# Clinical SCI Plots Starter (300 DPI · Lancet / NEJM / JAMA / Nature Medicine Style)

**临床 SCI 统计可视化离线 Python 出版级绘图 · 3 套核心免费体验版**

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Zero R / lifelines](https://img.shields.io/badge/Dependencies-Pure%20NumPy%2FSciPy%2FMatplotlib-11557C)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Full 15-Script Pack](https://img.shields.io/badge/%E5%AE%8C%E6%95%B4%E7%89%88%2015%20%E5%A5%97%E4%B8%B4%E5%BA%8A%E7%BB%98%E5%9B%BE-%C2%A579%20mbd.pub-orange)](https://mbd.pub/o/bread/YZaZm55xaw==)

> **免费本地实测，满意再升级完整版 | Try Free Offline, Upgrade Anytime**
>
> - **中文**：本开源体验仓库由 **无常 / AnityaLab** 出品，精选《**临床 SCI 统计可视化 15 套离线 Python 出版级源码包**》中最常用的 **3 套核心脚本**（基线特征 Table 1、Kaplan-Meier 生存曲线 + 风险人数表、多因素 Cox 比例风险回归森林图），**零 `R` / 零 `lifelines` 依赖**，仅用标准 `numpy / scipy / pandas / matplotlib` 即可 100% 本地离线一键导出 **300 DPI PNG + 可编辑矢量 PDF + SVG**。
>   👉 **获取完整 15 套临床 SCI 绘图源码包 + 一键批跑 + 英文 Methods 写法模板（¥79）**：[**点击前往面包多 (mbd.pub) 获取完整版 →**](https://mbd.pub/o/bread/YZaZm55xaw==)
> - **English**: Created by **Zhiyang Guo (无常 / AnityaLab)**, this free starter kit includes **3 standalone publication-grade clinical biostatistics scripts** (Table 1 baseline characteristics, Kaplan-Meier survival curve with aligned number-at-risk table, and multivariate Cox proportional hazards forest plot) built on pure `numpy / scipy / pandas / matplotlib` — zero `R` or `lifelines` required, 100% offline, exporting **300 DPI PNG + vector-editable PDF + SVG**.
>   👉 **Get the Full 15-Script Clinical SCI Pack + Batch Runner + Methods Template (¥79)**: [**Full 15-Script Pack on mbd.pub →**](https://mbd.pub/o/bread/YZaZm55xaw==)

---

## Full 15-Script Gallery Preview / 完整版 15 套临床 SCI 成图总览

![Full 15-Script Clinical SCI Visualization Gallery](assets/preview_sheet_300dpi.png)

*(Scripts `01`, `02`, `03` in the top row are included free in this repository; scripts `04`–`15` are available in the [Full 15-Script Pack on mbd.pub](https://mbd.pub/o/bread/YZaZm55xaw==).)*

---

## What's Included in This Free Starter / 免费体验版包含内容

| File / 文件 | Description / 核心功能 |
| :--- | :--- |
| `01_table1_baseline.py` | **Baseline Characteristics Table 1**: Welch *t*-test (mean ± SD), Mann-Whitney *U* (median [IQR]), Pearson $\chi^2$ / Fisher exact test, absolute SMD (highlighting \|SMD\| ≥ 0.10), exporting CSV + Markdown + 300 DPI Lancet three-line table (`PNG / PDF / SVG`). |
| `02_kaplan_meier_at_risk.py` | **Kaplan-Meier Survival Curve**: Exact KM estimator + 95% Greenwood log-log CI bands + censored ticks + Mantel-Haenszel log-rank test + unadjusted Cox HR (95% CI) + median OS + aligned **Number-at-Risk** table. |
| `03_cox_multivariate_forest.py` | **Multivariate Cox PH Forest Plot**: Newton-Raphson Breslow MLE Cox regression with Harrell's C-index, log-scale adjusted HR (95% CI), significance coloring, and publication table columns (`CSV + PNG / PDF / SVG`). |
| `clinical_style.py` | Built-in **Lancet / NEJM / JAMA / Nature Medicine** journal color palettes, editable vector typography (`pdf.fonttype=42`, `svg.fonttype="none"`), and pure NumPy/SciPy biostatistics engine. |
| `sample_data/clinical_cohort.csv` | Reproducible 100% synthetic de-identified clinical demonstration cohort ($N = 640$) + `generate_clinical_data.py`. |
| `verify_env.py` | One-command local environment & font self-check. |

---

## Quick Start (2 Steps) / 2 步本地离线运行

```bash
# 1. Install minimal dependencies & verify environment
pip install -r requirements.txt
python3 verify_env.py

# 2. Run all 3 free clinical SCI templates (outputs saved to ./outputs/)
python3 01_table1_baseline.py
python3 02_kaplan_meier_at_risk.py
python3 03_cox_multivariate_forest.py
```

All generated 300 DPI `.png`, editable vector `.pdf` (Illustrator-ready), `.svg`, and `.csv` / `.md` tables appear automatically under `./outputs/`.

### Switching Journal Palettes / 一行切换四大顶刊色卡

Change `cs.apply_clinical_style("lancet")` to `"nejm"`, `"jama"`, or `"nature_med"` in any script to switch color schemes instantly.

---

## Upgrade to the Full 15-Script Clinical SCI Pack (¥79) / 升级完整版 15 套临床 SCI 源码包

👉 **[立即前往面包多获取完整 15 套临床 SCI 源码包（¥79）](https://mbd.pub/o/bread/YZaZm55xaw==)** | **[Get Full 15-Script Pack on mbd.pub (¥79)](https://mbd.pub/o/bread/YZaZm55xaw==)**

| # | Script in Full Pack / 完整版新增 12 套高频临床脚本 | Key Statistical & Visual Features / 核心统计与视觉特性 |
| :---: | :--- | :--- |
| 04 | `04_nomogram_calibration.py` | Prognostic clinical **Nomogram** + Bootstrap ($B=200$) calibration curve + Brier score |
| 05 | `05_roc_auc_delong.py` | Multi-model **ROC** curves + Youden optimal cutoff + pairwise **DeLong test** |
| 06 | `06_decision_curve_dca.py` | Clinical **Decision Curve Analysis (DCA)** net benefit across threshold probabilities |
| 07 | `07_rcs_nonlinear_spline.py` | 4-knot **Restricted Cubic Spline (RCS)** nonlinear dose-response curve + Wald tests |
| 08 | `08_psm_love_plot.py` | 1:1 nearest-neighbor **Propensity Score Matching (PSM)** covariate balance **Love Plot** |
| 09 | `09_subgroup_interaction_forest.py` | Stratified **Subgroup Analysis Forest Plot** with *P*-for-interaction column |
| 10 | `10_volcano_deg.py` | Differential gene expression **Volcano Plot** with non-overlapping smart gene annotations |
| 11 | `11_go_kegg_enrichment_bubble.py` | Multi-facet **GO (BP/CC/MF) & KEGG** pathway enrichment bubble chart |
| 12 | `12_bland_altman_agreement.py` | **Bland-Altman** assay method agreement plot (mean bias ± 1.96 SD LoA) |
| 13 | `13_oncology_waterfall.py` | **Oncology Response Waterfall Plot** with RECIST v1.1 thresholds (-30% PR / +20% PD) |
| 14 | `14_patient_flow_sankey.py` | Clinical pathway & outcome **Sankey Diagram** (pure Matplotlib Bezier ribbons) |
| 15 | `15_clinical_corr_heatmap.py` | Split-triangle **Biomarker Correlation Matrix** (exact Spearman $r$ + significance stars + bubbles) |
| + | **Engineering & Paper Bundle** | `run_all.py` one-click batch runner + `FAQ与排错指南.md` + SCI *Materials and Methods* English writing template |

---

## Compliance & Data Privacy / 合规与数据隐私声明

- `sample_data/clinical_cohort.csv` is **100% computer-simulated synthetic data** containing zero real patient, hospital, or clinical trial records.
- All computations run **100% locally offline** with zero data upload. Replace `sample_data/clinical_cohort.csv` with your own ethics-approved, de-identified clinical research dataset before academic submission.

---

## Author & More Starter Kits / 作者与更多开源体验包

- **Author / Brand**: Zhiyang Guo（无常 / AnityaLab）
- **Official Site**: [https://anitya.fun](https://anitya.fun)
- **Creator Storefront (面包多小店)**: [https://mbd.pub/o/anityalab](https://mbd.pub/o/anityalab)
- **More Free Starters**:
  - 🤖 [**dify-n8n-enterprise-workflows-starter**](https://github.com/AnityaLab/dify-n8n-enterprise-workflows-starter) — Enterprise Dify + n8n automation workflows starter (KPI anomaly alerting + anti-hallucination RAG guardrail)
  - 📈 [**sci-plot-templates-starter**](https://github.com/AnityaLab/sci-plot-templates-starter) — Nature / Science / Cell 300 DPI general scientific plotting starter
  - 🧪 [**playwright-e2e-scaffolds-starter**](https://github.com/AnityaLab/playwright-e2e-scaffolds-starter) — Python + Playwright E2E testing & QA automation starter
  - 📊 [**excel-pdf-offline-toolbox-starter**](https://github.com/AnityaLab/excel-pdf-offline-toolbox-starter) — 100% offline local Python Excel & PDF automation starter

## License

MIT License — see [LICENSE](LICENSE).
