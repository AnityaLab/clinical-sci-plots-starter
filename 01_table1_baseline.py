# -*- coding: utf-8 -*-
"""
Script 01: Automated Baseline Characteristics Table 1
Exports:
  - outputs/01_table1_baseline.csv
  - outputs/01_table1_baseline.md
  - outputs/01_table1_baseline.{png,pdf,svg} (300 DPI Lancet-style three-line table)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
if not (ROOT / "clinical_style.py").exists():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import clinical_style as cs


def smd_continuous(x0, x1):
    m0, m1 = np.mean(x0), np.mean(x1)
    s0, s1 = np.var(x0, ddof=1), np.var(x1, ddof=1)
    pooled = np.sqrt(0.5 * (s0 + s1))
    return abs(m1 - m0) / pooled if pooled > 1e-12 else 0.0


def smd_binary(p0, p1):
    denom = np.sqrt(0.5 * (p0 * (1 - p0) + p1 * (1 - p1)))
    return abs(p1 - p0) / denom if denom > 1e-12 else 0.0


def fmt_mean_sd(x):
    return f"{np.mean(x):.1f} ± {np.std(x, ddof=1):.1f}"


def fmt_median_iqr(x):
    q25, q50, q75 = np.percentile(x, [25, 50, 75])
    return f"{q50:.1f} [{q25:.1f}, {q75:.1f}]"


def fmt_n_pct(count, total):
    return f"{count} ({100.0 * count / total:.1f}%)"


def build_table1(df):
    g0 = df[df["treat_bin"] == 0]
    g1 = df[df["treat_bin"] == 1]
    n_all, n0, n1 = len(df), len(g0), len(g1)

    rows = []

    # Continuous - Normally distributed (Mean ± SD, Welch's t-test)
    normal_vars = [
        ("age", "Age, years, mean ± SD"),
        ("bmi", "BMI, kg/m², mean ± SD"),
        ("biomarker_score", "Biomarker score, mean ± SD"),
        ("albumin_g_L", "Serum albumin, g/L, mean ± SD"),
        ("egfr_ml_min", "eGFR, mL/min/1.73m², mean ± SD"),
    ]
    for col, label in normal_vars:
        _, p = stats.ttest_ind(g0[col], g1[col], equal_var=False)
        smd = smd_continuous(g0[col], g1[col])
        rows.append({
            "Characteristic": label,
            f"Overall (N={n_all})": fmt_mean_sd(df[col]),
            f"Standard Care (n={n0})": fmt_mean_sd(g0[col]),
            f"Targeted Therapy (n={n1})": fmt_mean_sd(g1[col]),
            "P value": cs.format_p(p),
            "SMD": f"{smd:.3f}",
            "_smd_val": smd,
            "_indent": False,
        })

    # Continuous - Skewed (Median [IQR], Mann-Whitney U)
    skewed_vars = [
        ("crp_mg_L", "CRP, mg/L, median [IQR]"),
        ("nlr", "NLR, median [IQR]"),
        ("ldh_U_L", "LDH, U/L, median [IQR]"),
        ("cea_ng_mL", "CEA, ng/mL, median [IQR]"),
    ]
    for col, label in skewed_vars:
        _, p = stats.mannwhitneyu(g0[col], g1[col], alternative="two-sided")
        smd = smd_continuous(np.log1p(g0[col]), np.log1p(g1[col]))
        rows.append({
            "Characteristic": label,
            f"Overall (N={n_all})": fmt_median_iqr(df[col]),
            f"Standard Care (n={n0})": fmt_median_iqr(g0[col]),
            f"Targeted Therapy (n={n1})": fmt_median_iqr(g1[col]),
            "P value": cs.format_p(p),
            "SMD": f"{smd:.3f}",
            "_smd_val": smd,
            "_indent": False,
        })

    # Binary categorical variables (Chi-square or Fisher exact)
    binary_specs = [
        ("sex", "Male", "Male sex, n (%)"),
        ("smoking", "Former/Current", "Former or current smoker, n (%)"),
        ("ecog_ps", 1, "ECOG PS ≥ 1, n (%)"),
        ("hypertension", 1, "Hypertension, n (%)"),
        ("diabetes", 1, "Diabetes mellitus, n (%)"),
    ]
    for col, pos_val, label in binary_specs:
        c_all = int((df[col] == pos_val).sum())
        c0 = int((g0[col] == pos_val).sum())
        c1 = int((g1[col] == pos_val).sum())
        table = np.array([[c0, n0 - c0], [c1, n1 - c1]])
        _, p_chi, _, expected = stats.chi2_contingency(table, correction=False)
        if np.any(expected < 5):
            _, p = stats.fisher_exact(table)
        else:
            p = p_chi
        smd = smd_binary(c0 / n0, c1 / n1)
        rows.append({
            "Characteristic": label,
            f"Overall (N={n_all})": fmt_n_pct(c_all, n_all),
            f"Standard Care (n={n0})": fmt_n_pct(c0, n0),
            f"Targeted Therapy (n={n1})": fmt_n_pct(c1, n1),
            "P value": cs.format_p(p),
            "SMD": f"{smd:.3f}",
            "_smd_val": smd,
            "_indent": False,
        })

    # Multi-level categorical: Tumor Stage
    stages = ["Stage I-II", "Stage III", "Stage IV"]
    cont = np.array([[(g0["tumor_stage"] == s).sum(), (g1["tumor_stage"] == s).sum()] for s in stages])
    _, p_stage, _, _ = stats.chi2_contingency(cont, correction=False)
    p0_vec = np.array([(g0["tumor_stage"] == s).mean() for s in stages])
    p1_vec = np.array([(g1["tumor_stage"] == s).mean() for s in stages])
    smd_stage = float(max(smd_binary(a, b) for a, b in zip(p0_vec, p1_vec)))

    rows.append({
        "Characteristic": "Tumor stage, n (%)",
        f"Overall (N={n_all})": "",
        f"Standard Care (n={n0})": "",
        f"Targeted Therapy (n={n1})": "",
        "P value": cs.format_p(p_stage),
        "SMD": f"{smd_stage:.3f}",
        "_smd_val": smd_stage,
        "_indent": False,
    })
    for s in stages:
        rows.append({
            "Characteristic": f"    {s}",
            f"Overall (N={n_all})": fmt_n_pct(int((df["tumor_stage"] == s).sum()), n_all),
            f"Standard Care (n={n0})": fmt_n_pct(int((g0["tumor_stage"] == s).sum()), n0),
            f"Targeted Therapy (n={n1})": fmt_n_pct(int((g1["tumor_stage"] == s).sum()), n1),
            "P value": "",
            "SMD": "",
            "_smd_val": 0.0,
            "_indent": True,
        })

    return pd.DataFrame(rows)


def render_table1_figure(t1_df, out_dir):
    cs.apply_clinical_style("lancet", base_fontsize=9.0)
    cols = [c for c in t1_df.columns if not c.startswith("_")]
    n_rows = len(t1_df)

    fig_h = 1.65 + 0.34 * n_rows
    fig, ax = plt.subplots(figsize=(11.4, fig_h))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, n_rows + 2.4)
    ax.axis("off")

    # Title block
    ax.text(
        0.0, n_rows + 2.15,
        "Table 1. Baseline Demographic and Clinical Characteristics of the Study Cohort",
        fontsize=12.5, fontweight="bold", color=cs.INK_DARK, va="top", ha="left",
    )
    ax.text(
        0.0, n_rows + 1.52,
        "Synthetic demonstration cohort stratified by treatment arm (SMD > 0.10 highlighted for pre-matching imbalance)",
        fontsize=8.6, color=cs.INK_MID, va="top", ha="left",
    )

    col_x = [0.005, 0.37, 0.55, 0.74, 0.895, 0.992]
    aligns = ["left", "right", "right", "right", "right", "right"]

    # Header bar
    header_y = n_rows + 0.58
    ax.plot([0.0, 1.0], [n_rows + 1.02, n_rows + 1.02], color=cs.INK_DARK, lw=1.6)
    ax.plot([0.0, 1.0], [n_rows + 0.08, n_rows + 0.08], color=cs.INK_DARK, lw=0.95)
    for x, ha, col_name in zip(col_x, aligns, cols):
        ax.text(x, header_y, col_name, fontsize=9.0, fontweight="bold",
                color=cs.INK_DARK, va="center", ha=ha)

    # Data rows
    for i, row in t1_df.iterrows():
        y = n_rows - 0.45 - i
        if i % 2 == 1:
            ax.axhspan(y - 0.48, y + 0.48, xmin=0.0, xmax=1.0, color="#F6F8FB", zorder=0)
        for j, (x, ha, col_name) in enumerate(zip(col_x, aligns, cols)):
            val = str(row[col_name])
            weight = "normal"
            color = cs.INK_DARK
            if col_name == "Characteristic" and not row["_indent"] and row["P value"] != "" and row[cols[1]] == "":
                weight = "semibold"
            if col_name == "P value" and (val == "<0.001" or (val != "" and float(val) < 0.05)):
                weight = "bold"
                color = "#00468B"
            if col_name == "SMD" and row["_smd_val"] >= 0.10:
                weight = "bold"
                color = "#C0392B"
            ax.text(x, y, val, fontsize=8.6, fontweight=weight, color=color, va="center", ha=ha)

    # Bottom rule + footnote
    ax.plot([0.0, 1.0], [0.08, 0.08], color=cs.INK_DARK, lw=1.6)
    ax.text(
        0.0, -0.25,
        "Abbreviations: BMI, body mass index; CRP, C-reactive protein; NLR, neutrophil-to-lymphocyte ratio; LDH, lactate dehydrogenase; "
        "CEA, carcinoembryonic antigen; ECOG PS, Eastern Cooperative Oncology Group performance status; SMD, standardized mean difference.\n"
        "Tests: Welch t-test for mean ± SD, Mann-Whitney U test for median [IQR], Pearson χ² or Fisher exact test for categorical variables. "
        "Data shown are synthetic de-identified values for code template demonstration.",
        fontsize=7.4, color=cs.INK_MID, va="top", ha="left", linespacing=1.35,
    )

    return cs.save_clinical_figure(fig, "01_table1_baseline", out_dir)


def main():
    df = pd.read_csv(cs.get_sample_data_path(__file__, "clinical_cohort.csv"))
    out_dir = cs.get_output_dir(__file__)

    t1 = build_table1(df)
    pub_cols = [c for c in t1.columns if not c.startswith("_")]
    t1_clean = t1[pub_cols]

    # Save CSV and Markdown
    t1_clean.to_csv(out_dir / "01_table1_baseline.csv", index=False)
    md_lines = [
        "| " + " | ".join(pub_cols) + " |",
        "| " + " | ".join(["---"] + ["---:"] * (len(pub_cols) - 1)) + " |",
    ]
    for _, r in t1_clean.iterrows():
        md_lines.append("| " + " | ".join(str(r[c]) for c in pub_cols) + " |")
    (out_dir / "01_table1_baseline.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Render publication-ready figure
    render_table1_figure(t1, out_dir)
    print(f"[01] Table 1 saved (CSV, MD, PNG/PDF/SVG) -> {out_dir}")


if __name__ == "__main__":
    main()
