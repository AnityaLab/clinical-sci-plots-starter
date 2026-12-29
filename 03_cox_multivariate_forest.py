# -*- coding: utf-8 -*-
"""
Script 03: Multivariate Cox Proportional Hazards Forest Plot
Exports:
  - outputs/03_cox_multivariate_forest.csv
  - outputs/03_cox_multivariate_forest.{png,pdf,svg}
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

ROOT = Path(__file__).resolve().parent
if not (ROOT / "clinical_style.py").exists():
    ROOT = ROOT.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import clinical_style as cs


def main():
    colors = cs.apply_clinical_style("lancet", base_fontsize=9.2)
    df = pd.read_csv(cs.get_sample_data_path(__file__, "clinical_cohort.csv"))
    out_dir = cs.get_output_dir(__file__)

    features = [
        ("Targeted Therapy (vs Standard)", df["treat_bin"].values),
        ("Age (per 10-year increase)", df["age"].values / 10.0),
        ("Male Sex (vs Female)", (df["sex"] == "Male").astype(float).values),
        ("Smoking (Former/Current)", (df["smoking"] == "Former/Current").astype(float).values),
        ("ECOG PS ≥ 1 (vs 0)", df["ecog_ps"].values.astype(float)),
        ("Stage III (vs Stage I–II)", (df["tumor_stage"] == "Stage III").astype(float).values),
        ("Stage IV (vs Stage I–II)", (df["tumor_stage"] == "Stage IV").astype(float).values),
        ("Biomarker Score (per 10 units)", df["biomarker_score"].values / 10.0),
        ("Serum Albumin (per 5 g/L)", df["albumin_g_L"].values / 5.0),
    ]
    names = [f[0] for f in features]
    X = np.column_stack([f[1] for f in features])

    cox = cs.fit_cox_ph(df["followup_months"], df["event_os"], X)

    res_df = pd.DataFrame({
        "Variable": names,
        "HR": np.round(cox["hr"], 3),
        "CI_Low": np.round(cox["ci_low"], 3),
        "CI_High": np.round(cox["ci_high"], 3),
        "P_value": [cs.format_p(p) for p in cox["p_value"]],
        "p_raw": cox["p_value"],
    })
    res_df.drop(columns=["p_raw"]).to_csv(out_dir / "03_cox_multivariate_forest.csv", index=False)

    n_vars = len(res_df)
    y_pos = np.arange(n_vars)[::-1]

    fig = plt.figure(figsize=(10.8, 5.8))
    gs = GridSpec(1, 3, width_ratios=[1.55, 1.55, 1.05], wspace=0.05)
    ax_left = fig.add_subplot(gs[0])
    ax_mid = fig.add_subplot(gs[1])
    ax_right = fig.add_subplot(gs[2])

    for ax in (ax_left, ax_right):
        ax.set_ylim(-0.8, n_vars + 0.3)
        ax.set_xlim(0, 1)
        ax.axis("off")

    ax_mid.set_ylim(-0.8, n_vars + 0.3)
    ax_mid.set_xscale("log")
    ax_mid.set_xlim(0.28, 4.6)
    ax_mid.set_xticks([0.3, 0.5, 1.0, 2.0, 4.0])
    ax_mid.set_xticklabels(["0.3", "0.5", "1.0", "2.0", "4.0"])
    ax_mid.set_yticks([])
    ax_mid.spines["left"].set_visible(False)
    ax_mid.axvline(1.0, color=cs.INK_DARK, ls="--", lw=1.0, alpha=0.85, zorder=1)
    ax_mid.set_xlabel("Adjusted Hazard Ratio (95% CI, log scale)", labelpad=6)

    # Column headers
    header_y = n_vars - 0.12
    ax_left.text(0.02, header_y, "Prognostic Factor", fontsize=9.5, fontweight="bold", color=cs.INK_DARK, va="center")
    ax_mid.text(1.0, header_y, "Hazard Ratio (95% CI)", fontsize=9.5, fontweight="bold", color=cs.INK_DARK, va="center", ha="center")
    ax_right.text(0.04, header_y, "HR (95% CI)", fontsize=9.5, fontweight="bold", color=cs.INK_DARK, va="center")
    ax_right.text(0.96, header_y, "P value", fontsize=9.5, fontweight="bold", color=cs.INK_DARK, va="center", ha="right")

    for ax in (ax_left, ax_right):
        ax.plot([0.0, 1.0], [n_vars - 0.48, n_vars - 0.48], color=cs.INK_DARK, lw=1.2)
    ax_mid.plot([0.28, 4.6], [n_vars - 0.48, n_vars - 0.48], color=cs.INK_DARK, lw=1.2)

    c_prot = colors[0]   # Blue (HR < 1)
    c_risk = colors[1]   # Red (HR > 1)
    c_ns = "#64748B"     # Slate gray (NS)

    for idx, row in res_df.iterrows():
        y = y_pos[idx] - 0.25
        if idx % 2 == 1:
            for ax in (ax_left, ax_mid, ax_right):
                ax.axhspan(y - 0.46, y + 0.46, color="#F6F8FB", zorder=0)

        sig = row["p_raw"] < 0.05
        col = (c_prot if row["HR"] < 1.0 else c_risk) if sig else c_ns

        ax_left.text(0.02, y, row["Variable"], fontsize=8.8, color=cs.INK_DARK, va="center")

        # Forest error bar + square marker
        ax_mid.plot([row["CI_Low"], row["CI_High"]], [y, y], color=col, lw=1.9, zorder=3)
        ax_mid.plot([row["CI_Low"], row["CI_Low"]], [y - 0.13, y + 0.13], color=col, lw=1.3, zorder=3)
        ax_mid.plot([row["CI_High"], row["CI_High"]], [y - 0.13, y + 0.13], color=col, lw=1.3, zorder=3)
        ax_mid.scatter([row["HR"]], [y], s=58, marker="s", color=col, edgecolor="white", linewidth=0.6, zorder=4)

        hr_str = f"{row['HR']:.2f} ({row['CI_Low']:.2f}–{row['CI_High']:.2f})"
        ax_right.text(0.04, y, hr_str, fontsize=8.6, color=cs.INK_DARK, va="center")
        ax_right.text(
            0.96, y, row["P_value"], fontsize=8.6,
            fontweight="bold" if sig else "normal",
            color=col if sig else cs.INK_MID,
            va="center", ha="right",
        )

    # Directional cues below forest axis
    ax_mid.text(0.55, -0.68, "← Protective", fontsize=8.0, color=c_prot, ha="center", va="center", fontweight="semibold")
    ax_mid.text(2.15, -0.68, "Higher Risk →", fontsize=8.0, color=c_risk, ha="center", va="center", fontweight="semibold")

    fig.suptitle(
        f"Multivariate Cox Proportional Hazards Model for Overall Survival (N = {len(df)}, Events = {int(df['event_os'].sum())})",
        fontsize=12.0, fontweight="bold", color=cs.INK_DARK, x=0.04, ha="left", y=0.97,
    )
    fig.text(
        0.04, 0.015,
        f"Model discrimination: Harrell's C-index = {cox['c_index']:.3f}. Blue squares indicate protective factors (P < 0.05); crimson squares indicate risk factors (P < 0.05).",
        fontsize=8.0, color=cs.INK_MID,
    )
    fig.subplots_adjust(left=0.03, right=0.98, top=0.89, bottom=0.14)
    cs.save_clinical_figure(fig, "03_cox_multivariate_forest", out_dir)
    print(f"[03] Cox multivariate forest plot saved -> {out_dir}")


if __name__ == "__main__":
    main()
