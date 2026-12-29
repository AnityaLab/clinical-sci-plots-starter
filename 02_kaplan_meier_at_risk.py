# -*- coding: utf-8 -*-
"""
Script 02: Kaplan-Meier Survival Curve with 95% Greenwood CI, Censored Marks,
Log-Rank Test, Unadjusted Cox HR, and Aligned Number-at-Risk Table.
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
    colors = cs.apply_clinical_style("lancet", base_fontsize=9.5)
    df = pd.read_csv(cs.get_sample_data_path(__file__, "clinical_cohort.csv"))
    out_dir = cs.get_output_dir(__file__)

    g0 = df[df["treat_bin"] == 0]
    g1 = df[df["treat_bin"] == 1]

    km0 = cs.kaplan_meier(g0["followup_months"], g0["event_os"])
    km1 = cs.kaplan_meier(g1["followup_months"], g1["event_os"])
    chi2_lr, p_lr = cs.logrank_test(
        g0["followup_months"], g0["event_os"],
        g1["followup_months"], g1["event_os"],
    )
    cox_uni = cs.fit_cox_ph(df["followup_months"], df["event_os"], df[["treat_bin"]].values)
    hr = cox_uni["hr"][0]
    ci_lo = cox_uni["ci_low"][0]
    ci_hi = cox_uni["ci_high"][0]

    time_grid = [0, 12, 24, 36, 48, 60]
    nar0 = cs.number_at_risk(g0["followup_months"], time_grid)
    nar1 = cs.number_at_risk(g1["followup_months"], time_grid)

    fig = plt.figure(figsize=(7.8, 6.2))
    gs = GridSpec(2, 1, height_ratios=[3.8, 1.1], hspace=0.28)
    ax = fig.add_subplot(gs[0])
    ax_tbl = fig.add_subplot(gs[1], sharex=ax)

    c_std = colors[1]   # Crimson for Standard Care
    c_tgt = colors[0]   # Lancet Deep Blue for Targeted Therapy

    # Step curves + 95% Greenwood CI bands + censored ticks
    for km, col, lbl in [
        (km1, c_tgt, f"Targeted Therapy (n={len(g1)})"),
        (km0, c_std, f"Standard Care (n={len(g0)})"),
    ]:
        ax.step(km["time"], km["surv"], where="post", color=col, lw=2.2, label=lbl, zorder=3)
        ax.fill_between(km["time"], km["ci_low"], km["ci_high"], step="post",
                        color=col, alpha=0.14, linewidth=0, zorder=2)
        if len(km["cens_t"]) > 0:
            ax.scatter(km["cens_t"], km["cens_s"], marker="|", s=36, linewidths=0.95,
                       color=col, alpha=0.85, zorder=4)

    # Median survival guide lines
    ax.axhline(0.50, color=cs.INK_LIGHT, ls=":", lw=1.0, zorder=1)
    for km, col in [(km0, c_std), (km1, c_tgt)]:
        if np.isfinite(km["median"]):
            ax.plot([km["median"], km["median"]], [0.0, 0.50], color=col, ls=":", lw=1.0, alpha=0.8)

    ax.set_xlim(0, 62)
    ax.set_ylim(0, 1.04)
    ax.set_xticks(time_grid)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.set_ylabel("Overall Survival Probability")
    ax.set_xlabel("Follow-up Time (Months)")
    ax.set_title("Kaplan-Meier Overall Survival by Treatment Arm", pad=10, loc="left")
    ax.grid(axis="y", alpha=0.6)

    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", framealpha=0.95)

    # Stats annotation box
    med0_txt = f"{km0['median']:.1f} mo" if np.isfinite(km0["median"]) else "NR"
    med1_txt = f"{km1['median']:.1f} mo" if np.isfinite(km1["median"]) else "NR"
    stat_text = (
        f"Log-rank $\\chi^2$ = {chi2_lr:.2f}, P {cs.format_p(p_lr)}\n"
        f"HR = {hr:.2f} (95% CI: {ci_lo:.2f}–{ci_hi:.2f})\n"
        f"Median OS: {med1_txt} vs {med0_txt}\n"
        f"Shaded bands: 95% Greenwood CI | Ticks: Censored"
    )
    ax.text(
        0.025, 0.06, stat_text, transform=ax.transAxes,
        fontsize=8.3, color=cs.INK_DARK, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    # Number at Risk Table
    ax_tbl.set_xlim(0, 62)
    ax_tbl.set_ylim(-0.3, 2.35)
    ax_tbl.axis("off")

    ax_tbl.text(-1.5, 2.05, "Number at risk", fontsize=9.0, fontweight="bold",
                color=cs.INK_DARK, ha="left", va="center")
    ax_tbl.plot([0, 60.5], [1.62, 1.62], color=cs.INK_DARK, lw=0.9)
    ax_tbl.plot([0, 60.5], [-0.15, -0.15], color=cs.INK_DARK, lw=0.9)

    for row_y, label, counts, col in [
        (1.12, "Targeted Therapy", nar1, c_tgt),
        (0.32, "Standard Care", nar0, c_std),
    ]:
        ax_tbl.text(-2.2, row_y, label, fontsize=8.4, fontweight="semibold",
                    color=col, ha="right", va="center")
        for t_pt, cnt in zip(time_grid, counts):
            ax_tbl.text(t_pt, row_y, str(cnt), fontsize=8.6, color=cs.INK_DARK,
                        ha="center", va="center")

    fig.subplots_adjust(left=0.22, right=0.96, top=0.92, bottom=0.06)
    cs.save_clinical_figure(fig, "02_kaplan_meier_at_risk", out_dir)
    print(f"[02] Kaplan-Meier curve saved -> {out_dir}")


if __name__ == "__main__":
    main()
