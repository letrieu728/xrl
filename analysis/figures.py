"""Stage S8 publication-quality figures (PNG 300 DPI + SVG) saved in runs/figures/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save_both(fig: plt.Figure, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, svg_path


def plot_learning_curves(analysis: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Figure 1: IQM +/- 95% CI learning curves on E1 (sparse) & E2 (dense) with H1 & C9 lines."""
    arms = analysis["arms"]
    h1_line = analysis["thresholds"]["h1_target_success"]
    c9_line = analysis["thresholds"]["c9_oracle_success"]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True, constrained_layout=True)

    e1_specs = [
        ("E1_C1_K1", "C1 (Full FT, 1M RL)", "#1f77b4", "-"),
        ("E1_C2_K1", "C2 (LoRA, 1M RL)", "#2ca02c", "-."),
        ("E1_C4_K1", "C4 (LoRA+Causal K=1, 100k+900k)", "#d62728", "-"),
        ("E1_C5_K1", "C5 (Unadjusted BART)", "#9467bd", "--"),
        ("E1_C5B_K1", "C5b (MLP Forward)", "#8c564b", ":"),
        ("E1_C6_K1", "C6 (Shuffled Placebo)", "#ff7f0e", "--"),
        ("E1_C8_K1", "C8 (C4 + Aux KL)", "#e377c2", ":"),
    ]
    e2_specs = [
        ("E2_C1_K1", "C1 (Dense Full FT)", "#1f77b4", "-"),
        ("E2_C2_K1", "C2 (Dense LoRA)", "#2ca02c", "-."),
        ("E2_C4_K1", "C4 (Dense LoRA+Causal)", "#d62728", "-"),
    ]

    for ax, specs, title in [
        (axes[0], e1_specs, "E1: Env-T-sparse (Primary Regime)"),
        (axes[1], e2_specs, "E2: Env-T-dense (Secondary Regime)"),
    ]:
        # Zero-shot C0 baseline
        c0_iqm = arms["E1_C0_K0"]["env_t_success"]["iqm"]
        ax.axhline(c0_iqm, color="#7f7f7f", linestyle=":", linewidth=1.2, label=f"C0 Zero-shot ({c0_iqm:.3f})")
        ax.axhline(h1_line, color="black", linestyle="--", linewidth=1.2, label=f"H1 Target ({h1_line:.3f})")
        ax.axhline(c9_line, color="#17becf", linestyle="-.", linewidth=1.2, label=f"C9 Oracle 2M ({c9_line:.3f})")

        for key, label, color, ls in specs:
            g = arms[key]["learning_curve_grid"]
            x = np.asarray(g["steps"], dtype=np.float64) / 1e6
            y = np.asarray(g["success_iqm"], dtype=np.float64)
            lo = np.asarray(g["success_ci_low"], dtype=np.float64)
            hi = np.asarray(g["success_ci_high"], dtype=np.float64)
            ax.plot(x, y, label=label, color=color, linestyle=ls, linewidth=2.0)
            ax.fill_between(x, lo, hi, color=color, alpha=0.14)

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Total Environment Steps (Millions, incl. 0.1M D collection tax)")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.30, 0.78)
        ax.grid(alpha=0.25)

    axes[0].set_ylabel("Env-T Landing Success Rate (IQM ± 95% CI)")
    axes[0].legend(loc="lower right", fontsize=7.5, ncol=1, framealpha=0.92)
    axes[1].legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    fig.suptitle("Adaptation Learning Curves Under Wind Shift (10 Eval Seeds)", fontsize=12.5, fontweight="bold")
    return _save_both(fig, out_dir, "fig1_learning_curves")


def plot_paired_forest(analysis: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Figure 2: Forest plot of seed-paired differences (C4 minus Baseline) with 95% CIs."""
    comps = analysis["comparisons"]
    pair_order = [
        ("H1_E1_C4_vs_C1", "C4 vs C1 (Full FT)"),
        ("H1_E1_C4_vs_C2", "C4 vs C2 (LoRA)"),
        ("H2_E1_C4_vs_C3", "C4 vs C3 (Full FT+Causal)"),
        ("H3_E1_C4_vs_C5", "C4 vs C5 (Unadjusted)"),
        ("H3_E1_C4_vs_C5B", "C4 vs C5b (MLP Fwd)"),
        ("Placebo_E1_C4_vs_C6", "C4 vs C6 (Shuffled)"),
        ("Rounds_E1_C4K2_vs_C4K1", "C4(K=2) vs C4(K=1)"),
        ("AuxLoss_E1_C8_vs_C4", "C8 vs C4 (Aux KL)"),
    ]
    panels = [
        ("env_t_success", "Delta Env-T Success\n(higher favors first)"),
        ("full_1m_auc_success", "Delta Full-1M AUC\n(higher favors first)"),
        ("retention", "Delta Env-N Retention\n(higher preserves pi0)"),
        ("bb_low", "Delta BB_low Rate\n(negative = fewer bad actions)"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.8), sharey=True, constrained_layout=True)
    y_pos = np.arange(len(pair_order))

    for ax, (metric, xlabel) in zip(axes, panels):
        ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
        for idx, (comp_key, _) in enumerate(pair_order):
            m_dict = comps[comp_key]["metrics"].get(metric)
            if m_dict is None:
                continue
            est = m_dict["iqm_diff"]
            lo = m_dict["iqm_ci_low"]
            hi = m_dict["iqm_ci_high"]
            # Color beneficial effects green/blue, neutral grey, unfavorable red
            beneficial = (est < 0.0) if metric == "bb_low" else (est > 0.0)
            sig_zero = (hi < 0.0) or (lo > 0.0)
            col = ("#2ca02c" if beneficial else "#d62728") if sig_zero else "#4c72b0"
            ax.errorbar(
                est,
                idx,
                xerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                fmt="o",
                color=col,
                ecolor=col,
                elinewidth=2.0,
                capsize=4,
                markersize=6,
            )
        ax.set_xlabel(xlabel, fontsize=9)
        ax.grid(axis="x", alpha=0.25)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbl for _, lbl in pair_order], fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("Paired Within-Seed Differences (IQM Difference & 95% Bootstrap CI, E1)", fontsize=12, fontweight="bold")
    return _save_both(fig, out_dir, "fig2_paired_forest")


def plot_adaptation_vs_retention(analysis: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Figure 3: Pareto trade-off between Env-T Adaptation Success and Env-N Retention."""
    arms = analysis["arms"]
    e1_keys = [
        ("E1_C0_K0", "C0 (pi0)", "#7f7f7f", "s"),
        ("E1_C1_K1", "C1 (Full FT)", "#1f77b4", "o"),
        ("E1_C2_K1", "C2 (LoRA)", "#2ca02c", "^"),
        ("E1_C3_K1", "C3 (Full+Causal)", "#17becf", "D"),
        ("E1_C4_K1", "C4 (LoRA+Causal K=1)", "#d62728", "*"),
        ("E1_C4_K2", "C4 (K=2)", "#bcbd22", "P"),
        ("E1_C5_K1", "C5 (Unadj BART)", "#9467bd", "v"),
        ("E1_C5B_K1", "C5b (MLP Fwd)", "#8c564b", "<"),
        ("E1_C6_K1", "C6 (Placebo)", "#ff7f0e", "X"),
        ("E1_C7_K1", "C7 (Dense Upper)", "#4c72b0", "h"),
        ("E1_C8_K1", "C8 (Aux KL)", "#e377c2", "p"),
    ]

    fig, ax = plt.subplots(figsize=(8.2, 5.6), constrained_layout=True)
    h1_line = analysis["thresholds"]["h1_target_success"]
    ax.axvline(h1_line, color="black", linestyle="--", linewidth=1.1, label=f"H1 Target ({h1_line:.3f})")
    ax.axhline(1.0, color="#7f7f7f", linestyle=":", linewidth=1.1, label="Perfect Retention (1.00)")

    for key, label, col, marker in e1_keys:
        a = arms[key]
        x = a["env_t_success"]["iqm"]
        x_lo = x - a["env_t_success"]["ci_low"]
        x_hi = a["env_t_success"]["ci_high"] - x
        y = a["retention"]["iqm"]
        y_lo = y - a["retention"]["ci_low"]
        y_hi = a["retention"]["ci_high"] - y
        ms = 12 if "C4 (LoRA" in label else 8
        ax.errorbar(
            x,
            y,
            xerr=[[max(0.0, x_lo)], [max(0.0, x_hi)]],
            yerr=[[max(0.0, y_lo)], [max(0.0, y_hi)]],
            fmt=marker,
            color=col,
            ecolor=col,
            alpha=0.9,
            markersize=ms,
            capsize=3,
            elinewidth=1.2,
            label=label,
        )

    ax.set_xlabel("Adaptation: Env-T Landing Success Rate (IQM ± 95% CI)", fontsize=10.5)
    ax.set_ylabel("Retention: Env-N Return / pi0 Return (IQM ± 95% CI)", fontsize=10.5)
    ax.set_title("Adaptation vs. Nominal Retention Trade-off (E1, 10 Eval Seeds)", fontsize=11.5, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8.0, ncol=2, framealpha=0.92)
    return _save_both(fig, out_dir, "fig3_adaptation_vs_retention")


def plot_causal_health_bad_behavior(analysis: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Figure 4: Bad-behavior frequency (BB_low, BB_wrong_way) and independent_chosen_cate audit."""
    arms = analysis["arms"]
    arm_order = [
        ("E1_C0_K0", "C0"),
        ("E1_C1_K1", "C1"),
        ("E1_C2_K1", "C2"),
        ("E1_C3_K1", "C3"),
        ("E1_C4_K1", "C4"),
        ("E1_C4_K2", "C4(K2)"),
        ("E1_C5_K1", "C5"),
        ("E1_C5B_K1", "C5b"),
        ("E1_C6_K1", "C6"),
        ("E1_C7_K1", "C7"),
        ("E1_C8_K1", "C8"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.8), gridspec_kw={"width_ratios": [2.2, 1.0]}, constrained_layout=True)

    x = np.arange(len(arm_order))
    w = 0.38
    bb_low_iqm = [arms[k]["bb_low"]["iqm"] * 100.0 for k, _ in arm_order]
    bb_low_lo = [(arms[k]["bb_low"]["iqm"] - arms[k]["bb_low"]["ci_low"]) * 100.0 for k, _ in arm_order]
    bb_low_hi = [(arms[k]["bb_low"]["ci_high"] - arms[k]["bb_low"]["iqm"]) * 100.0 for k, _ in arm_order]

    bb_wrong_iqm = [arms[k]["bb_wrong_way"]["iqm"] * 100.0 for k, _ in arm_order]
    bb_wrong_lo = [(arms[k]["bb_wrong_way"]["iqm"] - arms[k]["bb_wrong_way"]["ci_low"]) * 100.0 for k, _ in arm_order]
    bb_wrong_hi = [(arms[k]["bb_wrong_way"]["ci_high"] - arms[k]["bb_wrong_way"]["iqm"]) * 100.0 for k, _ in arm_order]

    axes[0].bar(
        x - w / 2,
        bb_low_iqm,
        width=w,
        yerr=[np.maximum(0.0, bb_low_lo), np.maximum(0.0, bb_low_hi)],
        capsize=3,
        color="#d62728",
        alpha=0.85,
        label="Primary: side_engine_low_alt_stable (%)",
    )
    axes[0].bar(
        x + w / 2,
        bb_wrong_iqm,
        width=w,
        yerr=[np.maximum(0.0, bb_wrong_lo), np.maximum(0.0, bb_wrong_hi)],
        capsize=3,
        color="#4c72b0",
        alpha=0.85,
        label="Secondary: wrong_way_side_engine (%)",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([lbl for _, lbl in arm_order], fontsize=9)
    axes[0].set_ylabel("Bad-Behavior Step Rate (%, IQM ± 95% CI)")
    axes[0].set_title("Bad-Behavior Frequency on Env-T (Lower is Better)", fontsize=11, fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5)

    # Right panel: independent_chosen_cate across audited seeds [0, 1, 2]
    indep = analysis["diagnostics"]["independent_chosen_cate"]
    seeds = [row["seed"] for row in indep["C4"]]
    c1_cate = [row["independent_chosen_cate_mean"] * 1e4 for row in indep["C1"]]
    c4_cate = [row["independent_chosen_cate_mean"] * 1e4 for row in indep["C4"]]
    sx = np.arange(len(seeds))
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].bar(sx - 0.18, c1_cate, width=0.36, color="#1f77b4", label="C1 (Full FT)")
    axes[1].bar(sx + 0.18, c4_cate, width=0.36, color="#d62728", label="C4 (Causal)")
    axes[1].set_xticks(sx)
    axes[1].set_xticklabels([f"Seed {s}" for s in seeds], fontsize=9)
    axes[1].set_ylabel("Independent Chosen CATE (x 1e-4 rad)")
    axes[1].set_title("Post-Adaptation Independent BART Audit", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8.5)

    return _save_both(fig, out_dir, "fig4_causal_health_bad_behavior")


def generate_all_figures(
    analysis_path: str | Path = "runs/s8_analysis.json",
    out_dir: str | Path = "runs/figures",
) -> dict[str, list[str]]:
    """Generate all 4 Stage S8 PNG (300 DPI) and SVG figures from s8_analysis.json."""
    analysis = json.loads(Path(analysis_path).read_text(encoding="utf-8"))
    out_p = Path(out_dir)
    f1 = plot_learning_curves(analysis, out_p)
    f2 = plot_paired_forest(analysis, out_p)
    f3 = plot_adaptation_vs_retention(analysis, out_p)
    f4 = plot_causal_health_bad_behavior(analysis, out_p)
    return {
        "learning_curves": [str(f1[0]), str(f1[1])],
        "paired_forest": [str(f2[0]), str(f2[1])],
        "adaptation_vs_retention": [str(f3[0]), str(f3[1])],
        "causal_health_bad_behavior": [str(f4[0]), str(f4[1])],
    }


if __name__ == "__main__":
    paths = generate_all_figures()
    print("[S8] Generated figures:", json.dumps(paths, indent=2))

