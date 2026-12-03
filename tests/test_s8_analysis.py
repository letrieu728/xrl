"""Unit tests for Stage S8 statistical aggregation, Holm-Bonferroni correction, and figures."""

from __future__ import annotations

import numpy as np

from analysis.aggregate import holm_bonferroni, iqm_and_bootstrap_ci, paired_comparison
from analysis.figures import generate_all_figures


def test_iqm_paired_and_holm_correction() -> None:
    vals = [0.60, 0.62, 0.65, 0.66, 0.67, 0.68, 0.69, 0.70, 0.72, 0.85]
    stats_out = iqm_and_bootstrap_ci(vals, reps=500, seed=42)
    assert stats_out["n"] == 10
    assert stats_out["ci_low"] <= stats_out["iqm"] <= stats_out["ci_high"]

    a = {i: 0.70 + 0.01 * (i % 3) for i in range(10)}
    b = {i: 0.60 + 0.01 * (i % 3) for i in range(10)}
    pc = paired_comparison(a, b, reps=500, seed=42)
    assert pc["n_pairs"] == 10
    assert abs(pc["iqm_diff"] - 0.10) < 1e-6
    assert pc["paired_prob_improvement"] == 1.0
    assert pc["wilcoxon_p"] < 0.01

    adj = holm_bonferroni([0.001, 0.02, 0.50])
    assert abs(adj[0] - 0.003) < 1e-9
    assert abs(adj[1] - 0.04) < 1e-9
    assert abs(adj[2] - 0.50) < 1e-9


def test_s8_real_outputs_and_figures_exist(tmp_path) -> None:
    from pathlib import Path

    if Path("runs/s8_analysis.json").exists():
        figs = generate_all_figures("runs/s8_analysis.json", tmp_path)
        for paths in figs.values():
            for p in paths:
                assert Path(p).exists() and Path(p).stat().st_size > 1000

