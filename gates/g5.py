"""Gate G5: 2-seed pilot (C1 vs C4) checking clean execution and median(|shaping|) <= 0.3."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from gates.common import get_git_commit

G5_MEDIAN_ABS_SHAPING_MAX = 0.3


def _is_finite_run(run_summary: dict[str, Any]) -> bool:
    t_eval = run_summary.get("final_eval_env_t")
    if not t_eval:
        return False
    val = float(t_eval.get("mean_return_original", float("nan")))
    succ = float(t_eval.get("success_landed_rate", float("nan")))
    return bool(np.isfinite(val) and np.isfinite(succ))


def evaluate_g5(
    c1_runs: list[dict[str, Any]],
    c4_runs: list[dict[str, Any]],
    lambda_sweep: list[dict[str, Any]] | None = None,
    recommended_lambda: float = 0.1,
    median_abs_max: float = G5_MEDIAN_ABS_SHAPING_MAX,
) -> dict[str, Any]:
    """Build standardized Gate G5 JSON from 2-seed C1 vs C4 pilot runs."""
    clean_c1 = bool(c1_runs) and all(_is_finite_run(r) for r in c1_runs)
    clean_c4 = bool(c4_runs) and all(_is_finite_run(r) for r in c4_runs)

    shaping_medians = [
        float(r["shaping_overall"]["median_abs_shaping"])
        for r in c4_runs
        if r.get("shaping_overall") is not None
    ]
    max_median_abs = float(max(shaping_medians)) if shaping_medians else float("inf")
    mean_median_abs = float(np.mean(shaping_medians)) if shaping_medians else float("inf")

    c1_succ = [float(r["final_eval_env_t"]["success_landed_rate"]) for r in c1_runs]
    c4_succ = [float(r["final_eval_env_t"]["success_landed_rate"]) for r in c4_runs]
    c1_ret_n = [
        float(r["final_eval_env_n"]["mean_return_original"])
        for r in c1_runs
        if r.get("final_eval_env_n")
    ]
    c4_ret_n = [
        float(r["final_eval_env_n"]["mean_return_original"])
        for r in c4_runs
        if r.get("final_eval_env_n")
    ]

    passed = bool(clean_c1 and clean_c4 and shaping_medians and max_median_abs <= median_abs_max)
    return {
        "gate": "G5",
        "passed": passed,
        "metrics": {
            "clean_c1": clean_c1,
            "clean_c4": clean_c4,
            "n_seeds": len(c4_runs),
            "c1_seeds": [int(r["seed"]) for r in c1_runs],
            "c4_seeds": [int(r["seed"]) for r in c4_runs],
            "c4_median_abs_shaping_per_seed": shaping_medians,
            "c4_max_median_abs_shaping": max_median_abs,
            "c4_mean_median_abs_shaping": mean_median_abs,
            "c1_mean_env_t_success": float(np.mean(c1_succ)) if c1_succ else None,
            "c4_mean_env_t_success": float(np.mean(c4_succ)) if c4_succ else None,
            "c1_mean_env_n_return": float(np.mean(c1_ret_n)) if c1_ret_n else None,
            "c4_mean_env_n_return": float(np.mean(c4_ret_n)) if c4_ret_n else None,
            "recommended_lambda": float(recommended_lambda),
            "lambda_sweep": lambda_sweep or [],
        },
        "thresholds": {
            "median_abs_shaping_max": float(median_abs_max),
        },
        "fallback": None if passed else "Adjust clip c and lambda in {0.05, 0.1, 0.25}.",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
    }


def write_g5_json(report: dict[str, Any], path: str | Path = "runs/gates/g5.json") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return p

