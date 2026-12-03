"""Pure-Python Stage S7 execution plan builder and Modal cost estimator (no modal import)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_PROJECT_DIR = Path("/root/xrl")

DEFAULT_E1_CONFIGS = ["c0", "c1", "c2", "c3", "c4", "c5", "c5b", "c6", "c7", "c8"]
DEFAULT_E2_CONFIGS = ["c1", "c2", "c4"]


def _load_h1_seeds() -> tuple[list[int], list[int]]:
    for base in (Path.cwd(), REMOTE_PROJECT_DIR, REPO_ROOT):
        cand = base / "configs" / "h1_eval.yaml"
        if cand.exists():
            with open(cand, "r", encoding="utf-8") as f:
                d = yaml.safe_load(f)
            return [int(s) for s in d["tune_seeds"]], [int(s) for s in d["eval_seeds"]]
    raise FileNotFoundError("Could not locate configs/h1_eval.yaml")


def build_execution_plan(
    n_eval_seeds: int = 10,
    include_e2: bool = True,
    include_k2: bool = True,
    include_c8: bool = True,
    include_tune_sweep: bool = False,
    n_tune_seeds: int = 5,
    n_global_graph_seeds: int = 3,
    n_indep_cate_seeds: int = 3,
) -> dict[str, Any]:
    """Construct the exact Stage S7 run plan and Modal CPU-hour / cost estimate."""
    tune_all, eval_all = _load_h1_seeds()
    eval_seeds = eval_all[:n_eval_seeds]
    tune_seeds = tune_all[:n_tune_seeds]

    overlap = set(eval_seeds) & set(tune_seeds)
    if overlap:
        raise ValueError(f"Seed leakage detected between tune and eval seeds: {sorted(overlap)}")

    e1_configs = [c for c in DEFAULT_E1_CONFIGS if include_c8 or c != "c8"]
    e2_configs = list(DEFAULT_E2_CONFIGS)
    assert "c4g" not in e1_configs and "c4g" not in e2_configs, "C4g must stay dropped per G-stab"

    prep_jobs = {
        "train_pi0": len(eval_seeds),
        "collect_d_r0": len(eval_seeds),
        "fit_bart_r0": len(eval_seeds),
        "global_graph_eval": min(n_global_graph_seeds, len(eval_seeds)),
        "distill_r0": len(eval_seeds),
    }

    matrix_arms: list[dict[str, Any]] = []
    for cfg_name in e1_configs:
        for s in eval_seeds:
            matrix_arms.append(
                {
                    "config_name": cfg_name,
                    "seed": s,
                    "regime": "E1",
                    "k_rounds": 0 if cfg_name == "c0" else 1,
                }
            )
    if include_e2:
        for cfg_name in e2_configs:
            for s in eval_seeds:
                matrix_arms.append(
                    {"config_name": cfg_name, "seed": s, "regime": "E2", "k_rounds": 1}
                )
    if include_k2:
        for s in eval_seeds:
            matrix_arms.append(
                {"config_name": "c4", "seed": s, "regime": "E1", "k_rounds": 2}
            )

    n_indep_audit = 2 * min(n_indep_cate_seeds, len(eval_seeds))

    tune_arms: list[dict[str, Any]] = []
    if include_tune_sweep:
        for lr in [3e-5, 1e-4, 3e-4]:
            for s in tune_seeds:
                tune_arms.append({"config_name": "c1", "seed": s, "regime": "E1", "lr": lr})
        for lam in [0.05, 0.1, 0.25]:
            for r in [4, 8]:
                for s in tune_seeds:
                    tune_arms.append(
                        {"config_name": "c4", "seed": s, "regime": "E1", "shaping_lambda": lam, "lora_r": r}
                    )

    # Empirical timing on Modal 4-vCPU containers (observed in S5 & S6):
    # - 500k RL pilot = ~265s (~4.4 min) => 1M RL run ~= 8.5 min = 0.142 container-hr
    # - BART r0 (dtheta + C5, nthread=1) ~= 3.0 min = 0.050 container-hr; collect+distill ~= 0.020 hr
    # - Global graph (B=5, nthread=4) ~= 6.0 min = 0.100 container-hr
    rl_train_runs = sum(1 for a in matrix_arms if a["config_name"] != "c0")
    c0_eval_runs = sum(1 for a in matrix_arms if a["config_name"] == "c0")
    k2_extra_prep = len(eval_seeds) if include_k2 else 0

    est_container_hrs_4cpu = (
        len(eval_seeds) * 0.142
        + len(eval_seeds) * 0.070
        + prep_jobs["global_graph_eval"] * 0.100
        + rl_train_runs * 0.142
        + c0_eval_runs * 0.015
        + k2_extra_prep * 0.070
        + n_indep_audit * 0.030
        + len(tune_arms) * 0.142
    )
    # Modal compute rate (~$0.0000131/vCPU-sec * 4 + ~$0.00000222/GiB-sec * 8 ~= $0.253/container-hr)
    est_usd = est_container_hrs_4cpu * 0.253

    return {
        "eval_seeds": eval_seeds,
        "tune_seeds": tune_seeds,
        "e1_configs": e1_configs,
        "e2_configs": e2_configs,
        "dropped_configs": ["c4g (Gate G-stab fallback: mean_jaccard=0.5869 < 0.70)"],
        "active_causal_model": "Weighted kNN (k=10, Gate G4 fallback)",
        "locked_shaping_lambda": 0.05,
        "prep_jobs": prep_jobs,
        "matrix_total_runs": len(matrix_arms),
        "matrix_rl_train_runs": rl_train_runs,
        "indep_cate_audits": n_indep_audit,
        "tune_sweep_runs": len(tune_arms),
        "est_4vcpu_container_hours": round(est_container_hrs_4cpu, 2),
        "est_vcpu_hours": round(est_container_hrs_4cpu * 4.0, 2),
        "est_modal_cost_usd": round(est_usd, 2),
        "matrix_arms": matrix_arms,
        "tune_arms": tune_arms,
    }

