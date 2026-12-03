"""Unit tests for Stage S7 orchestrator planning, W&B panels, and shaping_lambda=0.05 lock."""

from __future__ import annotations

import numpy as np
import yaml

from modal_app.plan import build_execution_plan
from modal_app.wandb_panels import (
    compute_learning_metrics,
    evaluate_bad_behavior,
    render_global_graph_png,
    render_local_tau_png,
)
from rl.ppo import ActorCritic
from rl.tests.test_shaping import _make_dummy_knn_and_novelty


def test_causal_configs_locked_lambda_005() -> None:
    for name in ["c3", "c4", "c5", "c5b", "c6", "c8"]:
        with open(f"configs/{name}.yaml", "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        assert cfg["shaping_lambda"] == 0.05, f"{name}.yaml must lock shaping_lambda=0.05"


def test_execution_plan_disjoint_seeds_and_counts() -> None:
    plan_10 = build_execution_plan(n_eval_seeds=10, include_e2=True, include_k2=True, include_c8=True)
    assert set(plan_10["eval_seeds"]).isdisjoint(set(plan_10["tune_seeds"]))
    assert plan_10["eval_seeds"] == list(range(10))
    assert "c4g" not in plan_10["e1_configs"]
    assert "c4g" not in plan_10["e2_configs"]
    # E1 (10*10=100) + E2 (3*10=30) + K=2 C4 (10) = 140 matrix runs
    assert plan_10["matrix_total_runs"] == 140
    assert plan_10["matrix_rl_train_runs"] == 130
    assert plan_10["est_modal_cost_usd"] > 0.0

    plan_5 = build_execution_plan(n_eval_seeds=5, include_e2=True, include_k2=True, include_c8=True)
    assert plan_5["matrix_total_runs"] == 70


def test_wandb_panels_helpers_and_plots(tmp_path) -> None:
    agent = ActorCritic()
    bb = evaluate_bad_behavior(agent, mode="eval_t", env_t_cfg="configs/env_t.yaml", n_episodes=2, collect_rollout=True)
    assert 0.0 <= bb["side_engine_low_alt_stable_rate"] <= 1.0
    assert 0.0 <= bb["wrong_way_side_engine_rate"] <= 1.0
    assert bb["rollout_states"].shape[1] == 8

    hist = [
        {"budget_total_steps": 100_000, "success_landed": 0.40, "return_original": 110.0},
        {"budget_total_steps": 200_000, "success_landed": 0.66, "return_original": 180.0},
        {"budget_total_steps": 300_000, "success_landed": 0.70, "return_original": 200.0},
    ]
    lm = compute_learning_metrics(hist, target_success=0.652)
    assert lm["steps_to_threshold"] == 200_000
    assert 0.55 < lm["auc_success"] < 0.65

    states, nov, knn = _make_dummy_knn_and_novelty()
    p_local = render_local_tau_png(knn, nov, states, tmp_path / "local.png")
    assert p_local.exists() and p_local.stat().st_size > 1000

    adj = np.eye(12, dtype=int)
    feats = [f"f{i}" for i in range(12)]
    p_gg = render_global_graph_png(
        adj,
        adj,
        feats,
        {"shd_incl_self": 0, "precision_incl_self": 1.0, "recall_incl_self": 1.0},
        {"mean_jaccard": 0.75},
        tmp_path / "gg.png",
    )
    assert p_gg.exists() and p_gg.stat().st_size > 1000
