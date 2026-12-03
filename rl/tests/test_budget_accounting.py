"""Unit tests for C0..C9 configs, strict B=1M budget equality (K=1 & K=2), and LoRA run integrity."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from rl.ppo import ActorCritic, BudgetCounter, BudgetExceededError
from rl.run import compute_budget_plan, load_experiment_config, run_experiment
from rl.tests.test_shaping import _make_dummy_knn_and_novelty


ALL_CONFIGS = ["c0", "c1", "c2", "c3", "c4", "c5", "c5b", "c6", "c7", "c8", "c9"]


def test_configs_c0_to_c9_locked_invariants() -> None:
    assert not Path("configs/c4g.yaml").exists(), "C4g must remain dropped per G-stab fallback"

    for name in ALL_CONFIGS:
        cfg = load_experiment_config(f"configs/{name}.yaml", regime="E1")
        assert cfg["g3_oracle_threshold"] == 0.724
        assert cfg["h1_target_success"] == 0.652
        assert cfg["ppo"]["anneal_lr"] is True
        assert cfg["ppo"]["target_kl"] == 0.02
        assert cfg["ppo"]["max_grad_norm"] == 0.5
        assert cfg["ppo"]["clip_vloss"] is False

    # Strict B = 1,000,000 equality across C1..C8 for K=1 and K=2
    for name in ["c1", "c2", "c3", "c4", "c5", "c5b", "c6", "c7", "c8"]:
        cfg_k1 = load_experiment_config(f"configs/{name}.yaml", regime="E1", k_rounds_override=1)
        plan1 = compute_budget_plan(cfg_k1)
        assert plan1["total_budget"] == 1_000_000
        assert plan1["total_collection"] + plan1["total_rl"] == 1_000_000
        if cfg_k1["is_causal"]:
            assert plan1["total_collection"] == 100_000
            assert plan1["total_rl"] == 900_000
        else:
            assert plan1["total_collection"] == 0
            assert plan1["total_rl"] == 1_000_000

    for name in ["c3", "c4", "c5", "c5b", "c6", "c8"]:
        cfg_k2 = load_experiment_config(f"configs/{name}.yaml", regime="E1", k_rounds_override=2)
        plan2 = compute_budget_plan(cfg_k2)
        assert plan2["total_budget"] == 1_000_000
        assert plan2["k_rounds"] == 2
        assert plan2["collection_per_round"] == 100_000
        assert plan2["rl_per_round"] == 400_000
        assert plan2["total_collection"] + plan2["total_rl"] == 1_000_000


def test_budget_overflow_raises() -> None:
    b = BudgetCounter(max_budget=100)
    b.consume_collection(40)
    b.consume_rl(60)
    assert b.remaining == 0
    with pytest.raises(BudgetExceededError):
        b.consume_rl(1)


def test_mini_run_experiment_budget_equality_and_lora(tmp_path) -> None:
    states, nov, knn = _make_dummy_knn_and_novelty()
    pi0 = ActorCritic()
    pi0_ckpt = tmp_path / "pi0.pt"
    torch.save(pi0.state_dict(), pi0_ckpt)

    # C1 (non-causal) vs C4 (K=1) vs C4 (K=2) vs C8 with tiny equal total budget 1024
    c1_cfg = load_experiment_config(
        "configs/c1.yaml",
        regime="E1",
        budget_override=1024,
        eval_every_override=0,
        final_eval_episodes_override=2,
    )
    c1_cfg["ppo"]["n_steps"] = 64
    res_c1 = run_experiment(c1_cfg, seed=100, pi0_ckpt=pi0_ckpt)
    assert res_c1["summary"]["budget"] == {
        "max_budget": 1024,
        "rl_steps": 1024,
        "collection_steps": 0,
        "total_steps": 1024,
        "remaining": 0,
    }

    round_arts = {
        0: {"novelty": nov, "causal_model": knn},
        1: {"novelty": nov, "causal_model": knn},
    }

    c4_k1 = load_experiment_config(
        "configs/c4.yaml",
        regime="E1",
        k_rounds_override=1,
        budget_override=1024,
        eval_every_override=0,
        final_eval_episodes_override=2,
    )
    c4_k1["collection_steps_per_round"] = 256
    c4_k1["ppo"]["n_steps"] = 64
    res_c4_k1 = run_experiment(c4_k1, seed=100, pi0_ckpt=pi0_ckpt, round_artifacts=round_arts)
    assert res_c4_k1["summary"]["budget"] == {
        "max_budget": 1024,
        "rl_steps": 768,
        "collection_steps": 256,
        "total_steps": 1024,
        "remaining": 0,
    }
    assert res_c4_k1["summary"]["param_stats"]["trainable_ratio_vs_total_actor"] < 0.15

    c4_k2 = load_experiment_config(
        "configs/c4.yaml",
        regime="E1",
        k_rounds_override=2,
        budget_override=1024,
        eval_every_override=0,
        final_eval_episodes_override=2,
    )
    c4_k2["collection_steps_per_round"] = 256
    c4_k2["ppo"]["n_steps"] = 32
    res_c4_k2 = run_experiment(c4_k2, seed=100, pi0_ckpt=pi0_ckpt, round_artifacts=round_arts)
    assert res_c4_k2["summary"]["budget"] == {
        "max_budget": 1024,
        "rl_steps": 512,
        "collection_steps": 512,
        "total_steps": 1024,
        "remaining": 0,
    }

    c8_cfg = load_experiment_config(
        "configs/c8.yaml",
        regime="E1",
        budget_override=1024,
        eval_every_override=0,
        final_eval_episodes_override=2,
    )
    c8_cfg["collection_steps_per_round"] = 256
    c8_cfg["ppo"]["n_steps"] = 64
    res_c8 = run_experiment(c8_cfg, seed=100, pi0_ckpt=pi0_ckpt, round_artifacts=round_arts)
    assert res_c8["summary"]["budget"]["total_steps"] == 1024
    assert res_c8["summary"]["budget"]["remaining"] == 0
