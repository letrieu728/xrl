"""Unit tests for PPO core, budget accounting, and warm-start optimizer re-creation."""

from __future__ import annotations

import pytest
import torch

from rl.ppo import (
    ActorCritic,
    BudgetCounter,
    BudgetExceededError,
    PPOConfig,
    build_optimizer,
    train_ppo,
)


def test_budget_counter_enforces_limit() -> None:
    bc = BudgetCounter(max_budget=1_000_000)
    bc.consume_collection(100_000)
    bc.consume_rl(900_000)
    assert bc.total_steps == 1_000_000
    assert bc.remaining == 0

    with pytest.raises(BudgetExceededError):
        bc.consume_rl(1)


def test_ppo_smoke_exact_budget_and_no_normalization(tmp_path) -> None:
    """Verify exact env-step budget (even when not divisible by 2048) & raw obs path."""
    cfg = PPOConfig(
        env_mode="env_n",
        eval_mode="eval_n",
        total_timesteps=2560,  # 1 full (2048) + 1 partial (512) rollout
        n_envs=8,
        n_steps=256,
        eval_every=2560,
        eval_episodes=2,
        final_eval_episodes=2,
        seed=100,
    )
    budget = BudgetCounter(max_budget=2560)
    out = train_ppo(cfg=cfg, budget=budget, out_dir=tmp_path)
    summary = out["summary"]
    assert budget.total_steps == 2560
    assert budget.remaining == 0
    assert summary["budget"]["total_steps"] == 2560
    assert (tmp_path / "model.pt").exists()
    assert (tmp_path / "train_summary.json").exists()
    assert len(summary["eval_history"]) == 1


def test_warm_start_recreates_optimizer() -> None:
    agent = ActorCritic()
    opt1 = build_optimizer(agent, lr_actor=1e-4)
    # Run one dummy step so opt1 has Adam state
    x = torch.randn(4, 8)
    _a, lp, _e, v, _ = agent.get_action_and_value(x)
    (-lp.mean() + v.pow(2).mean()).backward()
    opt1.step()
    assert len(opt1.state) > 0

    opt2 = build_optimizer(agent, lr_actor=1e-4)
    assert len(opt2.state) == 0

