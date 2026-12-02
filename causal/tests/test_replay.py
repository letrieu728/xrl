"""Unit tests for Stage S4 replay cloning and dataset collection."""

from __future__ import annotations

import numpy as np

from causal.replay import clone_by_replay, collect_dataset, get_replay_spec_for_step
from rl.ppo import ActorCritic, BudgetCounter


def test_collect_dataset_and_clone_by_replay_determinism() -> None:
    agent = ActorCritic()
    budget = BudgetCounter(max_budget=400)
    dataset = collect_dataset(
        agent=agent,
        n_steps=400,
        seed=100,
        env_mode="env_t_dense",
        eps_b=0.3,
        budget=budget,
    )

    assert budget.collection_steps == 400
    assert budget.total_steps == 400
    assert dataset["states_t"].shape == (400, 8)
    # Rule 7 positivity: b(a|s) >= 0.3 / 4 = 0.075 everywhere
    assert float(np.min(dataset["b_probs"])) >= 0.075 - 1e-9

    # Pick a non-zero timestep inside an episode and replay twice with same cont_seed
    candidates = np.flatnonzero(dataset["timesteps"] >= 5)
    assert len(candidates) > 0
    row_idx = int(candidates[len(candidates) // 2])
    ep_seed, prefix, expected_obs = get_replay_spec_for_step(dataset, row_idx)

    env1, obs1 = clone_by_replay(
        ep_seed, prefix, cont_seed=777, env_mode="env_t_dense", expected_obs=expected_obs
    )
    env2, obs2 = clone_by_replay(
        ep_seed, prefix, cont_seed=777, env_mode="env_t_dense", expected_obs=expected_obs
    )
    env3, _ = clone_by_replay(
        ep_seed, prefix, cont_seed=999, env_mode="env_t_dense", expected_obs=expected_obs
    )

    assert float(np.max(np.abs(obs1 - expected_obs))) < 1e-6
    assert float(np.max(np.abs(obs1 - obs2))) == 0.0

    # Take 10 main-engine steps: identical cont_seed -> identical obs; different -> diverges
    diffs_same, diffs_diff = [], []
    for _ in range(10):
        n1, _, term1, trunc1, _ = env1.step(2)
        n2, _, term2, trunc2, _ = env2.step(2)
        n3, _, _, _, _ = env3.step(2)
        diffs_same.append(float(np.max(np.abs(n1 - n2))))
        diffs_diff.append(float(np.max(np.abs(n1 - n3))))
        assert term1 == term2 and trunc1 == trunc2
        if term1 or trunc1:
            break

    env1.close()
    env2.close()
    env3.close()

    assert max(diffs_same) < 1e-6
    assert max(diffs_diff) > 1e-4

