"""Replay-based Box2D state cloning and positivity-guaranteed dataset collection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch

from envs.lunar_env import make_lunar_env
from rl.ppo import BudgetCounter


def clone_by_replay(
    episode_seed: int,
    prefix_actions: list[int] | np.ndarray,
    cont_seed: int,
    env_mode: str = "env_t_dense",
    env_t_cfg: dict[str, Any] | str | None = None,
    expected_obs: np.ndarray | None = None,
    atol: float = 1e-6,
) -> tuple[gym.Env, np.ndarray]:
    """Restore an exact Box2D LunarLander state by replaying from ``episode_seed``.

    Box2D environments cannot be pickled or deep-copied (Non-negotiable Rule 2).
    We reset with ``episode_seed``, step through ``prefix_actions``, optionally assert
    observation agreement within ``atol``, and reseed ``env.unwrapped.np_random``
    with ``np.random.default_rng(cont_seed)`` for stochastic continuations.
    """
    env = make_lunar_env(mode=env_mode, env_t_cfg=env_t_cfg)
    obs, _ = env.reset(seed=int(episode_seed))
    for act in prefix_actions:
        obs, _r, terminated, truncated, _info = env.step(int(act))
        if terminated or truncated:
            env.close()
            raise RuntimeError(
                f"Episode terminated prematurely during replay prefix at seed={episode_seed}."
            )

    if expected_obs is not None:
        diff = float(np.max(np.abs(np.asarray(obs, dtype=np.float64) - np.asarray(expected_obs, dtype=np.float64))))
        if diff > atol:
            env.close()
            raise AssertionError(
                f"Replay state mismatch (max_abs_diff={diff:.3e} > {atol:.3e}) at seed={episode_seed}"
            )

    env.unwrapped.np_random = np.random.default_rng(int(cont_seed))
    return env, np.asarray(obs, dtype=np.float32)


def collect_dataset(
    agent: Any,
    n_steps: int,
    seed: int,
    env_mode: str = "env_t_dense",
    env_t_cfg: dict[str, Any] | str | None = None,
    eps_b: float = 0.3,
    budget: BudgetCounter | None = None,
    out_npz: str | Path | None = None,
) -> dict[str, Any]:
    """Collect ``n_steps`` transitions with behavior policy b(a|s) = (1-eps_b)*pi(a|s) + eps_b/4.

    Stores per-step ``states_t``, ``actions``, ``states_tp1``, ``b_probs``, ``episode_ids``,
    ``timesteps``, plus packed per-episode ``episode_seeds`` and ``episode_actions`` so any
    logged state can be restored cleanly via ``clone_by_replay``.
    """
    n_actions = 4
    min_prob = eps_b / float(n_actions)
    rng = np.random.default_rng(int(seed))
    env = make_lunar_env(mode=env_mode, env_t_cfg=env_t_cfg)

    states_t = np.zeros((n_steps, 8), dtype=np.float32)
    states_tp1 = np.zeros((n_steps, 8), dtype=np.float32)
    actions = np.zeros(n_steps, dtype=np.int64)
    b_probs = np.zeros(n_steps, dtype=np.float64)
    episode_ids = np.zeros(n_steps, dtype=np.int64)
    timesteps = np.zeros(n_steps, dtype=np.int64)

    ep_seeds: list[int] = []
    ep_action_lists: list[list[int]] = []

    ep_idx = 0
    ep_seed = int(seed * 10_000 + ep_idx)
    obs, _ = env.reset(seed=ep_seed)
    ep_seeds.append(ep_seed)
    cur_ep_actions: list[int] = []
    t_in_ep = 0

    for step in range(n_steps):
        if budget is not None:
            budget.consume_collection(1)

        with torch.no_grad():
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device="cpu").unsqueeze(0)
            pi_probs = agent.get_action_probs(obs_t).squeeze(0).numpy().astype(np.float64)

        beh_probs = (1.0 - eps_b) * pi_probs + min_prob
        beh_probs = beh_probs / beh_probs.sum()
        act = int(rng.choice(n_actions, p=beh_probs))

        next_obs, _reward, terminated, truncated, _info = env.step(act)

        states_t[step] = obs
        states_tp1[step] = next_obs
        actions[step] = act
        b_probs[step] = float(beh_probs[act])
        episode_ids[step] = ep_idx
        timesteps[step] = t_in_ep
        cur_ep_actions.append(act)

        t_in_ep += 1
        obs = next_obs

        if (terminated or truncated) and (step + 1 < n_steps):
            ep_action_lists.append(cur_ep_actions)
            ep_idx += 1
            ep_seed = int(seed * 10_000 + ep_idx)
            obs, _ = env.reset(seed=ep_seed)
            ep_seeds.append(ep_seed)
            cur_ep_actions = []
            t_in_ep = 0

    ep_action_lists.append(cur_ep_actions)
    env.close()

    # Pack variable-length episode action lists into CSR offsets + flat array (pickle-free)
    ep_offsets = np.zeros(len(ep_action_lists) + 1, dtype=np.int64)
    for i, seq in enumerate(ep_action_lists):
        ep_offsets[i + 1] = ep_offsets[i] + len(seq)
    ep_actions_flat = np.concatenate(
        [np.asarray(seq, dtype=np.int64) for seq in ep_action_lists]
    )
    ep_seeds_arr = np.asarray(ep_seeds, dtype=np.int64)

    dataset = {
        "states_t": states_t,
        "actions": actions,
        "states_tp1": states_tp1,
        "b_probs": b_probs,
        "episode_ids": episode_ids,
        "timesteps": timesteps,
        "ep_seeds": ep_seeds_arr,
        "ep_offsets": ep_offsets,
        "ep_actions_flat": ep_actions_flat,
    }
    if out_npz is not None:
        out_path = Path(out_npz)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_path, **dataset)
    return dataset


def get_replay_spec_for_step(dataset: dict[str, np.ndarray] | Any, row_idx: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Return ``(episode_seed, prefix_actions, expected_obs)`` to restore row ``row_idx``."""
    ep_id = int(dataset["episode_ids"][row_idx])
    t_step = int(dataset["timesteps"][row_idx])
    ep_seed = int(dataset["ep_seeds"][ep_id])
    start = int(dataset["ep_offsets"][ep_id])
    prefix_actions = np.asarray(dataset["ep_actions_flat"][start : start + t_step], dtype=np.int64)
    expected_obs = np.asarray(dataset["states_t"][row_idx], dtype=np.float32)
    return ep_seed, prefix_actions, expected_obs

