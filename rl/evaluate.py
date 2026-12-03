"""Deterministic original-reward evaluation for LunarLander policies."""

from __future__ import annotations

from typing import Any

import numpy as np

from envs.lunar_env import make_lunar_env


def evaluate_policy(
    agent: Any,
    mode: str = "eval_t",
    env_t_cfg: dict[str, Any] | str | None = None,
    n_episodes: int = 200,
    seed_offset: int = 30_000,
) -> dict[str, Any]:
    """Evaluate a policy deterministically (argmax) using EvalWrapper (original reward).

    Args:
        agent: Policy exposing ``act_deterministic(obs) -> int`` (or callable ``agent(obs)``).
        mode: ``eval_n``, ``eval_t``, or ``eval_t2``.
        env_t_cfg: Wind configuration dict or YAML path for ``eval_t``/``eval_t2``.
        n_episodes: Number of evaluation episodes.
        seed_offset: Episode seed offset (episode i uses seed ``seed_offset + i``).
    """
    env = make_lunar_env(mode=mode, env_t_cfg=env_t_cfg)
    episodes: list[dict[str, Any]] = []

    try:
        for i in range(n_episodes):
            ep_seed = int(seed_offset + i)
            obs, _ = env.reset(seed=ep_seed)
            done = False
            ep_info = None
            while not done:
                if hasattr(agent, "act_deterministic"):
                    action = agent.act_deterministic(obs)
                else:
                    action = int(agent(obs))
                obs, _reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                if done:
                    ep_info = dict(info["eval_episode"])
                    ep_info["seed"] = ep_seed
            episodes.append(ep_info)
    finally:
        env.close()

    returns = np.array([e["return_original"] for e in episodes], dtype=np.float64)
    lengths = np.array([e["length"] for e in episodes], dtype=np.float64)
    landed = np.array([e["success_landed"] for e in episodes], dtype=np.float64)
    solved = np.array([e["solved"] for e in episodes], dtype=np.float64)
    crashes = np.array([e["crash"] for e in episodes], dtype=np.float64)
    timeouts = np.array([e["timeout"] for e in episodes], dtype=np.float64)

    return {
        "mode": mode,
        "n_episodes": int(n_episodes),
        "seed_offset": int(seed_offset),
        "mean_return_original": float(np.mean(returns)),
        "std_return_original": float(np.std(returns)),
        "median_return_original": float(np.median(returns)),
        "success_landed_rate": float(np.mean(landed)),
        "solved_rate": float(np.mean(solved)),
        "crash_rate": float(np.mean(crashes)),
        "timeout_rate": float(np.mean(timeouts)),
        "mean_length": float(np.mean(lengths)),
    }

