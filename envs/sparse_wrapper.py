"""Sparse reward wrapper removing Gymnasium LunarLander potential shaping."""

from __future__ import annotations

import gymnasium as gym
import numpy as np


def compute_potential(obs: np.ndarray) -> float:
    """Compute LunarLander's internal potential shaping term S(obs).

    Matches gymnasium.envs.box2d.lunar_lander.LunarLander.step lines 637-643:
    S(obs) = -100*sqrt(x^2 + y^2) - 100*sqrt(vx^2 + vy^2) - 100*|theta|
             + 10*leg1 + 10*leg2
    """
    x, y, vx, vy, theta, _omega, leg1, leg2 = np.asarray(obs, dtype=np.float64)
    return float(
        -100.0 * np.sqrt(x * x + y * y)
        - 100.0 * np.sqrt(vx * vx + vy * vy)
        - 100.0 * abs(theta)
        + 10.0 * leg1
        + 10.0 * leg2
    )


class SparseLunarWrapper(gym.Wrapper):
    """Strip potential-based reward shaping while preserving fuel costs and terminal +/-100.

    In gymnasium's LunarLander:
    - ``reset()`` internally calls ``step(0)`` once to set ``prev_shaping``.
    - Non-terminal steps return ``(S_t - S_{t-1}) - fuel_cost``.
    - Terminal steps (crash/out-of-bounds or landed asleep) override ``reward`` with
      exact ``-100`` or ``+100`` (ignoring shaping diff and fuel cost on that step).
    - ``TimeLimit`` truncation (``truncated=True, terminated=False``) keeps the
      non-terminal step reward, so we still subtract ``S_t - S_{t-1}`` unless
      ``terminated`` is True.
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._prev_s: float | None = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_s = compute_potential(obs)
        return obs, info

    def step(self, action):
        if self._prev_s is None:
            raise RuntimeError("SparseLunarWrapper.step() called before reset().")
        obs, reward, terminated, truncated, info = self.env.step(action)
        curr_s = compute_potential(obs)
        orig_reward = float(reward)
        if terminated:
            r_sparse = orig_reward
        else:
            r_sparse = orig_reward - (curr_s - self._prev_s)
        self._prev_s = curr_s

        out_info = dict(info)
        out_info["original_reward"] = orig_reward
        return obs, float(r_sparse), terminated, truncated, out_info

