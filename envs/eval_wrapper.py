"""Evaluation wrapper recording original-reward LunarLander outcome metrics."""

from __future__ import annotations

import gymnasium as gym


class EvalWrapper(gym.Wrapper):
    """Wrap an unshaped LunarLander environment to record episode evaluation metrics.

    Must wrap the original environment (Env-N or Env-T-dense), never a sparse or
    causally shaped environment (Non-negotiable Rule 3).
    """

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self._ep_return: float = 0.0
        self._ep_length: int = 0

    def reset(self, **kwargs):
        self._ep_return = 0.0
        self._ep_length = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        r = float(reward)
        self._ep_return += r
        self._ep_length += 1

        out_info = dict(info)
        if terminated or truncated:
            success_landed = bool(terminated and r >= 100.0)
            crash = bool(terminated and r <= -100.0)
            solved = bool(self._ep_return >= 200.0)
            timeout = bool(truncated and not terminated)
            out_info["eval_episode"] = {
                "return_original": float(self._ep_return),
                "length": int(self._ep_length),
                "final_reward": r,
                "success_landed": success_landed,
                "solved": solved,
                "crash": crash,
                "timeout": timeout,
                "terminated": bool(terminated),
                "truncated": bool(truncated),
            }
        return obs, reward, terminated, truncated, out_info

