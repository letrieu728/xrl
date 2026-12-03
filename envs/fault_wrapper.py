"""Optional actuator-fault wrapper (Env-T2): drops main-engine action with probability p."""

from __future__ import annotations

import gymnasium as gym


class FaultWrapper(gym.Wrapper):
    """Ignore main-engine discrete action (action == 2) with probability ``fault_prob``.

    Uses ``self.env.unwrapped.np_random`` so replay-based seeding with ``cont_seed``
    remains deterministic across evaluations and counterfactual rollouts.
    """

    def __init__(self, env: gym.Env, fault_prob: float = 0.3):
        super().__init__(env)
        if not 0.0 <= fault_prob <= 1.0:
            raise ValueError(f"fault_prob must be in [0, 1], got {fault_prob}")
        self.fault_prob = float(fault_prob)

    def step(self, action: int):
        act = int(action)
        fault_injected = False
        if act == 2 and self.env.unwrapped.np_random.random() < self.fault_prob:
            act = 0
            fault_injected = True
        obs, reward, terminated, truncated, info = self.env.step(act)
        out_info = dict(info)
        out_info["fault_injected"] = fault_injected
        out_info["effective_action"] = act
        return obs, reward, terminated, truncated, out_info

