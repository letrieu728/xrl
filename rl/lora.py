"""LoRA layers and actor-only adaptation utilities for discrete PPO."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper: y = W0 x + b0 + (alpha / r) * B (A x).

    - ``base`` weights and bias are frozen (``requires_grad = False``).
    - ``lora_A`` is initialized from N(0, init_std^2).
    - ``lora_B`` is initialized to zeros so initial output equals base output exactly.
    """

    def __init__(
        self,
        base: nn.Linear,
        r: int,
        alpha: float | None = None,
        init_std: float = 0.02,
    ):
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be positive, got {r}")
        if not isinstance(base, nn.Linear):
            raise TypeError(f"Expected nn.Linear base layer, got {type(base)}")

        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = int(r)
        self.alpha = float(2 * r if alpha is None else alpha)
        self.scaling = self.alpha / self.r
        self.enabled = True

        self.lora_A = nn.Parameter(torch.empty(self.r, self.in_features))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, self.r))
        nn.init.normal_(self.lora_A, mean=0.0, std=init_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        delta = (x @ self.lora_A.t()) @ self.lora_B.t()
        return out + self.scaling * delta


def apply_lora_to_actor(agent: nn.Module, r: int, alpha: float | None = None) -> nn.Module:
    """Apply LoRALinear to the 3 hidden Linear layers of ``agent.actor_hidden``.

    Actor output head (``agent.actor_head``) and entire critic (``agent.critic``)
    remain fully trainable. Base hidden weights/biases are frozen.
    """
    hidden_layers = agent.actor_hidden
    replaced = 0
    for idx, module in enumerate(hidden_layers):
        if isinstance(module, nn.Linear):
            hidden_layers[idx] = LoRALinear(module, r=r, alpha=alpha)
            replaced += 1
        elif isinstance(module, LoRALinear):
            raise RuntimeError("LoRA already applied to actor_hidden.")
    if replaced != 3:
        raise RuntimeError(f"Expected 3 actor hidden Linear layers, replaced {replaced}.")

    for p in agent.actor_head.parameters():
        p.requires_grad_(True)
    for p in agent.critic.parameters():
        p.requires_grad_(True)
    return agent


@contextmanager
def lora_disabled(agent: nn.Module) -> Iterator[None]:
    """Temporarily disable LoRA residual deltas (keeps base forward intact)."""
    lora_modules = [m for m in agent.modules() if isinstance(m, LoRALinear)]
    prev_states = [m.enabled for m in lora_modules]
    try:
        for m in lora_modules:
            m.enabled = False
        yield
    finally:
        for m, state in zip(lora_modules, prev_states):
            m.enabled = state


def actor_parameter_stats(agent: nn.Module) -> dict[str, float | int]:
    """Measure exact actor and critic parameter counts and trainable ratios."""
    actor_modules = [agent.actor_hidden, agent.actor_head]
    total_actor_params = sum(p.numel() for m in actor_modules for p in m.parameters())
    trainable_actor_params = sum(
        p.numel() for m in actor_modules for p in m.parameters() if p.requires_grad
    )
    lora_params = sum(
        p.numel()
        for m in agent.actor_hidden.modules()
        if isinstance(m, LoRALinear)
        for p in (m.lora_A, m.lora_B)
    )
    base_actor_params = total_actor_params - lora_params
    head_params = sum(p.numel() for p in agent.actor_head.parameters())
    critic_total = sum(p.numel() for p in agent.critic.parameters())
    critic_trainable = sum(p.numel() for p in agent.critic.parameters() if p.requires_grad)

    return {
        "base_actor_params": int(base_actor_params),
        "lora_params": int(lora_params),
        "actor_head_params": int(head_params),
        "total_actor_params": int(total_actor_params),
        "trainable_actor_params": int(trainable_actor_params),
        "trainable_ratio_vs_base_actor": float(trainable_actor_params / base_actor_params),
        "trainable_ratio_vs_total_actor": float(trainable_actor_params / total_actor_params),
        "critic_total_params": int(critic_total),
        "critic_trainable_params": int(critic_trainable),
    }

