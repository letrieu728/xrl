"""Unit tests for LoRALinear and actor-only LoRA adaptation."""

from __future__ import annotations

import torch

from rl.lora import LoRALinear, actor_parameter_stats, apply_lora_to_actor, lora_disabled
from rl.ppo import ActorCritic, build_optimizer


def test_lora_output_equals_base_at_init() -> None:
    torch.manual_seed(0)
    base_agent = ActorCritic()
    lora_agent = ActorCritic()
    lora_agent.load_state_dict(base_agent.state_dict())
    apply_lora_to_actor(lora_agent, r=8)

    x = torch.randn(32, 8)
    with torch.no_grad():
        base_logits = base_agent.get_logits(x)
        lora_logits = lora_agent.get_logits(x)
        base_val = base_agent.get_value(x)
        lora_val = lora_agent.get_value(x)

    assert torch.max(torch.abs(base_logits - lora_logits)).item() == 0.0
    assert torch.max(torch.abs(base_val - lora_val)).item() == 0.0


def test_lora_trainable_params_and_optimizer_isolation() -> None:
    torch.manual_seed(1)
    agent = ActorCritic()
    apply_lora_to_actor(agent, r=8)

    # Check frozen vs trainable flags
    for mod in agent.actor_hidden:
        if isinstance(mod, LoRALinear):
            assert mod.base.weight.requires_grad is False
            assert mod.base.bias.requires_grad is False
            assert mod.lora_A.requires_grad is True
            assert mod.lora_B.requires_grad is True
    for p in agent.actor_head.parameters():
        assert p.requires_grad is True
    for p in agent.critic.parameters():
        assert p.requires_grad is True

    opt = build_optimizer(agent, lr_actor=1e-3, lr_critic=1e-3)
    opt_param_ids = {id(p) for g in opt.param_groups for p in g["params"]}
    expected_ids = {id(p) for p in agent.parameters() if p.requires_grad}
    assert opt_param_ids == expected_ids

    base_weights_before = [
        m.base.weight.detach().clone()
        for m in agent.actor_hidden
        if isinstance(m, LoRALinear)
    ]

    x = torch.randn(16, 8)
    _a, logprob, _ent, val, _ = agent.get_action_and_value(x)
    loss = -logprob.mean() + val.pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

    for m, w_before in zip(
        [m for m in agent.actor_hidden if isinstance(m, LoRALinear)], base_weights_before
    ):
        assert m.base.weight.grad is None
        assert torch.equal(m.base.weight, w_before)

    # After an update step, LoRA diverges from disabled base output
    with torch.no_grad():
        logits_adapted = agent.get_logits(x)
        with lora_disabled(agent):
            logits_disabled = agent.get_logits(x)
    assert torch.max(torch.abs(logits_adapted - logits_disabled)).item() > 0.0


def test_lora_parameter_ratios_measured() -> None:
    ratios = {}
    for r in (4, 8, 16):
        agent = ActorCritic()
        apply_lora_to_actor(agent, r=r)
        stats = actor_parameter_stats(agent)
        ratios[r] = stats
        print(
            f"r={r}: trainable_actor={stats['trainable_actor_params']} / "
            f"base_actor={stats['base_actor_params']} "
            f"({100.0 * stats['trainable_ratio_vs_base_actor']:.2f}% vs base, "
            f"{100.0 * stats['trainable_ratio_vs_total_actor']:.2f}% vs total)"
        )
    assert 0.04 <= ratios[4]["trainable_ratio_vs_base_actor"] <= 0.05
    assert 0.08 <= ratios[8]["trainable_ratio_vs_base_actor"] <= 0.09
    assert 0.15 <= ratios[16]["trainable_ratio_vs_base_actor"] <= 0.17

