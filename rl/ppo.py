"""CleanRL-style discrete PPO (CPU-only, raw obs/rewards, strict budget accounting)."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical

from envs.lunar_env import make_lunar_env
from rl.evaluate import evaluate_policy
from rl.lora import apply_lora_to_actor


class BudgetExceededError(RuntimeError):
    """Raised if an experiment attempts to exceed its env-step budget B."""


@dataclass
class BudgetCounter:
    """Single source of truth for env-step accounting across data collection and RL."""

    max_budget: int
    rl_steps: int = 0
    collection_steps: int = 0

    @property
    def total_steps(self) -> int:
        return self.rl_steps + self.collection_steps

    @property
    def remaining(self) -> int:
        return self.max_budget - self.total_steps

    def consume_rl(self, steps: int) -> None:
        if steps < 0:
            raise ValueError(f"steps must be non-negative, got {steps}")
        if self.total_steps + steps > self.max_budget:
            raise BudgetExceededError(
                f"RL step overflow: {self.total_steps} + {steps} > {self.max_budget}"
            )
        self.rl_steps += int(steps)

    def consume_collection(self, steps: int) -> None:
        if steps < 0:
            raise ValueError(f"steps must be non-negative, got {steps}")
        if self.total_steps + steps > self.max_budget:
            raise BudgetExceededError(
                f"Collection step overflow: {self.total_steps} + {steps} > {self.max_budget}"
            )
        self.collection_steps += int(steps)

    def to_dict(self) -> dict[str, int]:
        return {
            "max_budget": int(self.max_budget),
            "rl_steps": int(self.rl_steps),
            "collection_steps": int(self.collection_steps),
            "total_steps": int(self.total_steps),
            "remaining": int(self.remaining),
        }


def layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    """Discrete MLP PPO network: 8-256-256-256-out with Tanh activations."""

    def __init__(self, obs_dim: int = 8, act_dim: int = 4):
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.actor_hidden = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
        )
        self.actor_head = layer_init(nn.Linear(256, act_dim), std=0.01)
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x)

    def get_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.actor_head(self.actor_hidden(x))

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.get_logits(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return (
            action,
            probs.log_prob(action),
            probs.entropy(),
            self.critic(x),
            logits,
        )

    @torch.no_grad()
    def get_action_probs(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.get_logits(x)
        return torch.softmax(logits, dim=-1)

    @torch.no_grad()
    def act_deterministic(self, obs: np.ndarray) -> int:
        x = torch.as_tensor(obs, dtype=torch.float32, device="cpu").unsqueeze(0)
        return int(torch.argmax(self.get_logits(x), dim=-1).item())


@dataclass
class PPOConfig:
    env_mode: str = "env_n"
    eval_mode: str = "eval_n"
    env_t_cfg: dict[str, Any] | str | None = None
    total_timesteps: int = 1_000_000
    n_envs: int = 8
    n_steps: int = 256
    gamma: float = 0.999
    gae_lambda: float = 0.98
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    num_minibatches: int = 32
    lr: float = 3e-4
    critic_lr: float | None = None
    anneal_lr: bool = True
    clip_vloss: bool = False  # Essential when rewards are unnormalized (Rule 8)
    target_kl: float | None = 0.02
    eval_every: int = 50_000
    eval_episodes: int = 50
    final_eval_episodes: int = 200
    seed: int = 100
    use_lora: bool = False
    lora_r: int = 8
    lora_alpha: float | None = None


def build_optimizer(
    agent: ActorCritic,
    lr_actor: float,
    lr_critic: float | None = None,
    eps: float = 1e-5,
) -> optim.Adam:
    """Create a fresh Adam optimizer with actor/critic param groups over trainable params only."""
    c_lr = lr_actor if lr_critic is None else lr_critic
    actor_params = [
        p
        for m in (agent.actor_hidden, agent.actor_head)
        for p in m.parameters()
        if p.requires_grad
    ]
    critic_params = [p for p in agent.critic.parameters() if p.requires_grad]
    groups = []
    if actor_params:
        groups.append({"params": actor_params, "lr": lr_actor, "name": "actor"})
    if critic_params:
        groups.append({"params": critic_params, "lr": c_lr, "name": "critic"})
    if not groups:
        raise RuntimeError("No trainable parameters found when building PPO optimizer.")
    return optim.Adam(groups, eps=eps)


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def set_global_seeds(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _make_sync_envs(
    mode: str, env_t_cfg: dict[str, Any] | str | None, n_envs: int
) -> gym.vector.SyncVectorEnv:
    def _thunk():
        return make_lunar_env(mode=mode, env_t_cfg=env_t_cfg)

    return gym.vector.SyncVectorEnv([_thunk for _ in range(n_envs)])


def train_ppo(
    cfg: PPOConfig,
    budget: BudgetCounter | None = None,
    agent: ActorCritic | None = None,
    pi0_ref: ActorCritic | None = None,
    shaping_hook: Any | None = None,
    aux_loss_fn: Callable[..., tuple[torch.Tensor, dict[str, float]]] | None = None,
    out_dir: str | Path | None = None,
    wandb_run: Any | None = None,
    log_prefix: str = "",
) -> dict[str, Any]:
    """Train or fine-tune discrete PPO on CPU with raw obs/rewards and strict budget tracking."""
    device = torch.device("cpu")
    set_global_seeds(cfg.seed)

    if budget is None:
        budget = BudgetCounter(max_budget=cfg.total_timesteps)

    if agent is None:
        agent = ActorCritic().to(device)
        if cfg.use_lora:
            apply_lora_to_actor(agent, r=cfg.lora_r, alpha=cfg.lora_alpha)
    else:
        agent = agent.to(device)

    # Optimizer is always freshly created for warm starts / new rounds
    optimizer = build_optimizer(agent, lr_actor=cfg.lr, lr_critic=cfg.critic_lr)

    envs = _make_sync_envs(cfg.env_mode, cfg.env_t_cfg, cfg.n_envs)
    full_batch_size = cfg.n_envs * cfg.n_steps
    if cfg.total_timesteps % cfg.n_envs != 0:
        raise ValueError(
            f"total_timesteps ({cfg.total_timesteps}) must be divisible by n_envs ({cfg.n_envs})."
        )
    num_updates = int(np.ceil(cfg.total_timesteps / float(full_batch_size)))
    target_mb_size = max(1, full_batch_size // cfg.num_minibatches)

    next_obs_np, _ = envs.reset(seed=[cfg.seed * 100 + i for i in range(cfg.n_envs)])
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(cfg.n_envs, dtype=torch.float32, device=device)

    global_rl_steps = 0
    next_eval_at = cfg.eval_every if cfg.eval_every > 0 else cfg.total_timesteps + 1
    eval_history: list[dict[str, Any]] = []
    train_ep_returns: list[float] = []
    running_ep_returns = np.zeros(cfg.n_envs, dtype=np.float64)
    started = time.perf_counter()

    base_lrs = [group["lr"] for group in optimizer.param_groups]

    for update in range(1, num_updates + 1):
        cur_n_steps = min(cfg.n_steps, (cfg.total_timesteps - global_rl_steps) // cfg.n_envs)
        cur_batch_size = cur_n_steps * cfg.n_envs
        minibatch_size = min(target_mb_size, cur_batch_size)

        obs_buf = torch.zeros((cur_n_steps, cfg.n_envs, 8), dtype=torch.float32, device=device)
        actions_buf = torch.zeros((cur_n_steps, cfg.n_envs), dtype=torch.long, device=device)
        logprobs_buf = torch.zeros((cur_n_steps, cfg.n_envs), dtype=torch.float32, device=device)
        rewards_raw_buf = torch.zeros((cur_n_steps, cfg.n_envs), dtype=torch.float32, device=device)
        dones_buf = torch.zeros((cur_n_steps, cfg.n_envs), dtype=torch.float32, device=device)
        values_buf = torch.zeros((cur_n_steps, cfg.n_envs), dtype=torch.float32, device=device)

        if cfg.anneal_lr and num_updates > 1:
            frac = 1.0 - (update - 1.0) / float(num_updates)
            for group, base_lr in zip(optimizer.param_groups, base_lrs):
                group["lr"] = frac * base_lr

        for step in range(cur_n_steps):
            obs_buf[step] = next_obs
            dones_buf[step] = next_done

            with torch.no_grad():
                action, logprob, _ent, value, _logits = agent.get_action_and_value(next_obs)
                values_buf[step] = value.view(-1)
            actions_buf[step] = action
            logprobs_buf[step] = logprob

            next_obs_np, reward_np, term_np, trunc_np, _infos = envs.step(action.numpy())
            budget.consume_rl(cfg.n_envs)
            global_rl_steps += cfg.n_envs

            done_np = np.logical_or(term_np, trunc_np)
            rewards_raw_buf[step] = torch.as_tensor(reward_np, dtype=torch.float32, device=device)
            running_ep_returns += reward_np
            for i, d in enumerate(done_np):
                if d:
                    train_ep_returns.append(float(running_ep_returns[i]))
                    running_ep_returns[i] = 0.0

            next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(done_np.astype(np.float32), dtype=torch.float32, device=device)

        # Apply batch-level causal shaping hook (S6) before GAE if provided
        shaping_stats: dict[str, float] = {}
        if shaping_hook is not None:
            progress = global_rl_steps / float(cfg.total_timesteps)
            rewards_for_gae, shaping_stats = shaping_hook.shape_batch(
                obs_t=obs_buf,
                actions_t=actions_buf,
                raw_rewards=rewards_raw_buf,
                phase_progress=progress,
            )
        else:
            rewards_for_gae = rewards_raw_buf

        with torch.no_grad():
            next_value = agent.get_value(next_obs).view(1, -1)
            advantages = torch.zeros_like(rewards_for_gae)
            lastgaelam = 0.0
            for t in reversed(range(cur_n_steps)):
                if t == cur_n_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value.squeeze(0)
                else:
                    nextnonterminal = 1.0 - dones_buf[t + 1]
                    nextvalues = values_buf[t + 1]
                delta = rewards_for_gae[t] + cfg.gamma * nextvalues * nextnonterminal - values_buf[t]
                lastgaelam = delta + cfg.gamma * cfg.gae_lambda * nextnonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + values_buf

        b_obs = obs_buf.reshape(-1, 8)
        b_actions = actions_buf.reshape(-1)
        b_logprobs = logprobs_buf.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values_buf.reshape(-1)

        b_inds = np.arange(cur_batch_size)
        approx_kls = []
        entropies = []
        aux_metrics_acc: dict[str, list[float]] = {}
        kl_early_stops = 0

        aux_cache: dict[str, torch.Tensor | None] | None = None
        if aux_loss_fn is not None and hasattr(aux_loss_fn, "prepare_rollout_cache"):
            aux_cache = aux_loss_fn.prepare_rollout_cache(b_obs=b_obs, pi0_ref=pi0_ref)

        for _epoch in range(cfg.update_epochs):
            np.random.shuffle(b_inds)
            epoch_kl_stopped = False
            for start in range(0, cur_batch_size, minibatch_size):
                mb_inds = b_inds[start : start + minibatch_size]
                _, newlogprob, entropy, newvalue, new_logits = agent.get_action_and_value(
                    b_obs[mb_inds], b_actions[mb_inds]
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - logratio).mean()
                    approx_kl_val = float(approx_kl.item())
                    approx_kls.append(approx_kl_val)

                if cfg.target_kl is not None and approx_kl_val > cfg.target_kl:
                    kl_early_stops += 1
                    epoch_kl_stopped = True
                    break

                entropies.append(float(entropy.mean().item()))

                mb_adv = b_advantages[mb_inds]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                newvalue = newvalue.view(-1)
                if cfg.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds], -cfg.clip_coef, cfg.clip_coef
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss

                if aux_loss_fn is not None:
                    aux_kwargs: dict[str, Any] = {}
                    if aux_cache is not None:
                        aux_kwargs["z_mb"] = aux_cache["z_t"][mb_inds]
                        aux_kwargs["mask_mb"] = aux_cache["mask_t"][mb_inds]
                        if aux_cache["log_probs0"] is not None:
                            aux_kwargs["log_probs0_mb"] = aux_cache["log_probs0"][mb_inds]
                    aux_term, aux_info = aux_loss_fn(
                        agent=agent,
                        pi0_ref=pi0_ref,
                        obs=b_obs[mb_inds],
                        logits=new_logits,
                        entropy=entropy,
                        **aux_kwargs,
                    )
                    loss = loss + aux_term
                    for k, v in aux_info.items():
                        aux_metrics_acc.setdefault(k, []).append(float(v))

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    [p for p in agent.parameters() if p.requires_grad],
                    cfg.max_grad_norm,
                )
                optimizer.step()
            if epoch_kl_stopped:
                break

        if global_rl_steps >= next_eval_at:
            ev = evaluate_policy(
                agent=agent,
                mode=cfg.eval_mode,
                env_t_cfg=cfg.env_t_cfg,
                n_episodes=cfg.eval_episodes,
                seed_offset=20_000,
            )
            ev_summary = {
                "rl_steps": int(global_rl_steps),
                "budget_total_steps": int(budget.total_steps),
                "success_landed": float(ev["success_landed_rate"]),
                "solved": float(ev["solved_rate"]),
                "crash_rate": float(ev["crash_rate"]),
                "return_original": float(ev["mean_return_original"]),
                "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
                "entropy": float(np.mean(entropies)) if entropies else 0.0,
                "mean_raw_step_reward": float(rewards_raw_buf.mean().item()),
            }
            if shaping_stats:
                ev_summary.update(shaping_stats)
            for k, vals in aux_metrics_acc.items():
                ev_summary[k] = float(np.mean(vals))
            eval_history.append(ev_summary)
            if wandb_run is not None:
                wandb_run.log(
                    {f"{log_prefix}eval/{k}": v for k, v in ev_summary.items()},
                    step=budget.total_steps,
                )
            next_eval_at += cfg.eval_every

    envs.close()
    elapsed = time.perf_counter() - started

    result: dict[str, Any] = {
        "config": asdict(cfg),
        "budget": budget.to_dict(),
        "git_commit": get_git_commit(),
        "elapsed_seconds": float(elapsed),
        "train_episodes_completed": len(train_ep_returns),
        "train_last20_return": float(np.mean(train_ep_returns[-20:])) if train_ep_returns else None,
        "eval_history": eval_history,
    }

    if cfg.final_eval_episodes > 0:
        final_t = evaluate_policy(
            agent=agent,
            mode="eval_t" if cfg.eval_mode != "eval_t2" else "eval_t2",
            env_t_cfg=cfg.env_t_cfg,
            n_episodes=cfg.final_eval_episodes,
            seed_offset=30_000,
        )
        final_n = evaluate_policy(
            agent=agent,
            mode="eval_n",
            env_t_cfg=None,
            n_episodes=cfg.final_eval_episodes,
            seed_offset=40_000,
        )
        result["final_eval_env_t"] = final_t
        result["final_eval_env_n"] = final_n

    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        torch.save(agent.state_dict(), out_path / "model.pt")
        (out_path / "train_summary.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )

    return {"agent": agent, "summary": result}
