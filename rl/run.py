"""Unified CLI & library runner for configs C0..C9 across E1 (sparse) and E2 (dense)."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import yaml

from causal.novelty import NoveltyDetector
from rl.aux_loss import CausalAuxLoss
from rl.evaluate import evaluate_policy
from rl.lora import actor_parameter_stats, apply_lora_to_actor
from rl.ppo import ActorCritic, BudgetCounter, PPOConfig, get_git_commit, train_ppo
from rl.shaping import ShapingHook, load_causal_predictor


REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_repo_path(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    alt = REPO_ROOT / p
    if alt.exists():
        return alt
    return p


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with open(_resolve_repo_path(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_env_mode(cfg_dict: dict[str, Any], regime: str) -> str:
    """Map regime (E1/E2) and config override to LunarLander env mode."""
    override = cfg_dict.get("env_mode_override")
    if override is not None:
        return str(override)
    reg = regime.upper()
    if reg == "E1":
        return "env_t_sparse"
    if reg == "E2":
        return "env_t_dense"
    raise ValueError(f"Unknown regime '{regime}'; expected E1 or E2.")


def load_experiment_config(
    config_path: str | Path,
    regime: str = "E1",
    k_rounds_override: int | None = None,
    budget_override: int | None = None,
    lr_override: float | None = None,
    lora_r_override: int | None = None,
    shaping_lambda_override: float | None = None,
    shaping_clip_override: float | None = None,
    eval_every_override: int | None = None,
    eval_episodes_override: int | None = None,
    final_eval_episodes_override: int | None = None,
) -> dict[str, Any]:
    """Load YAML config and apply optional overrides while preserving budget invariants."""
    cfg = _load_yaml(config_path)
    cfg = copy.deepcopy(cfg)
    cfg["regime"] = regime.upper()
    cfg["resolved_env_mode"] = resolve_env_mode(cfg, cfg["regime"])
    if k_rounds_override is not None:
        cfg["k_rounds"] = int(k_rounds_override)
    if budget_override is not None:
        cfg["total_budget"] = int(budget_override)
    if lr_override is not None:
        cfg["ppo"]["lr"] = float(lr_override)
    if lora_r_override is not None:
        cfg["lora_r"] = int(lora_r_override)
        cfg["lora_alpha"] = int(2 * int(lora_r_override))
    if shaping_lambda_override is not None:
        cfg["shaping_lambda"] = float(shaping_lambda_override)
    if shaping_clip_override is not None:
        cfg["shaping_clip"] = float(shaping_clip_override)
    if eval_every_override is not None:
        cfg["ppo"]["eval_every"] = int(eval_every_override)
    if eval_episodes_override is not None:
        cfg["ppo"]["eval_episodes"] = int(eval_episodes_override)
    if final_eval_episodes_override is not None:
        cfg["ppo"]["final_eval_episodes"] = int(final_eval_episodes_override)
    return cfg


def compute_budget_plan(cfg: dict[str, Any]) -> dict[str, int]:
    """Compute exact per-round collection & RL step allocation summing to total_budget."""
    total_budget = int(cfg["total_budget"])
    is_causal = bool(cfg.get("is_causal", False))
    k_rounds = int(cfg.get("k_rounds", 1))
    n_envs = int(cfg["ppo"]["n_envs"])

    if total_budget == 0 or k_rounds == 0:
        return {
            "total_budget": 0,
            "k_rounds": 0,
            "collection_per_round": 0,
            "rl_per_round": 0,
            "total_collection": 0,
            "total_rl": 0,
        }

    if not is_causal:
        if total_budget % n_envs != 0:
            raise ValueError(f"total_budget={total_budget} not divisible by n_envs={n_envs}")
        return {
            "total_budget": total_budget,
            "k_rounds": 1,
            "collection_per_round": 0,
            "rl_per_round": total_budget,
            "total_collection": 0,
            "total_rl": total_budget,
        }

    if k_rounds < 1:
        raise ValueError(f"Causal config requires k_rounds >= 1, got {k_rounds}")
    coll_per_round = int(cfg.get("collection_steps_per_round", 100_000))
    total_collection = k_rounds * coll_per_round
    total_rl = total_budget - total_collection
    if total_rl <= 0:
        raise ValueError(
            f"total_rl={total_rl} <= 0 (total_budget={total_budget}, total_collection={total_collection})"
        )
    if total_rl % k_rounds != 0:
        raise ValueError(f"total_rl={total_rl} must divide evenly across k_rounds={k_rounds}")
    rl_per_round = total_rl // k_rounds
    if rl_per_round % n_envs != 0:
        raise ValueError(f"rl_per_round={rl_per_round} not divisible by n_envs={n_envs}")
    return {
        "total_budget": total_budget,
        "k_rounds": k_rounds,
        "collection_per_round": coll_per_round,
        "rl_per_round": rl_per_round,
        "total_collection": total_collection,
        "total_rl": total_rl,
    }


def _build_ppo_config(cfg: dict[str, Any], rl_steps: int, seed: int) -> PPOConfig:
    p = cfg["ppo"]
    env_t_cfg = cfg.get("env_t_cfg", "configs/env_t.yaml")
    if isinstance(env_t_cfg, (str, Path)) and _resolve_repo_path(env_t_cfg).exists():
        env_t_resolved: dict[str, Any] | str = _load_yaml(env_t_cfg)
    else:
        env_t_resolved = env_t_cfg

    return PPOConfig(
        env_mode=cfg["resolved_env_mode"],
        eval_mode="eval_t",
        env_t_cfg=env_t_resolved,
        total_timesteps=int(rl_steps),
        n_envs=int(p["n_envs"]),
        n_steps=int(p["n_steps"]),
        gamma=float(p["gamma"]),
        gae_lambda=float(p["gae_lambda"]),
        clip_coef=float(p["clip_coef"]),
        ent_coef=float(p["ent_coef"]),
        vf_coef=float(p["vf_coef"]),
        max_grad_norm=float(p["max_grad_norm"]),
        update_epochs=int(p["update_epochs"]),
        num_minibatches=int(p["num_minibatches"]),
        lr=float(p["lr"]),
        critic_lr=None if p.get("critic_lr") is None else float(p["critic_lr"]),
        anneal_lr=bool(p["anneal_lr"]),
        clip_vloss=bool(p["clip_vloss"]),
        target_kl=None if p.get("target_kl") is None else float(p["target_kl"]),
        eval_every=int(p["eval_every"]),
        eval_episodes=int(p["eval_episodes"]),
        final_eval_episodes=int(p["final_eval_episodes"]),
        seed=int(seed),
        use_lora=bool(cfg.get("use_lora", False)),
        lora_r=int(cfg.get("lora_r", 8)),
        lora_alpha=None if cfg.get("lora_alpha") is None else float(cfg["lora_alpha"]),
    )


def run_experiment(
    cfg: dict[str, Any],
    seed: int = 100,
    pi0_ckpt: str | Path | None = None,
    round_artifacts: dict[int, dict[str, Any]] | None = None,
    collect_round_fn: Callable[[int, ActorCritic, BudgetCounter, int], dict[str, Any]] | None = None,
    out_dir: str | Path | None = None,
    wandb_run: Any | None = None,
) -> dict[str, Any]:
    """Execute any config C0..C9 with strict single BudgetCounter accounting."""
    budget_plan = compute_budget_plan(cfg)
    budget = BudgetCounter(max_budget=budget_plan["total_budget"])

    agent = ActorCritic()
    if bool(cfg.get("warm_start", True)) and pi0_ckpt is not None:
        agent.load_state_dict(torch.load(pi0_ckpt, map_location="cpu", weights_only=True))

    pi0_ref = copy.deepcopy(agent)
    pi0_ref.eval()
    for param in pi0_ref.parameters():
        param.requires_grad_(False)

    if bool(cfg.get("use_lora", False)):
        apply_lora_to_actor(
            agent,
            r=int(cfg.get("lora_r", 8)),
            alpha=cfg.get("lora_alpha"),
        )

    param_stats = actor_parameter_stats(agent)
    env_t_cfg = cfg.get("env_t_cfg", "configs/env_t.yaml")
    if isinstance(env_t_cfg, (str, Path)) and _resolve_repo_path(env_t_cfg).exists():
        env_t_resolved = _load_yaml(env_t_cfg)
    else:
        env_t_resolved = env_t_cfg

    # C0: zero-shot evaluation only
    if budget_plan["total_budget"] == 0:
        n_fin = int(cfg["ppo"]["final_eval_episodes"])
        final_t = evaluate_policy(agent, mode="eval_t", env_t_cfg=env_t_resolved, n_episodes=n_fin, seed_offset=30_000)
        final_n = evaluate_policy(agent, mode="eval_n", env_t_cfg=None, n_episodes=n_fin, seed_offset=40_000)
        summary = {
            "config_name": cfg["name"],
            "regime": cfg["regime"],
            "seed": int(seed),
            "budget_plan": budget_plan,
            "budget": budget.to_dict(),
            "param_stats": param_stats,
            "final_eval_env_t": final_t,
            "final_eval_env_n": final_n,
            "retention": 1.0,
            "git_commit": get_git_commit(),
        }
        if out_dir is not None:
            op = Path(out_dir)
            op.mkdir(parents=True, exist_ok=True)
            (op / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return {"agent": agent, "summary": summary}

    round_summaries: list[dict[str, Any]] = []
    k_rounds = budget_plan["k_rounds"]
    rl_per_round = budget_plan["rl_per_round"]
    coll_per_round = budget_plan["collection_per_round"]

    all_shaping_batches: list[dict[str, float]] = []

    for r_idx in range(k_rounds):
        shaping_hook: ShapingHook | None = None
        aux_loss_fn: CausalAuxLoss | None = None

        if bool(cfg.get("is_causal", False)):
            if round_artifacts is not None and r_idx in round_artifacts:
                # Reused round-0 D/surrogate/kNN MUST still pay its collection step cost!
                budget.consume_collection(coll_per_round)
                art = round_artifacts[r_idx]
            elif collect_round_fn is not None:
                art = collect_round_fn(r_idx, agent, budget, coll_per_round)
            else:
                raise ValueError(
                    f"Causal round {r_idx} requires cached round_artifacts or collect_round_fn."
                )

            novelty = art["novelty"]
            if isinstance(novelty, (str, Path)):
                novelty = NoveltyDetector.load(novelty)
            causal_model = art.get("causal_model")
            if causal_model is None:
                causal_model = load_causal_predictor(
                    causal_source=str(cfg.get("causal_source", "knn")),
                    knn_path=art.get("knn_path"),
                    surrogate_path=art.get("surrogate_path"),
                    bart_tau_npz_path=art.get("bart_tau_npz_path"),
                    c5b_ckpt_path=art.get("c5b_ckpt_path"),
                    novelty=novelty,
                    seed=seed + r_idx,
                )

            if bool(cfg.get("shaping_enabled", False)):
                shaping_hook = ShapingHook(
                    causal_model=causal_model,
                    novelty=novelty,
                    lam=float(cfg.get("shaping_lambda", 0.1)),
                    clip_c=float(cfg.get("shaping_clip", 3.0)),
                    decay_start=float(cfg.get("shaping_decay_start", 0.8)),
                )
            if bool(cfg.get("aux_loss_enabled", False)):
                assert shaping_hook is not None
                aux_loss_fn = CausalAuxLoss(
                    shaping_hook=shaping_hook,
                    beta=float(cfg.get("aux_beta", 0.05)),
                    alpha_h=float(cfg.get("aux_alpha_h", 0.0)),
                    alpha_kl=float(cfg.get("aux_alpha_kl", 0.1)),
                )

        ppo_cfg = _build_ppo_config(cfg, rl_steps=rl_per_round, seed=seed + r_idx * 1000)
        # Defer full 200-ep Env-N + Env-T final eval until the final round to avoid redundant work
        if r_idx < k_rounds - 1:
            ppo_cfg.final_eval_episodes = 0

        round_out = None if out_dir is None else Path(out_dir) / f"round_{r_idx}"
        out = train_ppo(
            cfg=ppo_cfg,
            budget=budget,
            agent=agent,
            pi0_ref=pi0_ref,
            shaping_hook=shaping_hook,
            aux_loss_fn=aux_loss_fn,
            out_dir=round_out,
            wandb_run=wandb_run,
            log_prefix=f"r{r_idx}/" if k_rounds > 1 else "",
        )
        agent = out["agent"]
        rs = dict(out["summary"])
        if shaping_hook is not None and shaping_hook.batch_stats_history:
            all_shaping_batches.extend(shaping_hook.batch_stats_history)
            rs["shaping_summary"] = {
                "median_abs_across_batches": float(
                    np.median([s["shaping/median_abs"] for s in shaping_hook.batch_stats_history])
                ),
                "mean_abs_across_batches": float(
                    np.mean([s["shaping/mean_abs"] for s in shaping_hook.batch_stats_history])
                ),
                "mean_active_fraction": float(
                    np.mean([s["shaping/active_fraction"] for s in shaping_hook.batch_stats_history])
                ),
            }
        round_summaries.append(rs)

    if budget.total_steps != budget_plan["total_budget"]:
        raise RuntimeError(
            f"Budget mismatch after experiment: total={budget.total_steps} != {budget_plan['total_budget']}"
        )

    final_summary = round_summaries[-1]
    summary = {
        "config_name": cfg["name"],
        "regime": cfg["regime"],
        "resolved_env_mode": cfg["resolved_env_mode"],
        "seed": int(seed),
        "budget_plan": budget_plan,
        "budget": budget.to_dict(),
        "param_stats": param_stats,
        "rounds": round_summaries,
        "final_eval_env_t": final_summary.get("final_eval_env_t"),
        "final_eval_env_n": final_summary.get("final_eval_env_n"),
        "shaping_overall": (
            {
                "n_batches": len(all_shaping_batches),
                "median_abs_shaping": float(
                    np.median([s["shaping/median_abs"] for s in all_shaping_batches])
                ),
                "mean_abs_shaping": float(
                    np.mean([s["shaping/mean_abs"] for s in all_shaping_batches])
                ),
                "p95_abs_shaping": float(
                    np.median([s["shaping/p95_abs"] for s in all_shaping_batches])
                ),
                "mean_active_fraction": float(
                    np.mean([s["shaping/active_fraction"] for s in all_shaping_batches])
                ),
            }
            if all_shaping_batches
            else None
        ),
        "git_commit": get_git_commit(),
    }

    if out_dir is not None:
        op = Path(out_dir)
        op.mkdir(parents=True, exist_ok=True)
        torch.save(agent.state_dict(), op / "final_model.pt")
        (op / "experiment_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return {"agent": agent, "summary": summary}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CausalXRL adaptation experiment C0..C9.")
    parser.add_argument("--config", required=True, help="Path to configs/c*.yaml")
    parser.add_argument("--regime", default="E1", choices=["E1", "E2"])
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--k-rounds", type=int, default=None)
    parser.add_argument("--budget-override", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lora-r", type=int, default=None)
    parser.add_argument("--shaping-lambda", type=float, default=None)
    parser.add_argument("--pi0-ckpt", type=str, default=None)
    parser.add_argument("--knn-path", type=str, default=None)
    parser.add_argument("--novelty-path", type=str, default=None)
    parser.add_argument("--bart-tau-path", type=str, default=None)
    parser.add_argument("--c5b-ckpt", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    args = parser.parse_args()

    cfg = load_experiment_config(
        args.config,
        regime=args.regime,
        k_rounds_override=args.k_rounds,
        budget_override=args.budget_override,
        lr_override=args.lr,
        lora_r_override=args.lora_r,
        shaping_lambda_override=args.shaping_lambda,
    )
    round_artifacts = None
    if bool(cfg.get("is_causal", False)):
        if args.novelty_path is None:
            raise ValueError("--novelty-path is required for CLI causal runs.")
        round_artifacts = {
            0: {
                "novelty": args.novelty_path,
                "knn_path": args.knn_path,
                "bart_tau_npz_path": args.bart_tau_path,
                "c5b_ckpt_path": args.c5b_ckpt,
            }
        }
    res = run_experiment(
        cfg=cfg,
        seed=args.seed,
        pi0_ckpt=args.pi0_ckpt,
        round_artifacts=round_artifacts,
        out_dir=args.out_dir,
    )
    print(json.dumps(res["summary"], indent=2))


if __name__ == "__main__":
    main()

