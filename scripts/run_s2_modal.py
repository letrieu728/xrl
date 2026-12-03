"""Modal Stage S2 runner: train pi0 (Env-N), calibrate Env-T grid, train C9 oracle (2M), run Gate G3."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal

from gates.g3 import evaluate_g3
from modal_app.images import get_volume, get_wandb_secret, rl_image
from scripts.calibrate_env_t import (
    TURB_GRID,
    WIND_GRID,
    evaluate_wind_cell,
    select_best_wind_setting,
    write_env_t_config,
)

app = modal.App("causalxrl-s2-ppo-oracle")
vol = get_volume()
wandb_secret = get_wandb_secret()

TUNE_SEEDS = [100, 101]


@app.function(
    image=rl_image,
    cpu=4,
    memory=4096,
    timeout=1800,
    retries=1,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def train_pi0_remote(seed: int, total_timesteps: int = 1_000_000, lr: float = 3e-4) -> dict[str, Any]:
    import os

    import wandb

    from rl.ppo import BudgetCounter, PPOConfig, get_git_commit, train_ppo

    os.environ.setdefault("WANDB_MODE", "online")
    out_dir = Path(f"/vol/s2/pi0_seed{seed}")
    cfg = PPOConfig(
        env_mode="env_n",
        eval_mode="eval_n",
        total_timesteps=total_timesteps,
        n_envs=8,
        n_steps=256,
        gamma=0.999,
        gae_lambda=0.98,
        clip_coef=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        update_epochs=4,
        num_minibatches=32,
        lr=lr,
        anneal_lr=True,
        clip_vloss=False,
        eval_every=50_000,
        eval_episodes=50,
        final_eval_episodes=200,
        seed=seed,
    )
    run = wandb.init(
        project="causalxrl-lunarlander",
        name=f"s2-pi0-seed{seed}",
        group="s2-pi0",
        tags=["S2", "pi0", f"seed-{seed}", "env-n"],
        config={**asdict(cfg), "git_commit": get_git_commit()},
        reinit=True,
    )
    try:
        out = train_ppo(
            cfg=cfg,
            budget=BudgetCounter(max_budget=total_timesteps),
            out_dir=out_dir,
            wandb_run=run,
            log_prefix="pi0/",
        )
        final_n = out["summary"]["final_eval_env_n"]
        run.summary["final_env_n_return"] = final_n["mean_return_original"]
        run.summary["final_env_n_success"] = final_n["success_landed_rate"]
    finally:
        run.finish()

    vol.commit()
    return {
        "seed": seed,
        "checkpoint": str(out_dir / "model.pt"),
        "final_eval_env_n": out["summary"]["final_eval_env_n"],
        "elapsed_seconds": out["summary"]["elapsed_seconds"],
    }


@app.function(
    image=rl_image,
    cpu=2,
    memory=2048,
    timeout=600,
    retries=1,
    volumes={"/vol": vol},
)
def eval_wind_cell_remote(
    wind_power: float,
    turbulence_power: float,
    seeds: list[int],
    n_episodes: int = 50,
) -> dict[str, Any]:
    vol.reload()
    ckpts = [Path(f"/vol/s2/pi0_seed{s}/model.pt") for s in seeds]
    return evaluate_wind_cell(
        pi0_checkpoints=ckpts,
        wind_power=wind_power,
        turbulence_power=turbulence_power,
        n_episodes=n_episodes,
        seed_offset=25_000,
    )


@app.function(
    image=rl_image,
    cpu=2,
    memory=2048,
    timeout=600,
    volumes={"/vol": vol},
)
def eval_pi0_on_calibrated_env_t(
    seed: int, env_t_cfg: dict[str, Any], n_episodes: int = 200
) -> dict[str, Any]:
    import torch

    from rl.evaluate import evaluate_policy
    from rl.ppo import ActorCritic

    vol.reload()
    ckpt = Path(f"/vol/s2/pi0_seed{seed}/model.pt")
    agent = ActorCritic()
    agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    agent.eval()
    return evaluate_policy(
        agent=agent,
        mode="eval_t",
        env_t_cfg=env_t_cfg,
        n_episodes=n_episodes,
        seed_offset=30_000,
    )


@app.function(
    image=rl_image,
    cpu=4,
    memory=4096,
    timeout=4800,
    retries=3,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def train_c9_remote(
    seed: int,
    env_t_cfg: dict[str, Any],
    total_timesteps: int = 2_000_000,
    lr: float = 3e-4,
    num_minibatches: int = 32,
    target_kl: float = 0.02,
    gamma: float = 0.999,
    gae_lambda: float = 0.98,
) -> dict[str, Any]:
    import os

    import numpy as np
    import wandb

    from rl.ppo import BudgetCounter, PPOConfig, get_git_commit, train_ppo

    os.environ.setdefault("WANDB_MODE", "online")
    out_dir = Path(f"/vol/s2/c9_seed{seed}")
    cfg = PPOConfig(
        env_mode="env_t_dense",
        eval_mode="eval_t",
        env_t_cfg=env_t_cfg,
        total_timesteps=total_timesteps,
        n_envs=8,
        n_steps=256,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_coef=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        update_epochs=4,
        num_minibatches=num_minibatches,
        lr=lr,
        anneal_lr=True,
        clip_vloss=False,
        target_kl=target_kl,
        eval_every=50_000,
        eval_episodes=50,
        final_eval_episodes=200,
        seed=seed,
    )
    run = wandb.init(
        project="causalxrl-lunarlander",
        name=f"s2-c9-oracle-seed{seed}-{total_timesteps // 1_000_000}m",
        group="s2-c9-oracle",
        tags=["S2", "C9", f"seed-{seed}", "env-t-dense", f"{total_timesteps // 1_000_000}m"],
        config={**asdict(cfg), "git_commit": get_git_commit()},
        reinit=True,
    )
    try:
        out = train_ppo(
            cfg=cfg,
            budget=BudgetCounter(max_budget=total_timesteps),
            out_dir=out_dir,
            wandb_run=run,
            log_prefix="c9/",
        )
        final_t = out["summary"]["final_eval_env_t"]
        eval_hist = out["summary"]["eval_history"]
        last5_succ = (
            float(np.mean([e["success_landed"] for e in eval_hist[-5:]]))
            if eval_hist
            else float(final_t["success_landed_rate"])
        )
        run.summary["final_env_t_return"] = final_t["mean_return_original"]
        run.summary["final_env_t_success"] = final_t["success_landed_rate"]
        run.summary["c9_last5_eval_success"] = last5_succ
    finally:
        run.finish()

    vol.commit()
    return {
        "seed": seed,
        "total_timesteps": total_timesteps,
        "checkpoint": str(out_dir / "model.pt"),
        "final_eval_env_t": out["summary"]["final_eval_env_t"],
        "final_eval_env_n": out["summary"]["final_eval_env_n"],
        "c9_last5_eval_success": last5_succ,
        "last5_eval_points": [e["success_landed"] for e in eval_hist[-5:]],
        "elapsed_seconds": out["summary"]["elapsed_seconds"],
    }


@app.function(
    image=rl_image,
    cpu=2,
    memory=2048,
    timeout=300,
    volumes={"/vol": vol},
)
def check_existing_pi0(seed: int) -> dict[str, Any] | None:
    """Return saved pi0 summary from Volume if already trained."""
    vol.reload()
    summary_path = Path(f"/vol/s2/pi0_seed{seed}/train_summary.json")
    ckpt_path = Path(f"/vol/s2/pi0_seed{seed}/model.pt")
    if summary_path.exists() and ckpt_path.exists():
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        return {
            "seed": seed,
            "checkpoint": str(ckpt_path),
            "final_eval_env_n": data["final_eval_env_n"],
            "elapsed_seconds": data.get("elapsed_seconds", 0.0),
        }
    return None


@app.local_entrypoint()
def main(
    pi0_steps: int = 1_000_000,
    c9_steps: int = 2_000_000,
    calib_episodes: int = 50,
    reuse_pi0: bool = True,
    skip_calib: bool = False,
    grid_only: bool = False,
) -> None:
    import yaml

    pi0_results: list[dict[str, Any]] = []
    seeds_to_train: list[int] = []
    if reuse_pi0:
        existing = list(check_existing_pi0.map(TUNE_SEEDS))
        for seed, item in zip(TUNE_SEEDS, existing):
            if item is not None:
                print(
                    f"[S2] Reusing saved pi0 seed {seed}: "
                    f"Env-N return={item['final_eval_env_n']['mean_return_original']:.2f}"
                )
                pi0_results.append(item)
            else:
                seeds_to_train.append(seed)
    else:
        seeds_to_train = list(TUNE_SEEDS)

    if seeds_to_train:
        print(f"[S2] Training pi0 on Env-N for seeds {seeds_to_train} ({pi0_steps} steps each)...")
        pi0_results.extend(train_pi0_remote.starmap([(s, pi0_steps) for s in seeds_to_train]))
        pi0_results.sort(key=lambda x: x["seed"])

    env_t_yaml_path = Path("configs/env_t.yaml")
    if skip_calib and env_t_yaml_path.exists():
        loaded = yaml.safe_load(env_t_yaml_path.read_text(encoding="utf-8"))
        env_t_cfg = {
            "env_id": loaded["env_id"],
            "enable_wind": bool(loaded["enable_wind"]),
            "wind_power": float(loaded["wind_power"]),
            "turbulence_power": float(loaded["turbulence_power"]),
        }
        selection = {"reused_from": str(env_t_yaml_path), "chosen": loaded}
        grid_results = []
        print(f"[S2] Reusing calibrated Env-T: {env_t_cfg}")
    else:
        print("[S2] Calibrating Env-T over 4x4 wind/turbulence grid...")
        grid_args = [(wp, tp, TUNE_SEEDS, calib_episodes) for wp in WIND_GRID for tp in TURB_GRID]
        grid_results = list(eval_wind_cell_remote.starmap(grid_args))
        selection = select_best_wind_setting(grid_results)
        chosen = selection["chosen"]
        write_env_t_config(chosen, env_t_yaml_path)

        env_t_cfg = {
            "env_id": "LunarLander-v3",
            "enable_wind": True,
            "wind_power": float(chosen["wind_power"]),
            "turbulence_power": float(chosen["turbulence_power"]),
        }
        print(
            f"[S2] Selected Env-T: wind_power={env_t_cfg['wind_power']}, "
            f"turbulence_power={env_t_cfg['turbulence_power']} "
            f"(calib success={chosen['mean_success_landed']:.3f}). Evaluating 200 eps..."
        )
        if grid_only:
            Path("runs/s2_calibrate_grid.json").write_text(
                json.dumps({"selection": selection, "grid": grid_results}, indent=2),
                encoding="utf-8",
            )
            for cell in sorted(grid_results, key=lambda c: (c["wind_power"], c["turbulence_power"])):
                print(
                    f"  wind={cell['wind_power']:4.1f} turb={cell['turbulence_power']:3.1f} "
                    f"-> success={cell['mean_success_landed']:.3f}, return={cell['mean_return_original']:.1f}"
                )
            return

    pi0_t_200 = list(
        eval_pi0_on_calibrated_env_t.starmap([(s, env_t_cfg, 200) for s in TUNE_SEEDS])
    )
    pi0_t_mean = sum(r["success_landed_rate"] for r in pi0_t_200) / len(pi0_t_200)
    print(f"[S2] pi0 200-ep zero-shot Env-T success = {pi0_t_mean:.4f} (per-seed: {[r['success_landed_rate'] for r in pi0_t_200]})")

    print(f"[S2] Training C9 oracle on Env-T-dense for seeds {TUNE_SEEDS} ({c9_steps} steps each)...")
    c9_results = list(train_c9_remote.starmap([(s, env_t_cfg, c9_steps) for s in TUNE_SEEDS]))

    g3 = evaluate_g3(
        pi0_env_n_returns=[r["final_eval_env_n"]["mean_return_original"] for r in pi0_results],
        pi0_env_t_success=[r["success_landed_rate"] for r in pi0_t_200],
        c9_env_t_success=[r["c9_last5_eval_success"] for r in c9_results],
        wind_power=env_t_cfg["wind_power"],
        turbulence_power=env_t_cfg["turbulence_power"],
        c9_total_timesteps=c9_steps,
    )

    if not g3["passed"] and c9_steps == 2_000_000 and g3["metrics"]["pi0_n_target_250_met"]:
        print("[S2] C9 at 2M steps did not reach >=0.80; auto-escalating C9 oracle budget to 3M steps...")
        c9_steps = 3_000_000
        c9_results = list(train_c9_remote.starmap([(s, env_t_cfg, c9_steps) for s in TUNE_SEEDS]))
        g3 = evaluate_g3(
            pi0_env_n_returns=[r["final_eval_env_n"]["mean_return_original"] for r in pi0_results],
            pi0_env_t_success=[r["success_landed_rate"] for r in pi0_t_200],
            c9_env_t_success=[r["c9_last5_eval_success"] for r in c9_results],
            wind_power=env_t_cfg["wind_power"],
            turbulence_power=env_t_cfg["turbulence_power"],
            c9_total_timesteps=c9_steps,
        )

    if grid_results:
        Path("runs/s2_calibrate_grid.json").write_text(
            json.dumps({"selection": selection, "grid": grid_results}, indent=2), encoding="utf-8"
        )
    Path("runs/s2_summary.json").write_text(
        json.dumps(
            {
                "seeds": TUNE_SEEDS,
                "pi0_results": pi0_results,
                "pi0_env_t_200ep": pi0_t_200,
                "c9_results": c9_results,
                "env_t_cfg": env_t_cfg,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    gate_path = Path("runs/gates/g3.json")
    gate_path.parent.mkdir(parents=True, exist_ok=True)
    gate_path.write_text(json.dumps(g3, indent=2), encoding="utf-8")
    print("[S2] Gate G3 result:")
    print(json.dumps(g3, indent=2))

