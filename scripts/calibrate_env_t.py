"""Calibrate Env-T wind parameters so pi0 zero-shot success lies in 30-60%."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from envs.lunar_env import get_lunar_lander_env_id
from rl.evaluate import evaluate_policy
from rl.ppo import ActorCritic

WIND_GRID = [10.0, 15.0, 20.0, 25.0]
TURB_GRID = [1.0, 1.5, 2.0, 2.5]


def evaluate_wind_cell(
    pi0_checkpoints: list[str | Path],
    wind_power: float,
    turbulence_power: float,
    n_episodes: int = 50,
    seed_offset: int = 25_000,
) -> dict[str, Any]:
    """Evaluate zero-shot pi0 checkpoints on a single (wind_power, turbulence_power) setting."""
    env_cfg = {
        "env_id": get_lunar_lander_env_id(),
        "enable_wind": True,
        "wind_power": float(wind_power),
        "turbulence_power": float(turbulence_power),
    }
    per_seed = []
    for ckpt in pi0_checkpoints:
        agent = ActorCritic()
        agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        agent.eval()
        ev = evaluate_policy(
            agent=agent,
            mode="eval_t",
            env_t_cfg=env_cfg,
            n_episodes=n_episodes,
            seed_offset=seed_offset,
        )
        per_seed.append(ev)

    mean_success = float(np.mean([r["success_landed_rate"] for r in per_seed]))
    mean_return = float(np.mean([r["mean_return_original"] for r in per_seed]))
    return {
        "wind_power": float(wind_power),
        "turbulence_power": float(turbulence_power),
        "mean_success_landed": mean_success,
        "mean_return_original": mean_return,
        "per_seed": per_seed,
    }


def select_best_wind_setting(grid_results: list[dict[str, Any]], target: float = 0.45) -> dict[str, Any]:
    """Pick the (wind_power, turbulence_power) cell inside [0.30, 0.60] closest to target."""
    in_band = [
        cell for cell in grid_results if 0.30 <= cell["mean_success_landed"] <= 0.60
    ]
    if in_band:
        chosen = min(in_band, key=lambda c: abs(c["mean_success_landed"] - target))
        return {"in_target_band": True, "chosen": chosen}
    chosen = min(grid_results, key=lambda c: abs(c["mean_success_landed"] - target))
    return {"in_target_band": False, "chosen": chosen}


def write_env_t_config(chosen: dict[str, Any], out_yaml: Path) -> None:
    payload = {
        "env_id": get_lunar_lander_env_id(),
        "enable_wind": True,
        "wind_power": float(chosen["wind_power"]),
        "turbulence_power": float(chosen["turbulence_power"]),
        "calibrated": True,
        "calibrated_pi0_zero_shot_success": float(chosen["mean_success_landed"]),
        "calibrated_pi0_zero_shot_return": float(chosen["mean_return_original"]),
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pi0", nargs="+", required=True, help="Paths to pi0 model.pt checkpoints")
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--out-yaml", type=Path, default=Path("configs/env_t.yaml"))
    parser.add_argument("--out-json", type=Path, default=Path("runs/s2_calibrate_grid.json"))
    args = parser.parse_args()

    results = []
    for wp in WIND_GRID:
        for tp in TURB_GRID:
            results.append(evaluate_wind_cell(args.pi0, wp, tp, n_episodes=args.episodes))

    selection = select_best_wind_setting(results)
    write_env_t_config(selection["chosen"], args.out_yaml)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps({"selection": selection, "grid": results}, indent=2), encoding="utf-8"
    )
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()

