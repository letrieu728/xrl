"""Local Stage S0 bootstrap verification script (CPU PyTorch + Gymnasium Box2D)."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import gymnasium as gym
import matplotlib
import networkx as nx
import numpy as np
import pandas as pd
import rliable
import scipy
import sklearn
import torch
import wandb
import yaml


def select_lunar_lander_id() -> str:
    """Return LunarLander-v3 if registered, else LunarLander-v2."""
    registry = gym.envs.registry
    if "LunarLander-v3" in registry:
        return "LunarLander-v3"
    if "LunarLander-v2" in registry:
        return "LunarLander-v2"
    raise RuntimeError("Neither LunarLander-v3 nor LunarLander-v2 is registered in gymnasium.")


def run_local_check() -> dict:
    """Verify CPU PyTorch, Box2D LunarLander, and core scientific packages."""
    assert not torch.cuda.is_available(), "Rule 1 violation: GPU/CUDA must not be used."
    env_id = select_lunar_lander_id()
    env = gym.make(env_id)
    obs, info = env.reset(seed=42)
    assert obs.shape == (8,), f"Unexpected obs shape: {obs.shape}"
    next_obs, reward, terminated, truncated, step_info = env.step(0)
    env.close()

    obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
    assert obs_tensor.device.type == "cpu"

    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gymnasium": gym.__version__,
        "lunar_lander_env_id": env_id,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "yaml": yaml.__version__,
        "networkx": nx.__version__,
        "rliable": getattr(rliable, "__version__", "installed"),
        "wandb": wandb.__version__,
        "matplotlib": matplotlib.__version__,
        "reset_obs_shape": list(obs.shape),
        "reset_obs_dtype": str(obs.dtype),
        "step0_reward": float(reward),
        "step0_terminated": bool(terminated),
        "step0_truncated": bool(truncated),
    }
    return report


def main() -> None:
    report = run_local_check()
    out_path = Path("runs/s0_local_verify.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

