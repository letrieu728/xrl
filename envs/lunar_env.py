"""Environment factory for nominal (Env-N), wind-shifted (Env-T), and eval LunarLander."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import yaml

from envs.eval_wrapper import EvalWrapper
from envs.fault_wrapper import FaultWrapper
from envs.sparse_wrapper import SparseLunarWrapper

DEFAULT_ENV_T_PATH = Path(__file__).resolve().parents[1] / "configs" / "env_t.yaml"


def get_lunar_lander_env_id() -> str:
    """Return LunarLander-v3 if available in Gymnasium registry, else LunarLander-v2."""
    if "LunarLander-v3" in gym.envs.registry:
        return "LunarLander-v3"
    if "LunarLander-v2" in gym.envs.registry:
        return "LunarLander-v2"
    raise RuntimeError("No discrete LunarLander environment registered in gymnasium.")


def load_env_t_config(cfg_or_path: dict[str, Any] | str | Path | None = None) -> dict[str, Any]:
    """Load Env-T wind configuration from a dict or YAML path."""
    if isinstance(cfg_or_path, dict):
        return dict(cfg_or_path)
    path = Path(cfg_or_path) if cfg_or_path is not None else DEFAULT_ENV_T_PATH
    with open(path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return dict(data)


def make_lunar_env(
    mode: str = "env_n",
    env_t_cfg: dict[str, Any] | str | Path | None = None,
    render_mode: str | None = None,
    fault_prob: float = 0.3,
) -> gym.Env:
    """Construct a LunarLander environment for the requested experimental regime.

    Supported modes:
    - ``env_n``: Nominal LunarLander (``enable_wind=False``), original dense reward.
    - ``env_t_dense``: Wind-shifted LunarLander (``enable_wind=True``), original reward.
    - ``env_t_sparse``: Wind-shifted LunarLander wrapped with ``SparseLunarWrapper``.
    - ``env_t2_dense``: Wind-shifted LunarLander + ``FaultWrapper`` (original reward).
    - ``env_t2_sparse``: Wind-shifted LunarLander + ``FaultWrapper`` + ``SparseLunarWrapper``.
    - ``eval_n``: ``EvalWrapper`` around nominal ``env_n``.
    - ``eval_t``: ``EvalWrapper`` around wind-shifted ``env_t_dense``.
    - ``eval_t2``: ``EvalWrapper`` around ``env_t2_dense``.
    """
    env_id = get_lunar_lander_env_id()
    cfg = load_env_t_config(env_t_cfg) if mode != "env_n" and mode != "eval_n" else {}

    if mode in ("env_n", "eval_n"):
        env = gym.make(env_id, enable_wind=False, render_mode=render_mode)
        return EvalWrapper(env) if mode == "eval_n" else env

    enable_wind = bool(cfg.get("enable_wind", True))
    wind_power = float(cfg.get("wind_power", 15.0))
    turbulence_power = float(cfg.get("turbulence_power", 1.5))

    env = gym.make(
        env_id,
        enable_wind=enable_wind,
        wind_power=wind_power,
        turbulence_power=turbulence_power,
        render_mode=render_mode,
    )

    if mode == "env_t_dense":
        return env
    if mode == "env_t_sparse":
        return SparseLunarWrapper(env)
    if mode == "env_t2_dense":
        return FaultWrapper(env, fault_prob=fault_prob)
    if mode == "env_t2_sparse":
        return SparseLunarWrapper(FaultWrapper(env, fault_prob=fault_prob))
    if mode == "eval_t":
        return EvalWrapper(env)
    if mode == "eval_t2":
        return EvalWrapper(FaultWrapper(env, fault_prob=fault_prob))

    raise ValueError(f"Unknown LunarLander mode: {mode!r}")

