"""Acceptance tests for Stage S0 (Bootstrap)."""

from pathlib import Path

from scripts.verify_s0 import run_local_check


def test_local_s0_environment() -> None:
    report = run_local_check()
    assert report["cuda_available"] is False
    assert report["lunar_lander_env_id"] in {"LunarLander-v3", "LunarLander-v2"}
    assert report["reset_obs_shape"] == [8]


def test_requirements_pinned() -> None:
    req = Path("requirements.txt").read_text(encoding="utf-8")
    for pkg in ("torch==2.5.1+cpu", "gymnasium[box2d]==", "rliable==", "wandb==", "modal=="):
        assert pkg in req, f"Missing pinned package prefix {pkg} in requirements.txt"

