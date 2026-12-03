"""Propose and serialize candidate bad behaviors from pi0 rollouts on Env-N vs Env-T.

Writes ``configs/bad_behavior.yaml`` (``frozen: false`` until explicitly confirmed by user).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def detect_side_engine_low_alt_stable(
    states: np.ndarray,
    actions: np.ndarray,
    y_max: float = 0.45,
    theta_max: float = 0.08,
    omega_max: float = 0.10,
) -> np.ndarray:
    """Candidate 1: fire side engine (1 or 3) when low altitude and |theta|, |omega| small."""
    y = states[:, 1]
    theta = np.abs(states[:, 4])
    omega = np.abs(states[:, 5])
    leg_free = (states[:, 6] < 0.5) & (states[:, 7] < 0.5)
    side_fire = (actions == 1) | (actions == 3)
    return side_fire & leg_free & (y < y_max) & (theta < theta_max) & (omega < omega_max)


def detect_wrong_way_side_engine(
    states: np.ndarray,
    actions: np.ndarray,
    theta_min: float = 0.10,
) -> np.ndarray:
    """Candidate 2: fire side engine in the direction that increases |theta| tilt.

    In LunarLander-v3: action==1 (left engine) pushes nose right (decreases/tilts angle),
    action==3 (right engine) pushes nose left. Empirically check both directions or
    excess side-engine firing when |theta| > theta_min without corrective sign.
    """
    theta = states[:, 4]
    # Wrong-way torque when tilted: theta > theta_min & action==3, or theta < -theta_min & action==1
    return ((theta > theta_min) & (actions == 3)) | ((theta < -theta_min) & (actions == 1))


def summarize_bad_behaviors(
    env_n_npz: Path,
    env_t_npz: Path,
    y_max: float = 0.45,
    theta_max: float = 0.08,
    omega_max: float = 0.10,
    theta_min: float = 0.10,
) -> dict[str, Any]:
    """Compute frequencies of candidate bad behaviors on Env-N vs Env-T (all & crashed)."""
    dn = np.load(env_n_npz)
    dt = np.load(env_t_npz)

    def _stats(d, mask_fn, **kw) -> dict[str, float]:
        states = d["states"]
        actions = d["actions"].astype(int)
        ep_ids = d["episode_ids"].astype(int)
        ep_success = d["episode_success"].astype(bool)
        flags = mask_fn(states, actions, **kw)

        crash_ep_ids = np.flatnonzero(~ep_success)
        crash_rows = np.isin(ep_ids, crash_ep_ids)
        landed_rows = ~crash_rows
        return {
            "overall_rate": float(np.mean(flags)),
            "crashed_ep_rate": float(np.mean(flags[crash_rows])) if np.any(crash_rows) else 0.0,
            "landed_ep_rate": float(np.mean(flags[landed_rows])) if np.any(landed_rows) else 0.0,
            "n_steps": int(len(flags)),
        }

    c1_n = _stats(
        dn,
        detect_side_engine_low_alt_stable,
        y_max=y_max,
        theta_max=theta_max,
        omega_max=omega_max,
    )
    c1_t = _stats(
        dt,
        detect_side_engine_low_alt_stable,
        y_max=y_max,
        theta_max=theta_max,
        omega_max=omega_max,
    )
    c2_n = _stats(dn, detect_wrong_way_side_engine, theta_min=theta_min)
    c2_t = _stats(dt, detect_wrong_way_side_engine, theta_min=theta_min)

    return {
        "candidates": [
            {
                "name": "side_engine_low_alt_stable",
                "description": (
                    "Firing side orientation engine (action in {1, 3}) while airborne "
                    f"(leg1==0, leg2==0) at low altitude (y < {y_max}) when |theta| < {theta_max} "
                    f"and |omega| < {omega_max}."
                ),
                "thresholds": {
                    "y_max": y_max,
                    "theta_max": theta_max,
                    "omega_max": omega_max,
                    "actions": [1, 3],
                },
                "env_n": c1_n,
                "env_t": c1_t,
            },
            {
                "name": "wrong_way_side_engine",
                "description": (
                    f"Firing side engine counter-productively when tilted (|theta| > {theta_min}: "
                    "theta > theta_min & action==3, or theta < -theta_min & action==1)."
                ),
                "thresholds": {"theta_min": theta_min},
                "env_n": c2_n,
                "env_t": c2_t,
            },
        ]
    }


def write_bad_behavior_yaml(summary: dict[str, Any], out_yaml: Path) -> None:
    payload = {
        "frozen": False,  # User must confirm before freezing for S4-S8
        "g3_oracle_threshold": 0.724,
        "h1_target_success": 0.652,
        "primary_detector": "side_engine_low_alt_stable",
        "secondary_detector": "wrong_way_side_engine",
        "candidates": summary["candidates"],
    }
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-n-npz", type=Path, required=True)
    parser.add_argument("--env-t-npz", type=Path, required=True)
    parser.add_argument("--out-yaml", type=Path, default=Path("configs/bad_behavior.yaml"))
    args = parser.parse_args()

    summary = summarize_bad_behaviors(args.env_n_npz, args.env_t_npz)
    write_bad_behavior_yaml(summary, args.out_yaml)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

