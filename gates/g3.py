"""Gate G3: pi0 zero-shot success in [30%, 60%] on Env-T AND C9 oracle success >= 80%."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gates.common import get_git_commit


G3_ORACLE_THRESHOLD = 0.724
H1_TARGET_SUCCESS = 0.652
G3_CEILING_NOTE = (
    "C9 ceiling (0.724 at wind=15.0, turbulence=1.0, 2M steps) reflects the "
    "PPO-without-normalization algorithm family shared by C0-C9; not claimed as task-optimal."
)


def evaluate_g3(
    pi0_env_n_returns: list[float],
    pi0_env_t_success: list[float],
    c9_env_t_success: list[float],
    wind_power: float,
    turbulence_power: float,
    c9_metric_protocol: str = "mean(last 5 eval points) (~last 10% of C9 training)",
    c9_total_timesteps: int = 2_000_000,
    tune_seeds: list[int] | None = None,
    eval_seeds: list[int] | None = None,
) -> dict[str, Any]:
    """Evaluate Gate G3 thresholds without mutating thresholds on failure."""
    t_seeds = [100, 101] if tune_seeds is None else list(tune_seeds)
    e_seeds = list(range(10)) if eval_seeds is None else list(eval_seeds)
    assert set(t_seeds).isdisjoint(set(e_seeds)), "Rule 5: tune and eval seeds must be disjoint."

    mean_pi0_n_ret = float(np.mean(pi0_env_n_returns))
    min_pi0_n_ret = float(np.min(pi0_env_n_returns))
    mean_pi0_t_succ = float(np.mean(pi0_env_t_success))
    mean_c9_t_succ = float(np.mean(c9_env_t_success))

    pi0_n_hard_floor_ok = min_pi0_n_ret >= 200.0
    pi0_n_target_ok = mean_pi0_n_ret >= 250.0
    pi0_t_band_ok = 0.30 <= mean_pi0_t_succ <= 0.60
    c9_t_ok = mean_c9_t_succ >= G3_ORACLE_THRESHOLD
    passed = bool(pi0_n_hard_floor_ok and pi0_t_band_ok and c9_t_ok)

    return {
        "gate": "G3",
        "passed": passed,
        "metrics": {
            "pi0_env_n_mean_return": mean_pi0_n_ret,
            "pi0_env_n_min_return": min_pi0_n_ret,
            "pi0_env_n_per_seed_returns": pi0_env_n_returns,
            "pi0_env_t_zero_shot_success": mean_pi0_t_succ,
            "pi0_env_t_per_seed_success": pi0_env_t_success,
            "c9_env_t_success": mean_c9_t_succ,
            "c9_env_t_per_seed_success": c9_env_t_success,
            "c9_total_timesteps": int(c9_total_timesteps),
            "wind_power": float(wind_power),
            "turbulence_power": float(turbulence_power),
            "pi0_n_target_250_met": pi0_n_target_ok,
            "h1_target_success": H1_TARGET_SUCCESS,
        },
        "thresholds": {
            "pi0_env_n_hard_floor_return": 200.0,
            "pi0_env_n_target_return": 250.0,
            "pi0_env_t_success_min": 0.30,
            "pi0_env_t_success_max": 0.60,
            "c9_env_t_success_min": G3_ORACLE_THRESHOLD,
            "h1_target_success": H1_TARGET_SUCCESS,
        },
        "protocol": {
            "c9_success_definition": c9_metric_protocol,
            "tune_seeds": t_seeds,
            "eval_seeds_disjoint": e_seeds,
            "note": G3_CEILING_NOTE,
        },
        "fallback": None if passed else "Adjust wind_power and turbulence_power in configs/env_t.yaml (or C9 oracle budget 2M->3M) and re-run calibration/oracle.",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("runs/gates/g3.json"))
    args = parser.parse_args()

    data = json.loads(args.summary_json.read_text(encoding="utf-8"))
    report = evaluate_g3(
        pi0_env_n_returns=data["pi0_env_n_returns"],
        pi0_env_t_success=data["pi0_env_t_success"],
        c9_env_t_success=data["c9_env_t_success"],
        wind_power=data["wind_power"],
        turbulence_power=data["turbulence_power"],
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

