"""Unit tests for Env-T wind calibration selection and Gate G3 logic."""

from __future__ import annotations

from gates.g3 import evaluate_g3
from scripts.calibrate_env_t import select_best_wind_setting


def test_select_best_wind_setting_picks_band() -> None:
    grid = [
        {"wind_power": 10.0, "turbulence_power": 1.0, "mean_success_landed": 0.78, "mean_return_original": 220.0},
        {"wind_power": 15.0, "turbulence_power": 1.5, "mean_success_landed": 0.44, "mean_return_original": 130.0},
        {"wind_power": 25.0, "turbulence_power": 2.5, "mean_success_landed": 0.12, "mean_return_original": -40.0},
    ]
    sel = select_best_wind_setting(grid, target=0.45)
    assert sel["in_target_band"] is True
    assert sel["chosen"]["wind_power"] == 15.0


def test_g3_pass_and_fail_thresholds_unchanged() -> None:
    ok = evaluate_g3([260.0, 270.0], [0.42, 0.48], [0.70, 0.748], 15.0, 1.0)
    assert ok["gate"] == "G3"
    assert ok["passed"] is True
    assert ok["thresholds"]["c9_env_t_success_min"] == 0.724
    assert ok["thresholds"]["h1_target_success"] == 0.652
    assert ok["fallback"] is None

    fail = evaluate_g3([260.0, 270.0], [0.75, 0.80], [0.70, 0.748], 10.0, 1.0)
    assert fail["passed"] is False
    assert fail["thresholds"]["pi0_env_t_success_max"] == 0.60
    assert fail["fallback"] is not None

