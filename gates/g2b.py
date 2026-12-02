"""Gate G2b: Spearman(tau_mean, tau_sim) >= 0.7 (proposal)."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gates.common import get_git_commit

G2B_SPEARMAN_THRESHOLD = 0.70


def evaluate_g2b(tau_mean: np.ndarray, tau_sim: np.ndarray) -> dict[str, Any]:
    """Evaluate Spearman rank correlation between BART tau_mean and simulator tau_sim."""
    tm = np.asarray(tau_mean, dtype=np.float64)[:, 1:]
    ts = np.asarray(tau_sim, dtype=np.float64)[:, 1:]

    rho_all, p_all = spearmanr(tm.ravel(), ts.ravel())
    per_action = {}
    for idx, act_name in enumerate(["fire_left_engine", "fire_main_engine", "fire_right_engine"], start=1):
        r, p = spearmanr(tm[:, idx - 1], ts[:, idx - 1])
        per_action[act_name] = {
            "spearman": float(0.0 if np.isnan(r) else r),
            "pvalue": float(1.0 if np.isnan(p) else p),
        }

    rho_val = float(0.0 if np.isnan(rho_all) else rho_all)
    passed = bool(rho_val >= G2B_SPEARMAN_THRESHOLD)

    return {
        "gate": "G2b",
        "passed": passed,
        "metrics": {
            "n_states": int(tm.shape[0]),
            "spearman_overall_non_noop": rho_val,
            "pvalue_overall": float(1.0 if np.isnan(p_all) else p_all),
            "per_action": per_action,
        },
        "thresholds": {
            "spearman_min_proposal": G2B_SPEARMAN_THRESHOLD,
        },
        "fallback": None if passed else "Stop before shaping; switch to MLP forward model (C5b) with simulator-validated tau and report.",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bart-tau-npz", type=Path, required=True)
    parser.add_argument("--sim-tau-npz", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("runs/gates/g2b.json"))
    args = parser.parse_args()

    bart_d = np.load(args.bart_tau_npz)
    sim_d = np.load(args.sim_tau_npz)
    report = evaluate_g2b(bart_d["tau_mean_on_sim"], sim_d["tau_sim"])
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

