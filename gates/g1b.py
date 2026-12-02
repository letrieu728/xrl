"""Gate G1b (informational + routing): check whether action has <= 1 global cause."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gates.common import get_git_commit


def evaluate_g1b(
    env_n_graph_summary: dict[str, Any],
    env_t_graph_summary: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate Gate G1b and emit H4 routing decision."""
    n_causes_n = int(env_n_graph_summary["n_action_global_causes"])
    n_causes_t = int(env_t_graph_summary["n_action_global_causes"])
    degenerate_n = n_causes_n <= 1
    degenerate_t = n_causes_t <= 1
    any_degenerate = degenerate_n or degenerate_t

    routing = (
        "global_graph_and_simulator_interventions"
        if any_degenerate
        else "local_and_global_plus_simulator"
    )
    limitation = (
        "Action has <=1 global cause in at least one regime; local-model diagnosis is "
        "degenerate so H4 relies on the global causal graph and simulator interventions."
        if any_degenerate
        else "Action has >1 global cause in both regimes; local-model and global-graph diagnostics are both non-degenerate."
    )

    return {
        "gate": "G1b",
        "passed": True,  # Informational + routing gate
        "metrics": {
            "env_n_action_global_causes": n_causes_n,
            "env_t_action_global_causes": n_causes_t,
            "env_n_action_cause_names": env_n_graph_summary["union_action_state_causes"],
            "env_t_action_cause_names": env_t_graph_summary["union_action_state_causes"],
            "local_model_degenerate_env_n": degenerate_n,
            "local_model_degenerate_env_t": degenerate_t,
        },
        "thresholds": {
            "min_global_causes_for_non_degenerate_local_model": 2,
        },
        "routing": {
            "h4_diagnosis_mode": routing,
            "limitation_note": limitation,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s3-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("runs/gates/g1b.json"))
    args = parser.parse_args()

    data = json.loads(args.s3_json.read_text(encoding="utf-8"))
    report = evaluate_g1b(data["env_n"]["graph"], data["env_t"]["graph"])
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

