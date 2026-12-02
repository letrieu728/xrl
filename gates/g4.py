"""Gate G4: surrogate R^2 >= 0.8, top-action agreement >= 80%, non-masked fraction >= 50%."""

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

G4_R2_MIN = 0.80
G4_TOP_AGREE_MIN = 0.80
G4_NON_MASKED_MIN = 0.50


def evaluate_g4(surrogate_report: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Gate G4 thresholds on surrogate distillation & novelty support metrics."""
    r2 = float(surrogate_report["r2_tau_mean"])
    top_agree = float(surrogate_report["top_action_agreement_lcb"])
    non_masked = float(surrogate_report["non_masked_fraction"])

    passed = bool(
        r2 >= G4_R2_MIN and top_agree >= G4_TOP_AGREE_MIN and non_masked >= G4_NON_MASKED_MIN
    )

    return {
        "gate": "G4",
        "passed": passed,
        "metrics": surrogate_report,
        "thresholds": {
            "r2_min": G4_R2_MIN,
            "top_action_agreement_min": G4_TOP_AGREE_MIN,
            "non_masked_fraction_min": G4_NON_MASKED_MIN,
        },
        "fallback": None if passed else "Increase eps_b, D, or M; or use kNN lookup instead of surrogate.",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("runs/gates/g4.json"))
    args = parser.parse_args()

    rep = json.loads(args.report_json.read_text(encoding="utf-8"))
    report = evaluate_g4(rep)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

