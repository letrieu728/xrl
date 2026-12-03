"""Gate G-stab: Global graph Jaccard >= 0.7 (proposal) + SHD/precision/recall vs ref_graph."""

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

from causal.bridge_replication import pairwise_jaccard
from gates.common import get_git_commit

GSTAB_JACCARD_THRESHOLD = 0.70


def graph_vs_reference_metrics(
    learned_adj: np.ndarray, ref_adj: np.ndarray
) -> dict[str, Any]:
    """Compute SHD, precision, recall, and density over directed edges (12x12)."""
    L = np.asarray(learned_adj, dtype=int)
    R = np.asarray(ref_adj, dtype=int)
    assert L.shape == R.shape

    tp = int(np.sum((L == 1) & (R == 1)))
    fp = int(np.sum((L == 1) & (R == 0)))
    fn = int(np.sum((L == 0) & (R == 1)))
    shd = fp + fn
    precision = float(tp / max(1, tp + fp))
    recall = float(tp / max(1, tp + fn))

    n = L.shape[0]
    # Also compute off-diagonal n(n-1) metrics
    off = ~np.eye(n, dtype=bool)
    tp_off = int(np.sum((L[off] == 1) & (R[off] == 1)))
    fp_off = int(np.sum((L[off] == 1) & (R[off] == 0)))
    fn_off = int(np.sum((L[off] == 0) & (R[off] == 1)))

    return {
        "n_edges_learned": int(np.sum(L)),
        "n_edges_ref": int(np.sum(R)),
        "density_incl_self": float(np.sum(L) / float(n * n)),
        "density_excl_self": float(np.sum(L[off]) / float(n * (n - 1))),
        "shd_incl_self": shd,
        "precision_incl_self": precision,
        "recall_incl_self": recall,
        "shd_excl_self": fp_off + fn_off,
        "precision_excl_self": float(tp_off / max(1, tp_off + fp_off)),
        "recall_excl_self": float(tp_off / max(1, tp_off + fn_off)),
    }


def evaluate_gstab(
    edge_sets: list[set[tuple[int, int]]],
    cross_round_edge_sets: list[set[tuple[int, int]]] | None = None,
    ref_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate global graph Jaccard stability across bootstraps and (optionally) rounds."""
    boot_stats = pairwise_jaccard(edge_sets)
    boot_j = boot_stats["mean_jaccard"]

    round_stats = pairwise_jaccard(cross_round_edge_sets) if cross_round_edge_sets else None
    round_j = round_stats["mean_jaccard"] if round_stats is not None else None

    passed = bool(
        boot_j >= GSTAB_JACCARD_THRESHOLD
        and (round_j is None or round_j >= GSTAB_JACCARD_THRESHOLD)
    )

    return {
        "gate": "G-stab",
        "passed": passed,
        "metrics": {
            "bootstrap_jaccard": boot_stats,
            "cross_round_jaccard": round_stats,
            "ref_graph_comparison": ref_metrics,
        },
        "thresholds": {
            "jaccard_min_proposal": GSTAB_JACCARD_THRESHOLD,
        },
        "fallback": None if passed else "Drop C4g (graph-pruned covariate variant); keep C4.",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graphs-json", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, default=Path("runs/gates/gstab.json"))
    args = parser.parse_args()

    data = json.loads(args.graphs_json.read_text(encoding="utf-8"))
    boot_sets = [set(map(tuple, g["edges"])) for g in data["bootstrap_graphs"]]
    cross_sets = (
        [set(map(tuple, g["edges"])) for g in data["cross_round_graphs"]]
        if "cross_round_graphs" in data
        else None
    )
    report = evaluate_gstab(boot_sets, cross_sets, ref_metrics=data.get("ref_metrics"))
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

