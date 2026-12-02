"""Stage S3 bridge to the fixed authors' CausalXRL pipeline (muc3/causal-xrl-patched).

Explicitly invokes Algorithm 1 HTE (``infer_causes_hte``, method='hte') on valid
within-episode transitions ``(s_t, a_t) -> (s_{t+1}, a_{t+1})``, applies a consistent
StandardScaler for local_treatments/ITE queries (fixing the authors' raw-query scale bug),
and NEVER calls the authors' counterfactual().
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn import preprocessing
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

FEATURES = [
    "x",
    "y",
    "vx",
    "vy",
    "angle",
    "angular_velocity",
    "left_contact",
    "right_contact",
    "do_nothing",
    "fire_left_engine",
    "fire_main_engine",
    "fire_right_engine",
]
ACTION_FEATURES = FEATURES[8:]
PATCHED_CXRL_ROOT = Path(__file__).resolve().parents[1] / "muc3" / "causal-xrl-patched"


def ensure_cxrl_on_path() -> Path:
    """Add muc3/causal-xrl-patched to sys.path and apply runtime sklearn compat shim."""
    if not PATCHED_CXRL_ROOT.exists():
        raise FileNotFoundError(
            f"Patched replication repo not found at {PATCHED_CXRL_ROOT}"
        )
    root_str = str(PATCHED_CXRL_ROOT)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    # Compatibility shim for scikit-learn >= 1.4 where _tree.DTYPE was removed
    import sklearn.tree._tree as _tree

    if not hasattr(_tree, "DTYPE"):
        _tree.DTYPE = np.float32
    return PATCHED_CXRL_ROOT


def build_within_episode_pairs(
    states: np.ndarray, actions: np.ndarray, episode_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build valid intra-episode (t -> t+1) feature matrices without leaking across episodes.

    Returns:
        replay_t: (N_pairs, 12) float64 array [state_t, one_hot(action_t)]
        replay_tp1: (N_pairs, 12) float64 array [state_{t+1}, one_hot(action_{t+1})]
        pair_ep_ids: (N_pairs,) int64 episode IDs for episode-level bootstrap resampling
    """
    states = np.asarray(states, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.int64).ravel()
    episode_ids = np.asarray(episode_ids, dtype=np.int64).ravel()
    one_hot = np.eye(4, dtype=np.float64)[actions]
    current = np.concatenate((states, one_hot), axis=1)

    same_ep = episode_ids[:-1] == episode_ids[1:]
    replay_t = current[:-1][same_ep]
    replay_tp1 = current[1:][same_ep]
    pair_ep_ids = episode_ids[:-1][same_ep]
    return replay_t, replay_tp1, pair_ep_ids


def fit_cxrl_target_hte(
    replay_t: np.ndarray,
    target_tp1: np.ndarray,
    seed: int = 99,
) -> dict[str, Any]:
    """Run Algorithm 1 (HTE clustering) for a single target using fixed cxrl.

    Explicitly documents ``method='hte'`` (Algorithm 1 HTE, NOT authors' ``method='ate'``
    misnomer) and preserves the fitted ``StandardScaler`` and ``num_cols``.
    """
    ensure_cxrl_on_path()
    import rpy2.robjects as ro
    from cxrl.lib.models import BARTRegressor

    ro.r(f"set.seed({int(seed)})")
    M = replay_t.shape[1]
    X_train, X_est, y_train, _y_est = train_test_split(
        replay_t.copy(), target_tp1.copy(), test_size=0.3, random_state=seed
    )
    num_cols = [c for c in range(M) if len(np.unique(replay_t[:, c])) > 2]
    scaler = preprocessing.StandardScaler().fit(X_train)
    if num_cols:
        X_train[:, num_cols] = scaler.transform(X_train)[:, num_cols]
        X_est[:, num_cols] = scaler.transform(X_est)[:, num_cols]

    bart = BARTRegressor()
    bart.fit(X_train, y_train)
    causes = [c for c in range(M) if bart.is_causal_HTE(X_est, c, additive=(c in num_cols))]

    return {
        "causes": causes,
        "bart": bart,
        "scaler": scaler,
        "num_cols": num_cols,
        "method": "hte",
    }


def scale_with_bundle(X: np.ndarray, scaler: Any, num_cols: list[int]) -> np.ndarray:
    """Apply the exact fit-time StandardScaler on ``num_cols`` for local queries."""
    X_scaled = np.array(X, dtype=np.float64, copy=True)
    if num_cols:
        X_scaled[:, num_cols] = scaler.transform(X_scaled)[:, num_cols]
    return X_scaled


def compute_graph_summary(target_causes: dict[int, list[int]]) -> dict[str, Any]:
    """Compute graph density (12 nodes incl. 4 action nodes) and action global causes."""
    n_nodes = len(FEATURES)
    total_edges = sum(len(causes) for causes in target_causes.values())
    non_self_edges = sum(
        sum(1 for c in causes if c != tgt) for tgt, causes in target_causes.items()
    )

    per_action_nonself = {
        FEATURES[a]: [FEATURES[c] for c in target_causes[a] if c != a]
        for a in range(8, 12)
    }
    union_action_causes = sorted(
        {
            FEATURES[c]
            for a in range(8, 12)
            for c in target_causes[a]
            if c not in range(8, 12)
        }
    )

    return {
        "n_nodes": n_nodes,
        "action_nodes_counted": True,
        "total_edges_incl_self": int(total_edges),
        "non_self_edges": int(non_self_edges),
        "density_incl_self": float(total_edges / float(n_nodes * n_nodes)),
        "density_excl_self": float(non_self_edges / float(n_nodes * (n_nodes - 1))),
        "per_action_nonself_causes": per_action_nonself,
        "union_action_state_causes": union_action_causes,
        "n_action_global_causes": len(union_action_causes),
    }


def compute_local_fidelity(
    replay_t: np.ndarray,
    replay_tp1: np.ndarray,
    seed: int = 99,
) -> dict[str, Any]:
    """Run the authors' local-BART weighted fidelity protocol on valid rows (>1 non-self local cause).

    Uses the saved StandardScaler on both ``local_treatments`` and ``ITE`` queries
    to avoid the authors' raw-query scale bug.
    """
    ensure_cxrl_on_path()
    from cxrl.lib.models import BARTRegressor

    action_next = np.argmax(replay_tp1[:, 8:12], axis=1).astype(int)
    n_rows = replay_t.shape[0]
    masks: dict[int, np.ndarray] = {}
    action_models: dict[int, dict[str, Any]] = {}

    for action_col in range(8, 12):
        y_bin = (action_next == (action_col - 8)).astype(float)
        res = fit_cxrl_target_hte(replay_t, y_bin, seed=seed + action_col)
        X_scaled = scale_with_bundle(replay_t, res["scaler"], res["num_cols"])
        local = np.asarray(res["bart"].local_treatments(X_scaled), dtype=bool)
        masks[action_col] = local
        action_models[action_col] = res

    valid = np.any(
        np.column_stack(
            [(mask.sum(axis=1) - mask[:, action_col]) > 1 for action_col, mask in masks.items()]
        ),
        axis=1,
    )
    valid_indices = np.flatnonzero(valid)
    if len(valid_indices) < 10:
        return {
            "n_total": int(n_rows),
            "n_valid": int(len(valid_indices)),
            "valid_fraction": float(len(valid_indices) / max(1, n_rows)),
            "accuracy": None,
            "weighted_f1": None,
            "macro_f1": None,
            "note": "Insufficient valid rows (>1 non-self local cause) for fidelity evaluation.",
        }

    valid_labels = action_next[valid_indices]
    train_pos, test_pos = train_test_split(
        np.arange(len(valid_indices)),
        test_size=0.4,
        random_state=10,
        stratify=valid_labels if len(np.unique(valid_labels)) > 1 else None,
    )
    train_idx = valid_indices[train_pos]
    test_idx = valid_indices[test_pos]
    y_test = action_next[test_idx]
    priors = np.bincount(y_test, minlength=4) / float(len(y_test))

    score_mat = np.zeros((len(test_idx), 4), dtype=np.float64)
    for offset, action_col in enumerate(range(8, 12)):
        res = action_models[action_col]
        causes = [c for c in res["causes"] if c != action_col]
        covariates = [c for c in range(len(FEATURES)) if c not in causes]

        X_train = replay_t[train_idx]
        X_test = replay_t[test_idx]
        X_test_scaled_action = scale_with_bundle(X_test, res["scaler"], res["num_cols"])
        y_train = (action_next[train_idx] == offset).astype(float)

        preds: dict[int, np.ndarray] = {}
        for tr in causes:
            cols = [tr] + covariates
            surr = BARTRegressor()
            surr.fit(X_train[:, cols], y_train)
            preds[tr] = np.asarray(surr.predict(X_test[:, cols]), dtype=np.float64)

        score = np.zeros(len(test_idx), dtype=np.float64)
        total_w = np.zeros(len(test_idx), dtype=np.float64)
        local_test = masks[action_col][test_idx]
        for tr in causes:
            active = local_test[:, tr]
            if not np.any(active):
                continue
            effects = np.asarray(
                res["bart"].ITE(
                    X_test_scaled_action[active], int(tr), additive=(tr in res["num_cols"])
                ),
                dtype=np.float64,
            ).mean(axis=0)
            w = np.abs(effects)
            score[active] += preds[tr][active] * w
            total_w[active] += w

        score_mat[:, offset] = np.divide(
            score, total_w, out=np.full(len(test_idx), priors[offset]), where=total_w > 0
        )

    y_pred = score_mat.argmax(axis=1)
    return {
        "n_total": int(n_rows),
        "n_valid": int(len(valid_indices)),
        "n_test": int(len(test_idx)),
        "valid_fraction": float(len(valid_indices) / max(1, n_rows)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "weighted_f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "baseline_replicated_acc": 0.8311,
        "baseline_replicated_wf1": 0.8269,
        "baseline_replicated_edges": 56,
    }


def edge_set_from_causes(target_causes: dict[int, list[int]]) -> set[tuple[int, int]]:
    """Convert target -> cause_indices map into a set of directed edges (cause, target)."""
    return {(int(c), int(t)) for t, causes in target_causes.items() for c in causes}


def pairwise_jaccard(edge_sets: list[set[tuple[int, int]]]) -> dict[str, float]:
    """Compute mean, min, and std pairwise Jaccard similarity across bootstrap graphs."""
    if len(edge_sets) < 2:
        return {"mean_jaccard": 1.0, "min_jaccard": 1.0, "std_jaccard": 0.0}
    vals = []
    for i in range(len(edge_sets)):
        for j in range(i + 1, len(edge_sets)):
            u = len(edge_sets[i] | edge_sets[j])
            inter = len(edge_sets[i] & edge_sets[j])
            vals.append(inter / float(u) if u > 0 else 1.0)
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "mean_jaccard": float(np.mean(arr)),
        "min_jaccard": float(np.min(arr)),
        "std_jaccard": float(np.std(arr)),
        "n_pairs": int(len(vals)),
    }
