"""R/dbarts wrapper with per-model StandardScaler (Rule 6) and production nthread=1."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES_12 = [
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


def build_design_matrix(
    states: np.ndarray,
    actions: np.ndarray,
    feature_cols: list[int] | None = None,
) -> np.ndarray:
    """Concatenate 8D state kappa and 4D one-hot action, optionally slicing feature_cols."""
    states = np.asarray(states, dtype=np.float64)
    actions = np.asarray(actions, dtype=np.int64).ravel()
    one_hot = np.eye(4, dtype=np.float64)[actions]
    X = np.concatenate([states, one_hot], axis=1)
    if feature_cols is not None:
        X = X[:, feature_cols]
    return X


@dataclass
class BARTDeltaModel:
    """Wrapper around an R dbarts fit ensuring ONE StandardScaler is used for fit AND query."""

    target_name: str
    feature_cols: list[int]
    scale_col_positions: list[int]
    scaler: StandardScaler
    ntree: int = 200
    ndpost: int = 500
    nskip: int = 200
    nthread: int = 1
    seed: int = 99
    r_fit: Any = field(default=None, repr=False)
    fit_metrics: dict[str, float] = field(default_factory=dict)

    def transform_features(self, X_raw: np.ndarray) -> np.ndarray:
        """Apply the exact fit-time StandardScaler to continuous columns."""
        X_out = np.array(X_raw, dtype=np.float64, copy=True)
        if self.scale_col_positions:
            X_out[:, self.scale_col_positions] = self.scaler.transform(
                X_out[:, self.scale_col_positions]
            )
        return X_out

    def predict_draws(self, X_raw: np.ndarray, chunk_size: int = 20_000) -> np.ndarray:
        """Predict posterior conditional-mean draws (ndpost, N) from raw unscaled features."""
        if self.r_fit is None:
            raise RuntimeError("BARTDeltaModel has no active R fit loaded.")
        import rpy2.robjects.numpy2ri as numpy2ri
        from rpy2.robjects.packages import importr

        numpy2ri.activate()
        stats = importr("stats")

        X_scaled = self.transform_features(X_raw)
        n = X_scaled.shape[0]
        chunks = []
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            draws = np.asarray(
                stats.predict(self.r_fit, newdata=X_scaled[start:end]), dtype=np.float64
            )
            chunks.append(draws)
        return np.concatenate(chunks, axis=1)

    def predict_mean(self, X_raw: np.ndarray, chunk_size: int = 20_000) -> np.ndarray:
        return np.mean(self.predict_draws(X_raw, chunk_size=chunk_size), axis=0)


def fit_bart_delta_model(
    states_t: np.ndarray,
    actions_t: np.ndarray,
    target_y: np.ndarray,
    target_name: str,
    feature_cols: list[int] | None = None,
    ntree: int = 200,
    ndpost: int = 500,
    nskip: int = 200,
    nthread: int = 1,
    test_size: float = 0.2,
    seed: int = 99,
) -> BARTDeltaModel:
    """Fit dbarts on (states_t, one-hot(actions_t)) -> target_y with nthread=1 determinism."""
    import rpy2.robjects as ro
    import rpy2.robjects.numpy2ri as numpy2ri
    from rpy2.robjects.packages import importr

    numpy2ri.activate()
    dbarts = importr("dbarts")

    cols = list(range(12)) if feature_cols is None else list(feature_cols)
    X_full = build_design_matrix(states_t, actions_t, feature_cols=cols)
    y_full = np.asarray(target_y, dtype=np.float64).ravel()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_full, y_full, test_size=test_size, random_state=seed
    )

    # Standardize continuous physical variables (original cols 0..5); keep binary flags/one-hot raw
    scale_positions = [pos for pos, orig_col in enumerate(cols) if orig_col < 6]
    scaler = StandardScaler()
    X_train_scaled = np.array(X_train_raw, dtype=np.float64, copy=True)
    if scale_positions:
        X_train_scaled[:, scale_positions] = scaler.fit_transform(
            X_train_raw[:, scale_positions]
        )

    ro.r(f"set.seed({int(seed)})")
    if nthread == 1:
        nchain = 1
        ndpost_per_chain = ndpost
    else:
        nchain = 4
        ndpost_per_chain = max(1, ndpost // 4)

    r_fit = dbarts.bart(
        x_train=X_train_scaled,
        y_train=y_train,
        ntree=ntree,
        ndpost=ndpost_per_chain,
        nskip=nskip,
        nchain=nchain,
        nthread=nthread,
        combinechains=True,
        keeptrees=True,
        verbose=False,
    )

    model = BARTDeltaModel(
        target_name=target_name,
        feature_cols=cols,
        scale_col_positions=scale_positions,
        scaler=scaler,
        ntree=ntree,
        ndpost=nchain * ndpost_per_chain,
        nskip=nskip,
        nthread=nthread,
        seed=seed,
        r_fit=r_fit,
    )

    y_pred_test = model.predict_mean(X_test_raw)
    model.fit_metrics = {
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "test_r2": float(r2_score(y_test, y_pred_test)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, y_pred_test))),
        "nthread": int(nthread),
    }
    return model


def compute_global_graph_dbn(
    states_t: np.ndarray,
    actions_t: np.ndarray,
    states_tp1: np.ndarray,
    episode_ids: np.ndarray,
    seed: int = 99,
    nthread: int = 4,
) -> dict[str, Any]:
    """Fit full 12-node DBN (Algorithm 1 HTE clustering) for G-stab and SHD diagnostics."""
    import rpy2.robjects as ro
    import rpy2.robjects.numpy2ri as numpy2ri

    from causal.bridge_replication import (
        FEATURES,
        build_within_episode_pairs,
        ensure_cxrl_on_path,
    )
    ensure_cxrl_on_path()
    numpy2ri.activate()

    from sklearn import preprocessing
    from cxrl.lib.models import BARTRegressor

    replay_t, replay_tp1, _ = build_within_episode_pairs(states_t, actions_t, episode_ids)
    M = replay_t.shape[1]
    adj = np.zeros((M, M), dtype=int)
    target_causes: dict[int, list[int]] = {}

    for tgt in range(M):
        ro.r(f"set.seed({int(seed + tgt)})")
        X_train, X_est, y_train, _ = train_test_split(
            replay_t.copy(), replay_tp1[:, tgt].copy(), test_size=0.3, random_state=seed + tgt
        )
        num_cols = [c for c in range(M) if len(np.unique(replay_t[:, c])) > 2]
        scaler = preprocessing.StandardScaler().fit(X_train)
        if num_cols:
            X_train[:, num_cols] = scaler.transform(X_train)[:, num_cols]
            X_est[:, num_cols] = scaler.transform(X_est)[:, num_cols]

        bart = BARTRegressor()
        bart.fit(X_train, y_train)
        causes = [c for c in range(M) if bart.is_causal_HTE(X_est, c, additive=(c in num_cols))]
        target_causes[tgt] = [int(c) for c in causes]
        for c in causes:
            adj[c, tgt] = 1
        del bart
        ro.r("gc(verbose=FALSE)")

    edges = [(int(c), int(t)) for t, cs in target_causes.items() for c in cs]
    return {
        "n_nodes": M,
        "features": FEATURES,
        "target_causes": {str(k): v for k, v in target_causes.items()},
        "edges": edges,
        "n_edges": len(edges),
        "adjacency": adj.tolist(),
    }

