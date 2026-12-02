"""Unit tests for Rule 6 (one scaler per BART model) and causal tau estimation."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from causal.bart_r import BARTDeltaModel, build_design_matrix
from causal.tau import (
    estimate_tau_from_bart,
    estimate_tau_from_mlp_forward,
    fit_mlp_forward_model,
    shuffle_tau_across_states,
)


def test_single_scaler_reused_between_fit_and_query() -> None:
    """Rule 6: raw query must be transformed using the exact fit-time StandardScaler."""
    rng = np.random.default_rng(0)
    states_train = rng.normal(loc=5.0, scale=3.0, size=(200, 8))
    states_train[:, 6:] = (states_train[:, 6:] > 5.0).astype(float)
    actions_train = rng.integers(0, 4, size=200)
    X_train_raw = build_design_matrix(states_train, actions_train)

    scaler = StandardScaler()
    X_train_scaled = X_train_raw.copy()
    X_train_scaled[:, :6] = scaler.fit_transform(X_train_raw[:, :6])

    model = BARTDeltaModel(
        target_name="dtheta",
        feature_cols=list(range(12)),
        scale_col_positions=list(range(6)),
        scaler=scaler,
    )

    states_query = rng.normal(loc=5.0, scale=3.0, size=(25, 8))
    states_query[:, 6:] = (states_query[:, 6:] > 5.0).astype(float)
    X_query_raw = build_design_matrix(states_query, np.zeros(25, dtype=int))

    X_transformed = model.transform_features(X_query_raw)
    expected = X_query_raw.copy()
    expected[:, :6] = scaler.transform(X_query_raw[:, :6])
    assert np.allclose(X_transformed, expected, atol=1e-12)
    # Catching the authors' scale bug: raw features != standardized features
    assert float(np.max(np.abs(X_transformed[:, :6] - X_query_raw[:, :6]))) > 1.0
    # Binary flags and one-hot actions stay untouched
    assert np.array_equal(X_transformed[:, 6:], X_query_raw[:, 6:])


def test_estimate_tau_from_bart_exact_formula() -> None:
    """Verify tau_d(kappa, a) = -|theta + dtheta_d(a)| + |theta + dtheta_d(0)|."""
    class _StubBART(BARTDeltaModel):
        def predict_draws(self, X_raw: np.ndarray, chunk_size: int = 20_000) -> np.ndarray:
            # 10 draws x 4*N rows: action 0 gives dtheta=0, action 1 gives -0.1, action 2 gives +0.2
            n_total = X_raw.shape[0]
            m = n_total // 4
            acts = np.repeat(np.arange(4), m)
            base = np.where(acts == 1, -0.1, np.where(acts == 2, 0.2, 0.0))
            draws = np.tile(base[None, :], (10, 1))
            return draws

    scaler = StandardScaler().fit(np.zeros((10, 6)))
    stub = _StubBART(
        target_name="dtheta",
        feature_cols=list(range(12)),
        scale_col_positions=list(range(6)),
        scaler=scaler,
    )
    states = np.zeros((3, 8), dtype=np.float64)
    states[:, 4] = 0.3  # theta = +0.3

    res = estimate_tau_from_bart(stub, states, gamma=1.0, chunk_states=2)
    # For theta=+0.3: a=0 -> -|0.3|=-0.3; a=1 -> -|0.2|=-0.2 => tau(1)=+0.1; a=2 -> -|0.5|=-0.5 => tau(2)=-0.2
    assert np.allclose(res["tau_mean"][:, 0], 0.0)
    assert np.allclose(res["tau_mean"][:, 1], 0.1, atol=1e-6)
    assert np.allclose(res["tau_mean"][:, 2], -0.2, atol=1e-6)
    assert np.allclose(res["tau_std"], 0.0, atol=1e-6)


def test_mlp_forward_c5b_and_shuffled_c6() -> None:
    rng = np.random.default_rng(7)
    states = rng.normal(size=(200, 8))
    actions = rng.integers(0, 4, size=200)
    dtheta = -0.05 * (actions == 1) + 0.05 * (actions == 3) + 0.01 * states[:, 5]

    bundle = fit_mlp_forward_model(states, actions, dtheta, epochs=5, seed=7)
    tau_c5b = estimate_tau_from_mlp_forward(bundle, states[:20])
    assert tau_c5b["tau_mean"].shape == (20, 4)
    assert np.all(tau_c5b["tau_std"] == 0.0)
    assert np.all(tau_c5b["tau_tilde"][:, 0] == 0.0)

    shuf = shuffle_tau_across_states(tau_c5b["tau_tilde"], seed=11)
    assert shuf.shape == tau_c5b["tau_tilde"].shape
    assert np.all(shuf[:, 0] == 0.0)
    assert np.allclose(np.sort(shuf[:, 1]), np.sort(tau_c5b["tau_tilde"][:, 1]))

