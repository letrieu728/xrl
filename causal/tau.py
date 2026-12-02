"""Causal effect estimation tau(kappa, a) from BART posterior draws and MLP forward baseline (C5b)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from causal.bart_r import BARTDeltaModel, build_design_matrix


def estimate_tau_from_bart(
    model: BARTDeltaModel,
    states: np.ndarray,
    gamma: float = 1.0,
    chunk_states: int = 5_000,
) -> dict[str, np.ndarray]:
    """Compute tau_mean, tau_std, and LCB tau_tilde in chunks of ``chunk_states`` states.

    tau_d(kappa, a) = -|theta + dtheta_hat_d(kappa, a)| + |theta + dtheta_hat_d(kappa, 0)|
    with tau(kappa, 0) == 0.
    """
    states = np.asarray(states, dtype=np.float64)
    n = states.shape[0]
    tau_mean = np.zeros((n, 4), dtype=np.float32)
    tau_std = np.zeros((n, 4), dtype=np.float32)

    for start in range(0, n, chunk_states):
        end = min(n, start + chunk_states)
        s_chunk = states[start:end]
        m = s_chunk.shape[0]
        theta = s_chunk[:, 4]  # shape (m,)

        # Build (4*m, len(feature_cols)) stacked across actions 0, 1, 2, 3
        stacked_states = np.tile(s_chunk, (4, 1))
        stacked_actions = np.repeat(np.arange(4, dtype=np.int64), m)
        X_query = build_design_matrix(
            stacked_states, stacked_actions, feature_cols=model.feature_cols
        )

        # (ndpost, 4*m) -> (ndpost, 4, m)
        draws = model.predict_draws(X_query, chunk_size=max(4 * chunk_states, 20_000))
        ndpost = draws.shape[0]
        draws = draws.reshape(ndpost, 4, m)

        # -|theta + dtheta_d(kappa, a)| + |theta + dtheta_d(kappa, 0)|
        neg_abs_theta_next = -np.abs(theta[None, None, :] + draws)
        tau_draws = neg_abs_theta_next - neg_abs_theta_next[:, 0:1, :]  # (ndpost, 4, m)

        tau_mean[start:end] = np.mean(tau_draws, axis=0).T.astype(np.float32)
        tau_std[start:end] = np.std(tau_draws, axis=0).T.astype(np.float32)
        tau_mean[start:end, 0] = 0.0
        tau_std[start:end, 0] = 0.0

    tau_tilde = (tau_mean - float(gamma) * tau_std).astype(np.float32)
    tau_tilde[:, 0] = 0.0
    return {
        "tau_mean": tau_mean,
        "tau_std": tau_std,
        "tau_tilde": tau_tilde,
    }


def _build_mlp_forward(in_dim: int = 12):
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(in_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 1),
    )


def fit_mlp_forward_model(
    states_t: np.ndarray,
    actions_t: np.ndarray,
    dtheta: np.ndarray,
    seed: int = 99,
    epochs: int = 25,
    batch_size: int = 512,
    lr: float = 1e-3,
) -> dict[str, Any]:
    """Fit C5b deterministic MLP forward model on full kappa + one-hot(a) -> dtheta."""
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    X_full = build_design_matrix(states_t, actions_t)
    y_full = np.asarray(dtheta, dtype=np.float32).ravel()
    X_tr, X_te, y_tr, y_te = train_test_split(X_full, y_full, test_size=0.2, random_state=seed)

    scaler = StandardScaler()
    X_tr_s = np.array(X_tr, dtype=np.float32, copy=True)
    X_te_s = np.array(X_te, dtype=np.float32, copy=True)
    X_tr_s[:, :6] = scaler.fit_transform(X_tr[:, :6]).astype(np.float32)
    X_te_s[:, :6] = scaler.transform(X_te[:, :6]).astype(np.float32)

    model = _build_mlp_forward(in_dim=12)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    ds = torch.utils.data.TensorDataset(
        torch.from_numpy(X_tr_s), torch.from_numpy(y_tr)
    )
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb).squeeze(-1), yb)
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        pred_te = model(torch.from_numpy(X_te_s)).squeeze(-1).numpy()

    return {
        "model": model,
        "scaler": scaler,
        "test_r2": float(r2_score(y_te, pred_te)),
        "test_rmse": float(np.sqrt(mean_squared_error(y_te, pred_te))),
    }


def estimate_tau_from_mlp_forward(
    mlp_bundle: dict[str, Any],
    states: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute C5b deterministic tau (tau_std = 0, tau_tilde = tau_mean)."""
    import torch

    model = mlp_bundle["model"]
    scaler: StandardScaler = mlp_bundle["scaler"]
    states = np.asarray(states, dtype=np.float64)
    n = states.shape[0]
    theta = states[:, 4]

    stacked_states = np.tile(states, (4, 1))
    stacked_actions = np.repeat(np.arange(4, dtype=np.int64), n)
    X = build_design_matrix(stacked_states, stacked_actions)
    X[:, :6] = scaler.transform(X[:, :6])
    with torch.no_grad():
        preds = model(torch.from_numpy(X.astype(np.float32))).squeeze(-1).numpy().reshape(4, n)

    neg_abs = -np.abs(theta[None, :] + preds)
    tau_mean = (neg_abs - neg_abs[0:1, :]).T.astype(np.float32)
    tau_mean[:, 0] = 0.0
    tau_std = np.zeros_like(tau_mean)
    return {"tau_mean": tau_mean, "tau_std": tau_std, "tau_tilde": tau_mean.copy()}


def shuffle_tau_across_states(tau_tilde: np.ndarray, seed: int = 99) -> np.ndarray:
    """C6 placebo: permute tau_tilde rows across states preserving marginal distribution."""
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(tau_tilde.shape[0])
    out = np.asarray(tau_tilde[perm], dtype=np.float32).copy()
    out[:, 0] = 0.0
    return out

