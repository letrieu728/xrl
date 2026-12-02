"""Distance-weighted kNN lookup surrogate over BART 50k states (Gate G4 official fallback)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class KNNSurrogate:
    """Distance-weighted k-NN lookup predicting tau_mean, tau_std, and tau_tilde."""

    def __init__(
        self,
        ref_states_scaled: np.ndarray,
        ref_tau_mean: np.ndarray,
        ref_tau_std: np.ndarray,
        scaler: StandardScaler,
        gamma: float = 1.0,
        sigma_d: float = 1.0,
        k: int = 10,
        eps: float = 1e-4,
    ):
        self.ref_states_scaled = np.asarray(ref_states_scaled, dtype=np.float32)
        self.ref_tau_mean = np.asarray(ref_tau_mean, dtype=np.float32)
        self.ref_tau_std = np.asarray(ref_tau_std, dtype=np.float32)
        self.scaler = scaler
        self.gamma = float(gamma)
        self.sigma_d = float(max(sigma_d, 1e-6))
        self.k = int(k)
        self.eps = float(eps)
        self._tree = cKDTree(self.ref_states_scaled)

    def predict(self, states: np.ndarray) -> dict[str, np.ndarray]:
        """Query kNN over standardized states and return tau_mean, tau_std, tau_tilde (N, 4)."""
        x_s = self.scaler.transform(np.asarray(states, dtype=np.float64)).astype(np.float32)
        n = x_s.shape[0]
        dists, idxs = self._tree.query(x_s, k=self.k, workers=-1)
        if self.k == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]

        # Inverse-distance weights normalized per query row
        inv_d = 1.0 / (np.asarray(dists, dtype=np.float64) + self.eps)
        weights = (inv_d / np.sum(inv_d, axis=1, keepdims=True)).astype(np.float32)  # (N, k)

        nbr_mean = self.ref_tau_mean[idxs]  # (N, k, 3)
        nbr_std = self.ref_tau_std[idxs]    # (N, k, 3)

        tau_mean_3 = np.sum(weights[:, :, None] * nbr_mean, axis=1)  # (N, 3)
        # Total variance = weighted aleatoric BART variance + neighbor epistemic spread
        diff_sq = (nbr_mean - tau_mean_3[:, None, :]) ** 2
        total_var_3 = np.sum(weights[:, :, None] * (nbr_std ** 2 + diff_sq), axis=1)
        tau_std_3 = np.sqrt(np.maximum(total_var_3, 0.0))

        tau_mean = np.zeros((n, 4), dtype=np.float32)
        tau_std = np.zeros((n, 4), dtype=np.float32)
        tau_mean[:, 1:] = tau_mean_3.astype(np.float32)
        tau_std[:, 1:] = tau_std_3.astype(np.float32)
        tau_tilde = (tau_mean - self.gamma * tau_std).astype(np.float32)
        tau_tilde[:, 0] = 0.0

        return {
            "tau_mean": tau_mean,
            "tau_std": tau_std,
            "tau_tilde": tau_tilde,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            ref_states_scaled=self.ref_states_scaled,
            ref_tau_mean=self.ref_tau_mean,
            ref_tau_std=self.ref_tau_std,
            scaler_mean=self.scaler.mean_,
            scaler_scale=self.scaler.scale_,
            scaler_var=self.scaler.var_,
            scaler_n_samples=np.array([int(self.scaler.n_samples_seen_)], dtype=np.int64),
            gamma=np.array([self.gamma], dtype=np.float64),
            sigma_d=np.array([self.sigma_d], dtype=np.float64),
            k=np.array([self.k], dtype=np.int64),
            eps=np.array([self.eps], dtype=np.float64),
        )

    @classmethod
    def load(cls, path: str | Path) -> "KNNSurrogate":
        d = np.load(path)
        scaler = StandardScaler()
        scaler.mean_ = d["scaler_mean"]
        scaler.scale_ = d["scaler_scale"]
        scaler.var_ = d["scaler_var"]
        scaler.n_samples_seen_ = int(d["scaler_n_samples"][0])
        scaler.n_features_in_ = int(scaler.mean_.shape[0])
        return cls(
            ref_states_scaled=d["ref_states_scaled"],
            ref_tau_mean=d["ref_tau_mean"],
            ref_tau_std=d["ref_tau_std"],
            scaler=scaler,
            gamma=float(d["gamma"][0]),
            sigma_d=float(d["sigma_d"][0]),
            k=int(d["k"][0]),
            eps=float(d["eps"][0]),
        )


def fit_knn_surrogate(
    states: np.ndarray,
    tau_mean: np.ndarray,
    tau_std: np.ndarray,
    in_support_mask: np.ndarray | None = None,
    gamma: float = 1.0,
    k: int = 10,
    eps: float = 1e-4,
    seed: int = 100,
) -> dict[str, Any]:
    """Fit weighted kNN lookup surrogate on the identical 85/15 train/val split."""
    states = np.asarray(states, dtype=np.float64)
    tau_mean = np.asarray(tau_mean, dtype=np.float32)
    tau_std = np.asarray(tau_std, dtype=np.float32)

    idx = np.arange(states.shape[0])
    tr_idx, val_idx = train_test_split(idx, test_size=0.15, random_state=seed)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(states[tr_idx]).astype(np.float32)

    tau_tilde_tr = tau_mean[tr_idx] - gamma * tau_std[tr_idx]
    tau_tilde_tr[:, 0] = 0.0
    if in_support_mask is not None:
        sup_tr = np.asarray(in_support_mask[tr_idx], dtype=bool)
        tau_for_scale = tau_tilde_tr[sup_tr] if np.any(sup_tr) else tau_tilde_tr
    else:
        tau_for_scale = tau_tilde_tr
    centered_tr = tau_for_scale - np.mean(tau_for_scale, axis=1, keepdims=True)
    sigma_d = float(max(np.std(centered_tr), 1e-6))

    knn = KNNSurrogate(
        ref_states_scaled=X_tr,
        ref_tau_mean=tau_mean[tr_idx, 1:],
        ref_tau_std=tau_std[tr_idx, 1:],
        scaler=scaler,
        gamma=gamma,
        sigma_d=sigma_d,
        k=k,
        eps=eps,
    )
    return {
        "knn": knn,
        "val_indices": val_idx,
        "sigma_d": sigma_d,
    }

