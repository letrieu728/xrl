"""kNN novelty / out-of-support mask on standardized state features kappa."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


class NoveltyDetector:
    """Mask out-of-support states whose k-th NN distance exceeds the 95th LOO percentile of D."""

    def __init__(self, k: int = 10, percentile: float = 95.0):
        self.k = int(k)
        self.percentile = float(percentile)
        self.scaler = StandardScaler()
        self.ref_scaled: np.ndarray | None = None
        self.threshold: float = 0.0
        self.nn: NearestNeighbors | None = None

    def fit(self, states: np.ndarray) -> "NoveltyDetector":
        X = np.asarray(states, dtype=np.float64)
        self.ref_scaled = self.scaler.fit_transform(X).astype(np.float32)

        # k+1 neighbors because index 0 is the point itself (leave-one-out distance = col k)
        self.nn = NearestNeighbors(n_neighbors=self.k + 1, metric="euclidean", n_jobs=-1)
        self.nn.fit(self.ref_scaled)
        dists, _ = self.nn.kneighbors(self.ref_scaled, n_neighbors=self.k + 1)
        loo_k_dists = dists[:, self.k]
        self.threshold = float(np.percentile(loo_k_dists, self.percentile))
        return self

    def kth_distance(self, states: np.ndarray) -> np.ndarray:
        if self.nn is None or self.ref_scaled is None:
            raise RuntimeError("NoveltyDetector must be fitted before querying.")
        X = np.asarray(states, dtype=np.float64)
        X_s = self.scaler.transform(X).astype(np.float32)
        dists, _ = self.nn.kneighbors(X_s, n_neighbors=self.k)
        return dists[:, self.k - 1]

    def is_in_support(self, states: np.ndarray) -> np.ndarray:
        """Return boolean mask: True when state is within support (<= 95th LOO percentile)."""
        return self.kth_distance(states) <= self.threshold

    def save(self, path: str | Path) -> None:
        if self.ref_scaled is None:
            raise RuntimeError("Cannot save unfitted NoveltyDetector.")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p,
            k=np.array(self.k, dtype=np.int64),
            percentile=np.array(self.percentile, dtype=np.float64),
            threshold=np.array(self.threshold, dtype=np.float64),
            mean_=self.scaler.mean_,
            scale_=self.scaler.scale_,
            var_=self.scaler.var_,
            n_samples_seen_=np.array(self.scaler.n_samples_seen_, dtype=np.int64),
            ref_scaled=self.ref_scaled,
        )

    @classmethod
    def load(cls, path: str | Path) -> "NoveltyDetector":
        d = np.load(path)
        det = cls(k=int(d["k"]), percentile=float(d["percentile"]))
        det.threshold = float(d["threshold"])
        det.scaler.mean_ = d["mean_"]
        det.scaler.scale_ = d["scale_"]
        det.scaler.var_ = d["var_"]
        det.scaler.n_samples_seen_ = int(d["n_samples_seen_"])
        det.scaler.n_features_in_ = int(det.scaler.mean_.shape[0])
        det.ref_scaled = d["ref_scaled"].astype(np.float32)
        det.nn = NearestNeighbors(n_neighbors=det.k + 1, metric="euclidean", n_jobs=-1)
        det.nn.fit(det.ref_scaled)
        return det

