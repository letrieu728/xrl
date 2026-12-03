"""Batch-level conservative causal reward shaping hook and causal model adapters (Stage S6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from causal.novelty import NoveltyDetector
from causal.tau import estimate_tau_from_mlp_forward
from surrogate.ensemble import SurrogateEnsemble
from surrogate.knn import KNNSurrogate


class ShuffledCausalAdapter:
    """C6 placebo adapter: permutes reference tau rows across states, preserving marginals."""

    def __init__(self, base_knn: KNNSurrogate, seed: int = 99):
        rng = np.random.default_rng(int(seed))
        perm = rng.permutation(base_knn.ref_tau_mean.shape[0])
        self.knn = KNNSurrogate(
            ref_states_scaled=base_knn.ref_states_scaled,
            ref_tau_mean=base_knn.ref_tau_mean[perm].copy(),
            ref_tau_std=base_knn.ref_tau_std[perm].copy(),
            scaler=base_knn.scaler,
            gamma=base_knn.gamma,
            sigma_d=base_knn.sigma_d,
            k=base_knn.k,
            eps=base_knn.eps,
        )
        self.sigma_d = self.knn.sigma_d
        self.gamma = self.knn.gamma

    def predict(self, states: np.ndarray) -> dict[str, np.ndarray]:
        return self.knn.predict(states)


class MLPForwardCausalAdapter:
    """C5b deterministic MLP forward-model adapter exposing predict(states) -> tau dict."""

    def __init__(self, mlp_bundle: dict[str, Any], sigma_d: float):
        self.mlp_bundle = mlp_bundle
        self.sigma_d = float(max(sigma_d, 1e-6))

    def predict(self, states: np.ndarray) -> dict[str, np.ndarray]:
        return estimate_tau_from_mlp_forward(self.mlp_bundle, states)


def load_causal_predictor(
    causal_source: str,
    knn_path: str | Path | None = None,
    surrogate_path: str | Path | None = None,
    bart_tau_npz_path: str | Path | None = None,
    c5b_ckpt_path: str | Path | None = None,
    novelty: NoveltyDetector | None = None,
    seed: int = 100,
) -> Any:
    """Load the unified predict(states) causal estimator for C3/C4/C5/C5b/C6/C8."""
    src = causal_source.lower()
    if src in ("knn", "c4", "c3", "c8"):
        if knn_path is not None:
            return KNNSurrogate.load(knn_path)
        if surrogate_path is not None:
            return SurrogateEnsemble.load(surrogate_path)
        raise ValueError(f"Need knn_path or surrogate_path for causal_source={causal_source}")

    if src == "surrogate":
        if surrogate_path is None:
            raise ValueError("surrogate_path is required for causal_source='surrogate'")
        return SurrogateEnsemble.load(surrogate_path)

    if src in ("bart_c5_unadjusted", "c5"):
        if bart_tau_npz_path is None:
            raise ValueError("bart_tau_npz_path is required for C5 unadjusted")
        from surrogate.knn import fit_knn_surrogate

        d = np.load(bart_tau_npz_path)
        sampled_states = d["sampled_states"]
        in_sup = novelty.is_in_support(sampled_states) if novelty is not None else None
        out = fit_knn_surrogate(
            states=sampled_states,
            tau_mean=d["tau_c5_mean"],
            tau_std=d["tau_c5_std"],
            in_support_mask=in_sup,
            gamma=1.0,
            k=10,
            seed=seed,
        )
        return out["knn"]

    if src in ("mlp_forward_c5b", "c5b"):
        if c5b_ckpt_path is None:
            raise ValueError("c5b_ckpt_path is required for C5b MLP forward model")
        bundle = torch.load(c5b_ckpt_path, map_location="cpu", weights_only=False)
        sigma_d = 1.0
        if knn_path is not None and Path(knn_path).exists():
            sigma_d = KNNSurrogate.load(knn_path).sigma_d
        elif bart_tau_npz_path is not None and Path(bart_tau_npz_path).exists():
            d = np.load(bart_tau_npz_path)
            tau_c5b = estimate_tau_from_mlp_forward(bundle, d["sampled_states"])["tau_tilde"]
            sup = novelty.is_in_support(d["sampled_states"]) if novelty is not None else np.ones(len(tau_c5b), dtype=bool)
            vals = tau_c5b[sup] if np.any(sup) else tau_c5b
            centered = vals - np.mean(vals, axis=1, keepdims=True)
            sigma_d = float(max(np.std(centered), 1e-6))
        return MLPForwardCausalAdapter(bundle, sigma_d=sigma_d)

    if src in ("shuffled_c6", "c6"):
        if knn_path is None:
            raise ValueError("knn_path is required for C6 shuffled placebo")
        base_knn = KNNSurrogate.load(knn_path)
        return ShuffledCausalAdapter(base_knn, seed=seed + 999)

    raise ValueError(f"Unknown causal_source: {causal_source}")


class ShapingHook:
    """Batch-level causal reward shaping over PPO rollout buffers using pre-action obs_t.

    Formula:
      - ``mask = novelty.is_in_support(obs_t)``
      - ``tau_tilde = causal_model.predict(obs_t)["tau_tilde"]``  (col 0 == 0)
      - ``z = (tau_tilde - mean_a(tau_tilde)) / sigma_d``
      - ``delta = lambda_t * mask * clip(z[a_t], -c, c)``
      - ``r_shaped = raw_rewards + delta`` (identically equals ``raw_rewards`` when ``mask == False``)
    """

    def __init__(
        self,
        causal_model: Any,
        novelty: NoveltyDetector,
        sigma_d: float | None = None,
        lam: float = 0.1,
        clip_c: float = 3.0,
        decay_start: float = 0.8,
    ):
        self.causal_model = causal_model
        self.novelty = novelty
        resolved_sigma = getattr(causal_model, "sigma_d", 1.0) if sigma_d is None else sigma_d
        self.sigma_d = float(max(resolved_sigma, 1e-6))
        self.lam = float(lam)
        self.clip_c = float(clip_c)
        self.decay_start = float(decay_start)
        self.batch_stats_history: list[dict[str, float]] = []
        self._last_obs_np: np.ndarray | None = None
        self._last_z_clipped: np.ndarray | None = None
        self._last_mask: np.ndarray | None = None

    def current_lambda(self, phase_progress: float) -> float:
        """Linearly decay lambda to 0 over [decay_start, 1.0] (last 20% by default)."""
        p = float(np.clip(phase_progress, 0.0, 1.0))
        if p <= self.decay_start:
            return self.lam
        denom = max(1e-8, 1.0 - self.decay_start)
        return self.lam * max(0.0, (1.0 - p) / denom)

    def compute_z(self, obs_np: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute unclipped z, clipped z in [-c, c], and boolean support mask."""
        obs_arr = np.asarray(obs_np, dtype=np.float32)
        mask = self.novelty.is_in_support(obs_arr)
        preds = self.causal_model.predict(obs_arr)
        tau_tilde = np.asarray(preds["tau_tilde"], dtype=np.float32)
        tau_tilde[:, 0] = 0.0
        z_unclipped = (tau_tilde - np.mean(tau_tilde, axis=-1, keepdims=True)) / self.sigma_d
        z_clipped = np.clip(z_unclipped, -self.clip_c, self.clip_c).astype(np.float32)
        return z_unclipped.astype(np.float32), z_clipped, mask, tau_tilde

    def shape_batch(
        self,
        obs_t: torch.Tensor,
        actions_t: torch.Tensor,
        raw_rewards: torch.Tensor,
        phase_progress: float,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Apply conservative batch-level shaping without altering raw_rewards or obs_t."""
        orig_shape = raw_rewards.shape
        obs_np = obs_t.detach().cpu().numpy().reshape(-1, obs_t.shape[-1])
        act_np = actions_t.detach().cpu().numpy().reshape(-1).astype(np.int64)
        raw_np = raw_rewards.detach().cpu().numpy().reshape(-1)

        _z_unclipped, z_clipped, mask, tau_tilde = self.compute_z(obs_np)
        self._last_obs_np = obs_np
        self._last_z_clipped = z_clipped
        self._last_mask = mask
        lam_t = self.current_lambda(phase_progress)
        chosen_z = z_clipped[np.arange(len(act_np)), act_np]
        chosen_tau = tau_tilde[np.arange(len(act_np)), act_np]

        # Enforce zero shaping strictly on out-of-support states
        delta_np = np.where(mask, lam_t * chosen_z, 0.0).astype(np.float32)
        delta_tensor = torch.from_numpy(delta_np.reshape(orig_shape)).to(raw_rewards.dtype)
        r_shaped = raw_rewards + delta_tensor

        abs_delta = np.abs(delta_np)
        abs_sup = abs_delta[mask] if np.any(mask) else abs_delta
        stats = {
            "shaping/lambda_t": float(lam_t),
            "shaping/median_abs": float(np.median(abs_delta)),
            "shaping/mean_abs": float(np.mean(abs_delta)),
            "shaping/p95_abs": float(np.percentile(abs_delta, 95)),
            "shaping/median_abs_supported": float(np.median(abs_sup)),
            "shaping/active_fraction": float(np.mean(mask)),
            "shaping/mean_delta": float(np.mean(delta_np)),
            "shaping/mean_raw_reward": float(np.mean(raw_np)),
            "shaping/mean_shaped_reward": float(np.mean(raw_np + delta_np)),
            "shaping/mean_chosen_tau_tilde": float(np.mean(chosen_tau[mask])) if np.any(mask) else 0.0,
        }
        self.batch_stats_history.append(stats)
        return r_shaped, stats

