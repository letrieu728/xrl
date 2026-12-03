"""3-MLP surrogate ensemble distilling BART tau_mean and log(tau_std) for fast RL shaping."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def _make_activation(name: str) -> nn.Module:
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    return nn.ReLU()


def _build_mlp_trunk(
    in_dim: int,
    hidden_dim: int,
    n_hidden: int,
    out_dim: int,
    act: str,
    use_layernorm: bool,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    cur_dim = in_dim
    for _ in range(n_hidden):
        layers.append(nn.Linear(cur_dim, hidden_dim))
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(_make_activation(act))
        cur_dim = hidden_dim
    layers.append(nn.Linear(cur_dim, out_dim))
    return nn.Sequential(*layers)


class SurrogateMLP(nn.Module):
    """MLP predicting [tau_mean(a=1..3), log_tau_std(a=1..3)], optionally with separate heads."""

    def __init__(
        self,
        in_dim: int = 8,
        hidden_dim: int = 256,
        n_hidden: int = 2,
        act: str = "relu",
        use_layernorm: bool = False,
        separate_heads: bool = False,
    ):
        super().__init__()
        self.separate_heads = bool(separate_heads)
        self.model_cfg = {
            "in_dim": int(in_dim),
            "hidden_dim": int(hidden_dim),
            "n_hidden": int(n_hidden),
            "act": str(act),
            "use_layernorm": bool(use_layernorm),
            "separate_heads": bool(separate_heads),
        }
        if self.separate_heads:
            self.mu_net = _build_mlp_trunk(in_dim, hidden_dim, n_hidden, 3, act, use_layernorm)
            self.lsd_net = _build_mlp_trunk(
                in_dim, max(128, hidden_dim // 2), max(2, n_hidden - 1), 3, act, use_layernorm
            )
            self.net = None
        else:
            self.net = _build_mlp_trunk(in_dim, hidden_dim, n_hidden, 6, act, use_layernorm)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.separate_heads:
            tau_mean = self.mu_net(x)
            log_tau_std = torch.clamp(self.lsd_net(x), min=-12.0, max=4.0)
            return tau_mean, log_tau_std
        out = self.net(x)
        tau_mean = out[:, :3]
        log_tau_std = torch.clamp(out[:, 3:], min=-12.0, max=4.0)
        return tau_mean, log_tau_std


class SurrogateEnsemble:
    """Ensemble of 3 MLPs with saved StandardScaler, target unscaling, and frozen sigma_D."""

    def __init__(
        self,
        models: list[SurrogateMLP],
        scaler: StandardScaler,
        gamma: float = 1.0,
        sigma_d: float = 1.0,
        mu_scale: np.ndarray | None = None,
        lsd_mean: np.ndarray | None = None,
        lsd_scale: np.ndarray | None = None,
    ):
        self.models = models
        self.scaler = scaler
        self.gamma = float(gamma)
        self.sigma_d = float(max(sigma_d, 1e-6))
        self.mu_scale = (
            np.ones(3, dtype=np.float32)
            if mu_scale is None
            else np.asarray(mu_scale, dtype=np.float32)
        )
        self.lsd_mean = (
            np.zeros(3, dtype=np.float32)
            if lsd_mean is None
            else np.asarray(lsd_mean, dtype=np.float32)
        )
        self.lsd_scale = (
            np.ones(3, dtype=np.float32)
            if lsd_scale is None
            else np.asarray(lsd_scale, dtype=np.float32)
        )

    def _scale(self, states: np.ndarray) -> torch.Tensor:
        X_s = self.scaler.transform(np.asarray(states, dtype=np.float64)).astype(np.float32)
        return torch.from_numpy(X_s)

    @torch.no_grad()
    def predict(self, states: np.ndarray) -> dict[str, np.ndarray]:
        """Predict 4-action tau_mean, tau_std, and LCB tau_tilde (action 0 fixed to 0.0)."""
        x = self._scale(states)
        n = x.shape[0]
        means = []
        stds = []
        for m in self.models:
            m.eval()
            z_mu, z_lsd = m(x)
            mu = z_mu.numpy() * self.mu_scale[None, :]
            lsd = np.clip(z_lsd.numpy() * self.lsd_scale[None, :] + self.lsd_mean[None, :], -14.0, 4.0)
            means.append(mu)
            stds.append(np.exp(lsd))

        mean_stack = np.stack(means, axis=0)  # (E, N, 3)
        std_stack = np.stack(stds, axis=0)    # (E, N, 3)

        tau_mean_3 = np.mean(mean_stack, axis=0)
        # Combine BART aleatoric variance + ensemble epistemic variance
        total_var_3 = np.mean(std_stack ** 2, axis=0) + np.var(mean_stack, axis=0)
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
        payload = {
            "state_dicts": [m.state_dict() for m in self.models],
            "model_cfg": getattr(self.models[0], "model_cfg", None) if self.models else None,
            "scaler_mean": self.scaler.mean_,
            "scaler_scale": self.scaler.scale_,
            "scaler_var": self.scaler.var_,
            "scaler_n_samples": int(self.scaler.n_samples_seen_),
            "gamma": self.gamma,
            "sigma_d": self.sigma_d,
            "mu_scale": self.mu_scale,
            "lsd_mean": self.lsd_mean,
            "lsd_scale": self.lsd_scale,
        }
        torch.save(payload, p)

    @classmethod
    def load(cls, path: str | Path) -> "SurrogateEnsemble":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        scaler = StandardScaler()
        scaler.mean_ = payload["scaler_mean"]
        scaler.scale_ = payload["scaler_scale"]
        scaler.var_ = payload["scaler_var"]
        scaler.n_samples_seen_ = int(payload["scaler_n_samples"])
        scaler.n_features_in_ = int(scaler.mean_.shape[0])

        model_cfg = payload.get("model_cfg") or {"in_dim": scaler.n_features_in_}
        models = []
        for sd in payload["state_dicts"]:
            m = SurrogateMLP(**model_cfg)
            m.load_state_dict(sd)
            m.eval()
            models.append(m)
        return cls(
            models=models,
            scaler=scaler,
            gamma=float(payload["gamma"]),
            sigma_d=float(payload["sigma_d"]),
            mu_scale=payload.get("mu_scale"),
            lsd_mean=payload.get("lsd_mean"),
            lsd_scale=payload.get("lsd_scale"),
        )


def train_surrogate_ensemble(
    states: np.ndarray,
    tau_mean: np.ndarray,
    tau_std: np.ndarray,
    in_support_mask: np.ndarray | None = None,
    gamma: float = 1.0,
    n_models: int = 3,
    epochs: int = 40,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 100,
    hidden_dim: int = 256,
    n_hidden: int = 2,
    act: str = "relu",
    use_layernorm: bool = False,
    separate_heads: bool = False,
    use_cosine: bool = False,
    lsd_weight: float = 0.1,
    weight_decay: float = 0.0,
    use_bootstrap: bool = True,
) -> dict[str, Any]:
    """Train 3-MLP surrogate ensemble on normalized BART targets and return val split."""
    states = np.asarray(states, dtype=np.float64)
    tau_mean = np.asarray(tau_mean, dtype=np.float32)
    tau_std = np.asarray(tau_std, dtype=np.float32)

    idx = np.arange(states.shape[0])
    tr_idx, val_idx = train_test_split(idx, test_size=0.15, random_state=seed)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(states[tr_idx]).astype(np.float32)
    y_mu_tr = tau_mean[tr_idx, 1:]
    y_logsd_tr = np.log(np.clip(tau_std[tr_idx, 1:], 1e-5, None)).astype(np.float32)

    mu_scale = np.maximum(np.std(y_mu_tr, axis=0), 1e-5).astype(np.float32)
    lsd_mean = np.mean(y_logsd_tr, axis=0).astype(np.float32)
    lsd_scale = np.maximum(np.std(y_logsd_tr, axis=0), 1e-3).astype(np.float32)

    z_mu_tr = (y_mu_tr / mu_scale[None, :]).astype(np.float32)
    z_lsd_tr = ((y_logsd_tr - lsd_mean[None, :]) / lsd_scale[None, :]).astype(np.float32)

    # Compute fixed normalization scale sigma_D over supported training states
    tau_tilde_tr = tau_mean[tr_idx] - gamma * tau_std[tr_idx]
    tau_tilde_tr[:, 0] = 0.0
    if in_support_mask is not None:
        sup_tr = np.asarray(in_support_mask[tr_idx], dtype=bool)
        tau_for_scale = tau_tilde_tr[sup_tr] if np.any(sup_tr) else tau_tilde_tr
    else:
        tau_for_scale = tau_tilde_tr
    centered_tr = tau_for_scale - np.mean(tau_for_scale, axis=1, keepdims=True)
    sigma_d = float(max(np.std(centered_tr), 1e-6))

    models: list[SurrogateMLP] = []
    loss_fn = nn.MSELoss()

    for m_idx in range(n_models):
        torch.manual_seed(seed + m_idx * 17)
        rng = np.random.default_rng(seed + m_idx * 17)
        if use_bootstrap:
            boot_pos = rng.integers(0, len(tr_idx), size=len(tr_idx))
        else:
            boot_pos = np.arange(len(tr_idx))

        ds = torch.utils.data.TensorDataset(
            torch.from_numpy(X_tr[boot_pos]),
            torch.from_numpy(z_mu_tr[boot_pos]),
            torch.from_numpy(z_lsd_tr[boot_pos]),
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
        model = SurrogateMLP(
            in_dim=states.shape[1],
            hidden_dim=hidden_dim,
            n_hidden=n_hidden,
            act=act,
            use_layernorm=use_layernorm,
            separate_heads=separate_heads,
        )
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.01)
            if use_cosine
            else None
        )

        model.train()
        for _ in range(epochs):
            for xb, yb_mu, yb_lsd in loader:
                opt.zero_grad()
                p_mu, p_lsd = model(xb)
                loss = loss_fn(p_mu, yb_mu) + lsd_weight * loss_fn(p_lsd, yb_lsd)
                loss.backward()
                opt.step()
            if scheduler is not None:
                scheduler.step()
        model.eval()
        models.append(model)

    ensemble = SurrogateEnsemble(
        models=models,
        scaler=scaler,
        gamma=gamma,
        sigma_d=sigma_d,
        mu_scale=mu_scale,
        lsd_mean=lsd_mean,
        lsd_scale=lsd_scale,
    )
    return {
        "ensemble": ensemble,
        "val_indices": val_idx,
        "sigma_d": sigma_d,
    }

