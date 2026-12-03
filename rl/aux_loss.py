"""Optional C8 auxiliary causal preference + KL(pi || pi0) loss for PPO."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from rl.shaping import ShapingHook


class CausalAuxLoss:
    """Auxiliary loss: -beta * E[mask * sum_a pi(a|s) * z(s,a)] - alpha_h * H(pi) + alpha_kl * KL(pi || pi0).

    Note: ``ppo.py`` already applies ``-cfg.ent_coef * H(pi)`` (default ``0.01``).
    Keep ``alpha_h = 0.0`` when ``cfg.ent_coef = 0.01`` is already active in PPO so
    entropy bonus is not double-counted, or set ``alpha_h = 0.01`` when ``cfg.ent_coef = 0.0``.
    """

    def __init__(
        self,
        shaping_hook: ShapingHook,
        beta: float = 0.05,
        alpha_h: float = 0.0,
        alpha_kl: float = 0.1,
    ):
        self.shaping_hook = shaping_hook
        self.beta = float(beta)
        self.alpha_h = float(alpha_h)
        self.alpha_kl = float(alpha_kl)

    @torch.no_grad()
    def prepare_rollout_cache(
        self,
        b_obs: torch.Tensor,
        pi0_ref: Any | None,
    ) -> dict[str, torch.Tensor | None]:
        """Compute (z, mask, log_probs0) once per rollout update rather than per minibatch."""
        obs_np = b_obs.detach().cpu().numpy()
        last_obs = self.shaping_hook._last_obs_np
        if (
            last_obs is not None
            and self.shaping_hook._last_z_clipped is not None
            and self.shaping_hook._last_mask is not None
            and last_obs.shape == obs_np.shape
            and np.array_equal(last_obs, obs_np)
        ):
            z_clipped = self.shaping_hook._last_z_clipped
            mask = self.shaping_hook._last_mask
        else:
            _zu, z_clipped, mask, _tau = self.shaping_hook.compute_z(obs_np)

        z_t = torch.from_numpy(z_clipped).to(b_obs.dtype)
        mask_t = torch.from_numpy(mask.astype(np.float32)).to(b_obs.dtype)

        log_probs0 = None
        if pi0_ref is not None and self.alpha_kl > 0.0:
            log_probs0 = F.log_softmax(pi0_ref.get_logits(b_obs), dim=-1)

        return {"z_t": z_t, "mask_t": mask_t, "log_probs0": log_probs0}

    def __call__(
        self,
        agent: Any,
        pi0_ref: Any | None,
        obs: torch.Tensor,
        logits: torch.Tensor,
        entropy: torch.Tensor,
        z_mb: torch.Tensor | None = None,
        mask_mb: torch.Tensor | None = None,
        log_probs0_mb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        probs = torch.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)

        if z_mb is not None and mask_mb is not None:
            z_t = z_mb.to(logits.dtype)
            mask_t = mask_mb.to(logits.dtype)
        else:
            with torch.no_grad():
                obs_np = obs.detach().cpu().numpy()
                _z_unclipped, z_clipped, mask, _tau = self.shaping_hook.compute_z(obs_np)
                z_t = torch.from_numpy(z_clipped).to(logits.dtype)
                mask_t = torch.from_numpy(mask.astype(np.float32)).to(logits.dtype)

        # Expected normalized causal advantage on supported states
        causal_pref_per_state = mask_t * torch.sum(probs * z_t, dim=-1)
        causal_pref = causal_pref_per_state.mean()

        if pi0_ref is not None and self.alpha_kl > 0.0:
            if log_probs0_mb is not None:
                log_probs0 = log_probs0_mb.to(logits.dtype)
            else:
                with torch.no_grad():
                    logits0 = pi0_ref.get_logits(obs)
                    log_probs0 = F.log_softmax(logits0, dim=-1)
            kl_per_state = torch.sum(probs * (log_probs - log_probs0), dim=-1)
            kl_loss = kl_per_state.mean()
        else:
            kl_loss = torch.zeros((), dtype=logits.dtype)

        ent_mean = entropy.mean()
        aux_term = -self.beta * causal_pref - self.alpha_h * ent_mean + self.alpha_kl * kl_loss

        info = {
            "aux/loss_total": float(aux_term.item()),
            "aux/causal_pref": float(causal_pref.item()),
            "aux/kl_pi_pi0": float(kl_loss.item()),
            "aux/entropy": float(ent_mean.item()),
        }
        return aux_term, info
