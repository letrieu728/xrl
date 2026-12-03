"""Evaluation report for SurrogateEnsemble vs BART targets and novelty support."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import mean_squared_error, r2_score

from causal.novelty import NoveltyDetector


def evaluate_surrogate_report(
    ensemble: Any,
    novelty: NoveltyDetector,
    val_states: np.ndarray,
    bart_tau_mean: np.ndarray,
    bart_tau_std: np.ndarray,
    gamma: float = 1.0,
) -> dict[str, Any]:
    """Compute R^2, top-action agreement (incl. no-op=0), coverage, and non-masked fraction."""
    preds = ensemble.predict(val_states)
    pred_mean = preds["tau_mean"]
    pred_std = preds["tau_std"]
    pred_tilde = preds["tau_tilde"]

    bart_tilde = bart_tau_mean - gamma * bart_tau_std
    bart_tilde[:, 0] = 0.0

    in_support = novelty.is_in_support(val_states)
    non_masked_fraction = float(np.mean(in_support))

    # Evaluate accuracy across non-no-op actions 1..3
    y_true = bart_tau_mean[:, 1:]
    y_pred = pred_mean[:, 1:]
    r2_all = float(r2_score(y_true.ravel(), y_pred.ravel()))
    r2_per_action = [float(r2_score(y_true[:, j], y_pred[:, j])) for j in range(3)]
    mse_all = float(mean_squared_error(y_true.ravel(), y_pred.ravel()))

    # Top-action agreement over all 4 actions incl. no-op=0
    top_bart_tilde = np.argmax(bart_tilde, axis=1)
    top_pred_tilde = np.argmax(pred_tilde, axis=1)
    top_action_agreement_lcb = float(np.mean(top_bart_tilde == top_pred_tilde))

    top_bart_mean = np.argmax(bart_tau_mean, axis=1)
    top_pred_mean = np.argmax(pred_mean, axis=1)
    top_action_agreement_mean = float(np.mean(top_bart_mean == top_pred_mean))

    # Calibration coverage: fraction where BART tau_mean falls within pred_mean +/- 1.96*pred_std
    lo = pred_mean[:, 1:] - 1.96 * pred_std[:, 1:]
    hi = pred_mean[:, 1:] + 1.96 * pred_std[:, 1:]
    coverage_95 = float(np.mean((y_true >= lo) & (y_true <= hi)))

    return {
        "n_val": int(len(val_states)),
        "r2_tau_mean": r2_all,
        "r2_per_action_123": r2_per_action,
        "mse_tau_mean": mse_all,
        "top_action_agreement_lcb": top_action_agreement_lcb,
        "top_action_agreement_mean": top_action_agreement_mean,
        "calibration_coverage_95": coverage_95,
        "non_masked_fraction": non_masked_fraction,
        "sigma_d": float(ensemble.sigma_d),
    }

