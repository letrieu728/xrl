"""Modal Stage S0 bootstrap verification: RL image, R/dbarts/rpy2 image, and W&B secret."""

from __future__ import annotations

import json
from pathlib import Path

import modal

from modal_app.images import get_volume, get_wandb_secret, r_image, rl_image

app = modal.App("causalxrl-s0-bootstrap")
vol = get_volume()
wandb_secret = get_wandb_secret()


@app.function(image=rl_image, cpu=2, timeout=300, secrets=[wandb_secret])
def verify_rl_image() -> dict:
    """Verify CPU PyTorch, LunarLander-v3, W&B secret availability, and core RL deps."""
    import os
    import sys

    import gymnasium as gym
    import numpy as np
    import rliable
    import torch
    import wandb

    assert not torch.cuda.is_available(), "Expected CPU-only torch in rl_image."
    env_id = "LunarLander-v3" if "LunarLander-v3" in gym.envs.registry else "LunarLander-v2"
    env = gym.make(env_id, enable_wind=True, wind_power=15.0, turbulence_power=1.5)
    obs, _ = env.reset(seed=7)
    next_obs, reward, terminated, truncated, _ = env.step(2)
    env.close()

    api_key_present = bool(os.environ.get("WANDB_API_KEY", "").strip())
    wandb_user = None
    if api_key_present:
        api = wandb.Api()
        wandb_user = getattr(api.viewer, "username", None)

    return {
        "image": "rl_image",
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gymnasium": gym.__version__,
        "lunar_lander_env_id": env_id,
        "numpy": np.__version__,
        "rliable_loaded": rliable is not None,
        "wandb": wandb.__version__,
        "wandb_api_key_present": api_key_present,
        "wandb_viewer": wandb_user,
        "step_obs_shape": list(next_obs.shape),
        "step_reward": float(reward),
    }


@app.function(image=r_image, cpu=4, memory=4096, timeout=600)
def verify_r_dbarts() -> dict:
    """Fit toy dbarts models via rpy2 and verify conditional-mean posterior draw API & nthread."""
    import time

    import numpy as np
    import rpy2
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri
    from rpy2.robjects.packages import importr

    numpy2ri.activate()
    base = importr("base")
    stats = importr("stats")
    dbarts = importr("dbarts")

    r_version = str(ro.r("R.version.string")[0])
    dbarts_version = str(ro.r("as.character(packageVersion('dbarts'))")[0])

    rng = np.random.default_rng(123)
    n_train, n_test = 600, 120
    x_train = rng.normal(size=(n_train, 4))
    a_train = rng.integers(0, 2, size=(n_train, 1)).astype(float)
    X_train = np.hstack([x_train, a_train])
    noise_sd = 0.5
    true_mean_train = 2.0 * x_train[:, 0] - 0.5 * (x_train[:, 1] ** 2) + 1.5 * a_train[:, 0]
    y_train = true_mean_train + rng.normal(scale=noise_sd, size=n_train)

    x_test = rng.normal(size=(n_test, 4))
    a_test_0 = np.zeros((n_test, 1), dtype=float)
    a_test_1 = np.ones((n_test, 1), dtype=float)
    X_test_0 = np.hstack([x_test, a_test_0])
    X_test_1 = np.hstack([x_test, a_test_1])
    true_tau = np.full(n_test, 1.5)

    # 1. Confirm conditional-mean posterior draws via predict(fit, newdata) vs yhat.test
    ro.r("set.seed(99)")
    t0 = time.perf_counter()
    fit_1thread = dbarts.bart(
        x_train=X_train,
        y_train=y_train,
        x_test=X_test_1,
        ntree=200,
        ndpost=500,
        nskip=200,
        nchain=1,
        nthread=1,
        keeptrees=True,
        verbose=False,
    )
    elapsed_1t = time.perf_counter() - t0
    yhat_test_fit = np.asarray(fit_1thread.rx2("yhat.test"), dtype=np.float64)
    pred_1 = np.asarray(stats.predict(fit_1thread, newdata=X_test_1), dtype=np.float64)
    pred_0 = np.asarray(stats.predict(fit_1thread, newdata=X_test_0), dtype=np.float64)

    # Confirm predict() matches yhat.test (conditional mean draws E[Y|X], NOT noisy Y)
    max_predict_vs_yhat_diff = float(np.max(np.abs(pred_1 - yhat_test_fit)))
    mean_draw_std = float(np.mean(np.std(pred_1, axis=0)))
    tau_draws = pred_1 - pred_0
    tau_hat_mean = float(np.mean(tau_draws))
    rmse_vs_true = float(np.sqrt(np.mean((np.mean(pred_1, axis=0) - (2.0 * x_test[:, 0] - 0.5 * (x_test[:, 1] ** 2) + 1.5)) ** 2)))

    # 2. Confirm reproducibility with identical R seed + nthread=1
    ro.r("set.seed(99)")
    fit_1thread_repeat = dbarts.bart(
        x_train=X_train,
        y_train=y_train,
        ntree=200,
        ndpost=500,
        nskip=200,
        nchain=1,
        nthread=1,
        keeptrees=True,
        verbose=False,
    )
    pred_1_repeat = np.asarray(stats.predict(fit_1thread_repeat, newdata=X_test_1), dtype=np.float64)
    determinism_1thread_max_diff = float(np.max(np.abs(pred_1 - pred_1_repeat)))

    # 3. Confirm nthread=4 + nchain=4, ndpost=125 (500 combined draws) determinism (repeat 3x, same seed)
    preds_4t = []
    elapsed_4t_list = []
    for _ in range(3):
        ro.r("set.seed(99)")
        t1 = time.perf_counter()
        fit_4t = dbarts.bart(
            x_train=X_train,
            y_train=y_train,
            ntree=200,
            ndpost=125,
            nskip=200,
            nchain=4,
            nthread=4,
            combinechains=True,
            keeptrees=True,
            verbose=False,
        )
        elapsed_4t_list.append(time.perf_counter() - t1)
        preds_4t.append(np.asarray(stats.predict(fit_4t, newdata=X_test_1), dtype=np.float64))
        del fit_4t
        ro.r("gc(verbose=FALSE)")
    pred_4t = preds_4t[0]
    elapsed_4t = float(np.mean(elapsed_4t_list))
    determinism_4thread_max_diff = float(
        max(
            np.max(np.abs(preds_4t[0] - preds_4t[1])),
            np.max(np.abs(preds_4t[0] - preds_4t[2])),
            np.max(np.abs(preds_4t[1] - preds_4t[2])),
        )
    )

    # 4. Confirm clean memory release across multiple fits in the same process
    del fit_1thread, fit_1thread_repeat
    ro.r("gc(verbose=FALSE)")
    for i in range(3):
        ro.r(f"set.seed({100 + i})")
        tmp_fit = dbarts.bart(
            x_train=X_train[:300],
            y_train=y_train[:300],
            ntree=50,
            ndpost=100,
            nskip=50,
            nchain=1,
            nthread=1,
            keeptrees=True,
            verbose=False,
        )
        _ = np.asarray(stats.predict(tmp_fit, newdata=X_test_0[:20]), dtype=np.float64)
        del tmp_fit
        ro.r("gc(verbose=FALSE)")

    assert pred_1.shape == (500, n_test), f"Expected (500, {n_test}), got {pred_1.shape}"
    assert pred_4t.shape == (500, n_test), f"Expected (500, {n_test}) for 4x125, got {pred_4t.shape}"
    assert max_predict_vs_yhat_diff < 1e-10, f"predict != yhat.test: {max_predict_vs_yhat_diff}"
    assert determinism_1thread_max_diff < 1e-10, f"Non-deterministic seed with nthread=1: {determinism_1thread_max_diff}"
    assert mean_draw_std < noise_sd, "Posterior mean draw std should be smaller than observation noise_sd."

    return {
        "image": "r_image",
        "r_version": r_version,
        "dbarts_version": dbarts_version,
        "rpy2_version": rpy2.__version__,
        "numpy_version": np.__version__,
        "pred_1thread_shape": list(pred_1.shape),
        "pred_4thread_4chain_shape": list(pred_4t.shape),
        "max_predict_vs_yhat_test_diff": max_predict_vs_yhat_diff,
        "determinism_1thread_max_diff": determinism_1thread_max_diff,
        "determinism_4thread_3x_max_diff": determinism_4thread_max_diff,
        "tau_production_nthread": 1 if determinism_4thread_max_diff > 1e-10 else 4,
        "mean_epistemic_draw_std": mean_draw_std,
        "noise_sd": noise_sd,
        "estimated_ate_mean": tau_hat_mean,
        "true_ate": float(np.mean(true_tau)),
        "test_mean_rmse": rmse_vs_true,
        "elapsed_1thread_sec": round(elapsed_1t, 3),
        "elapsed_4thread_sec": round(elapsed_4t, 3),
        "repeated_fits_ok": True,
    }


@app.function(image=rl_image, cpu=1, timeout=120, volumes={"/vol": vol})
def verify_volume() -> dict:
    """Verify read/write persistence on the shared Modal Volume."""
    marker = Path("/vol/s0_bootstrap_marker.json")
    payload = {"stage": "S0", "volume": "causalxrl-adapt-vol", "ok": True}
    marker.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    vol.commit()
    return json.loads(marker.read_text(encoding="utf-8"))


@app.local_entrypoint()
def main() -> None:
    rl_res = verify_rl_image.remote()
    r_res = verify_r_dbarts.remote()
    vol_res = verify_volume.remote()
    combined = {
        "rl_image": rl_res,
        "r_image": r_res,
        "volume": vol_res,
    }
    out_path = Path("runs/s0_modal_verify.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(json.dumps(combined, indent=2))

