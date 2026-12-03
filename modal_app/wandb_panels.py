"""W&B 4-panel logging helpers, bad-behavior evaluation, and Panel 3 visualizations (Stage S7)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import yaml

from envs.lunar_env import make_lunar_env

REPO_ROOT = Path(__file__).resolve().parents[1]
REMOTE_PROJECT_DIR = Path("/root/xrl")


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    for base in (Path.cwd(), REMOTE_PROJECT_DIR, REPO_ROOT):
        alt = base / p
        if alt.exists():
            return alt
    return p


def evaluate_bad_behavior(
    agent: Any,
    mode: str = "eval_t",
    env_t_cfg: dict[str, Any] | str | None = None,
    n_episodes: int = 200,
    seed_offset: int = 35_000,
    bad_behavior_yaml: str | Path = "configs/bad_behavior.yaml",
    collect_rollout: bool = False,
    max_rollout_steps: int = 10_000,
) -> dict[str, Any]:
    """Measure frozen bad-behavior rates over deterministic rollouts on Env-T / Env-N."""
    with open(_resolve_path(bad_behavior_yaml), "r", encoding="utf-8") as f:
        bb_cfg = yaml.safe_load(f)

    cands = {c["name"]: c["thresholds"] for c in bb_cfg["candidates"]}
    th_low = cands["side_engine_low_alt_stable"]
    th_wrong = cands["wrong_way_side_engine"]

    y_max = float(th_low["y_max"])
    theta_max = float(th_low["theta_max"])
    omega_max = float(th_low["omega_max"])
    side_actions = set(int(a) for a in th_low["actions"])
    theta_min = float(th_wrong["theta_min"])

    env = make_lunar_env(mode=mode, env_t_cfg=env_t_cfg)
    total_steps = 0
    low_alt_count = 0
    wrong_way_count = 0
    ep_returns = []
    ep_success = []

    states_buf = []
    actions_buf = []

    try:
        for i in range(n_episodes):
            obs, _ = env.reset(seed=int(seed_offset + i))
            done = False
            while not done:
                act = agent.act_deterministic(obs)
                x, y, vx, vy, theta, omega, leg1, leg2 = [float(v) for v in obs]
                total_steps += 1

                if (
                    leg1 == 0.0
                    and leg2 == 0.0
                    and y < y_max
                    and abs(theta) < theta_max
                    and abs(omega) < omega_max
                    and act in side_actions
                ):
                    low_alt_count += 1

                if (theta > theta_min and act == 3) or (theta < -theta_min and act == 1):
                    wrong_way_count += 1

                if collect_rollout and len(states_buf) < max_rollout_steps:
                    states_buf.append(np.asarray(obs, dtype=np.float32))
                    actions_buf.append(int(act))

                obs, _r, term, trunc, info = env.step(act)
                done = term or trunc
                if done:
                    ep_info = info["eval_episode"]
                    ep_returns.append(float(ep_info["return_original"]))
                    ep_success.append(float(ep_info["success_landed"]))
    finally:
        env.close()

    denom = max(1, total_steps)
    out: dict[str, Any] = {
        "n_episodes": int(n_episodes),
        "n_steps": int(total_steps),
        "side_engine_low_alt_stable_rate": float(low_alt_count / denom),
        "wrong_way_side_engine_rate": float(wrong_way_count / denom),
        "mean_return_original": float(np.mean(ep_returns)) if ep_returns else 0.0,
        "success_landed_rate": float(np.mean(ep_success)) if ep_success else 0.0,
    }
    if collect_rollout:
        out["rollout_states"] = np.asarray(states_buf, dtype=np.float32)
        out["rollout_actions"] = np.asarray(actions_buf, dtype=np.int64)
    return out


def compute_learning_metrics(
    eval_history: list[dict[str, Any]],
    target_success: float = 0.652,
) -> dict[str, float | int | None]:
    """Compute steps-to-threshold and normalized AUC across eval_history checkpoints."""
    if not eval_history:
        return {"steps_to_threshold": None, "auc_success": None, "auc_return": None}

    steps_to_thresh: int | None = None
    steps = []
    succs = []
    rets = []
    for row in eval_history:
        st = int(row.get("budget_total_steps", row.get("rl_steps", 0)))
        sc = float(row.get("success_landed", 0.0))
        rt = float(row.get("return_original", 0.0))
        steps.append(st)
        succs.append(sc)
        rets.append(rt)
        if steps_to_thresh is None and sc >= target_success:
            steps_to_thresh = st

    if len(steps) >= 2 and steps[-1] > steps[0]:
        span = float(steps[-1] - steps[0])
        _trapz = getattr(np, "trapezoid", None) or np.trapz
        auc_succ = float(_trapz(succs, steps) / span)
        auc_ret = float(_trapz(rets, steps) / span)
    else:
        auc_succ = float(np.mean(succs))
        auc_ret = float(np.mean(rets))

    return {
        "steps_to_threshold": steps_to_thresh,
        "auc_success": auc_succ,
        "auc_return": auc_ret,
    }


def render_global_graph_png(
    adj_learned: np.ndarray,
    adj_ref: np.ndarray,
    feature_names: list[str],
    ref_metrics: dict[str, Any],
    stab_metrics: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Render Panel 3 global causal graph comparison PNG (learned vs simulator ref)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    for ax, mat, title in [
        (axes[0], np.asarray(adj_learned), f"Learned Global DBN ({int(np.sum(adj_learned))} edges)"),
        (axes[1], np.asarray(adj_ref), f"Simulator Ref Graph ({int(np.sum(adj_ref))} edges)"),
    ]:
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(feature_names)))
        ax.set_yticks(range(len(feature_names)))
        ax.set_xticklabels(feature_names, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(feature_names, fontsize=8)
        ax.set_xlabel("Effect (t+1)")
        ax.set_ylabel("Cause (t)")
        ax.set_title(title)

    jacc = stab_metrics.get("mean_jaccard", float("nan"))
    fig.suptitle(
        f"Global Causal Graph | SHD(incl)={ref_metrics.get('shd_incl_self')} | "
        f"Prec={ref_metrics.get('precision_incl_self', 0):.2f} | "
        f"Rec={ref_metrics.get('recall_incl_self', 0):.2f} | "
        f"Boot Jaccard={jacc:.3f}",
        fontsize=11,
    )
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p


def render_local_tau_png(
    causal_model: Any,
    novelty: Any,
    ref_states: np.ndarray,
    out_path: str | Path,
    title: str = "Local Causal Action Effect (tau_tilde) over (theta, omega)",
) -> Path:
    """Render Panel 3 local tau_tilde(theta, omega) policy-preference landscape PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    median_state = np.median(np.asarray(ref_states, dtype=np.float32), axis=0)
    thetas = np.linspace(-0.6, 0.6, 49, dtype=np.float32)
    omegas = np.linspace(-1.5, 1.5, 49, dtype=np.float32)
    tt, oo = np.meshgrid(thetas, omegas)

    grid = np.tile(median_state, (tt.size, 1))
    grid[:, 4] = tt.ravel()
    grid[:, 5] = oo.ravel()

    preds = causal_model.predict(grid)
    tau_tilde = preds["tau_tilde"]
    mask = novelty.is_in_support(grid)

    best_act = np.argmax(tau_tilde, axis=1).reshape(tt.shape)
    diff_lr = (tau_tilde[:, 1] - tau_tilde[:, 3]).reshape(tt.shape)
    mask_2d = mask.reshape(tt.shape)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)

    im0 = axes[0].contourf(tt, oo, diff_lr, levels=21, cmap="RdBu_r")
    axes[0].contour(tt, oo, mask_2d.astype(float), levels=[0.5], colors="black", linewidths=1.2, linestyles="--")
    fig.colorbar(im0, ax=axes[0], label="tau_tilde(left) - tau_tilde(right)")
    axes[0].set_xlabel("Angle theta (rad)")
    axes[0].set_ylabel("Angular velocity omega (rad/s)")
    axes[0].set_title("Left vs Right Engine Causal Advantage")

    im1 = axes[1].pcolormesh(tt, oo, best_act, shading="auto", cmap="viridis", vmin=0, vmax=3)
    axes[1].contour(tt, oo, mask_2d.astype(float), levels=[0.5], colors="white", linewidths=1.2, linestyles="--")
    cbar = fig.colorbar(im1, ax=axes[1], ticks=[0, 1, 2, 3])
    cbar.ax.set_yticklabels(["0: noop", "1: left", "2: main", "3: right"])
    axes[1].set_xlabel("Angle theta (rad)")
    axes[1].set_ylabel("Angular velocity omega (rad/s)")
    axes[1].set_title("Argmax Action under tau_tilde (dashed=support)")

    fig.suptitle(title, fontsize=11)
    fig.savefig(p, dpi=140)
    plt.close(fig)
    return p

