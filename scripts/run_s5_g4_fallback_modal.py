"""Stage S5 Gate G4 Fallback Benchmark on Modal (Branch A: Improved Surrogate vs Branch B: Weighted kNN).

Reuses existing /vol/s5/bart_tau_50k_seed100_r0.npz and /vol/s5/novelty_seed100_r0.npz (zero BART re-fit).
Outputs:
  - /vol/s5/surrogate_improved_seed100_r0.pt
  - /vol/s5/knn_seed100_r0.npz
  - /vol/s5/g4_active_model.json
  - runs/s5_g4_comparison.json
  - runs/gates/g4.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import modal
import numpy as np
import yaml

from gates.g4 import evaluate_g4
from modal_app.images import get_volume, get_wandb_secret, rl_image

app = modal.App("causalxrl-s5-g4-fallback")
vol = get_volume()
wandb_secret = get_wandb_secret()


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@app.function(
    image=rl_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def run_g4_fallback_benchmark_remote(
    d_npz_path: str,
    tau_npz_path: str,
    nov_npz_path: str,
    env_t_cfg: dict[str, Any],
    seed: int = 100,
) -> dict[str, Any]:
    import os

    import torch
    import wandb

    from causal.novelty import NoveltyDetector
    from envs.lunar_env import make_lunar_env
    from rl.ppo import ActorCritic
    from surrogate.ensemble import train_surrogate_ensemble
    from surrogate.knn import fit_knn_surrogate
    from surrogate.report import evaluate_surrogate_report

    torch.set_num_threads(4)
    vol.reload()

    tau_d = np.load(tau_npz_path)
    nov = NoveltyDetector.load(nov_npz_path)

    sampled_states = tau_d["sampled_states"]
    tau_mean = tau_d["tau_mean"]
    tau_std = tau_d["tau_std"]
    in_support_50k = nov.is_in_support(sampled_states)

    # Diagnostic summary of BART 50k target distribution
    target_stats = {}
    for j, name in enumerate(["left", "main", "right"], start=1):
        col = tau_mean[:, j]
        target_stats[name] = {
            "mean": float(np.mean(col)),
            "std": float(np.std(col)),
            "q01": float(np.quantile(col, 0.01)),
            "q99": float(np.quantile(col, 0.99)),
            "mean_tau_std": float(np.mean(tau_std[:, j])),
        }

    # On-policy support check (2000 steps of pi0 on Env-T)
    ckpt = Path(f"/vol/s2/pi0_seed{seed}/model.pt")
    agent = ActorCritic()
    agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    agent.eval()
    env = make_lunar_env("env_t_dense", env_t_cfg=env_t_cfg)
    on_policy_obs = []
    obs, _ = env.reset(seed=60_000)
    for step_i in range(2000):
        on_policy_obs.append(obs)
        act = agent.act_deterministic(obs)
        obs, _, term, trunc, _ = env.step(act)
        if term or trunc:
            obs, _ = env.reset(seed=60_000 + step_i + 1)
    env.close()
    on_policy_states = np.asarray(on_policy_obs, dtype=np.float32)
    on_policy_non_masked = float(np.mean(nov.is_in_support(on_policy_states)))

    def _benchmark_speed(model_obj: Any, val_states: np.ndarray) -> dict[str, float]:
        # Warmup
        _ = model_obj.predict(val_states[:256])
        batch_2048 = val_states[:2048]
        t_batches = []
        for _ in range(30):
            t0 = time.perf_counter()
            _ = model_obj.predict(batch_2048)
            t_batches.append((time.perf_counter() - t0) * 1000.0)

        t_singles = []
        for i in range(100):
            one = val_states[i : i + 1]
            t0 = time.perf_counter()
            _ = model_obj.predict(one)
            t_singles.append((time.perf_counter() - t0) * 1000.0)

        med_batch_ms = float(np.median(t_batches))
        med_single_ms = float(np.median(t_singles))
        # PPO calls surrogate once per 2048-step rollout => ~489 batches per 1M RL steps
        proj_1m_batch_sec = float(med_batch_ms * (1_000_000.0 / 2048.0) / 1000.0)
        return {
            "batch_2048_median_ms": round(med_batch_ms, 3),
            "single_step_median_ms": round(med_single_ms, 3),
            "projected_1m_steps_batch_sec": round(proj_1m_batch_sec, 2),
        }

    # --- Branch A: Improved SurrogateEnsemble (512x3 GELU+LN, separate heads, 180 epochs, CosineLR) ---
    t_a0 = time.perf_counter()
    ens_out = train_surrogate_ensemble(
        states=sampled_states,
        tau_mean=tau_mean,
        tau_std=tau_std,
        in_support_mask=in_support_50k,
        gamma=1.0,
        n_models=3,
        epochs=180,
        batch_size=512,
        lr=2e-3,
        seed=seed,
        hidden_dim=512,
        n_hidden=3,
        act="gelu",
        use_layernorm=True,
        separate_heads=True,
        use_cosine=True,
        lsd_weight=0.02,
        weight_decay=1e-5,
        use_bootstrap=False,
    )
    train_sec_a = round(time.perf_counter() - t_a0, 2)
    ens = ens_out["ensemble"]
    val_idx = ens_out["val_indices"]
    ens_path = Path(f"/vol/s5/surrogate_improved_seed{seed}_r0.pt")
    ens.save(ens_path)

    val_states = sampled_states[val_idx]
    val_tau_mean = tau_mean[val_idx]
    val_tau_std = tau_std[val_idx]
    val_sup = nov.is_in_support(val_states)

    rep_a = evaluate_surrogate_report(
        ensemble=ens,
        novelty=nov,
        val_states=val_states,
        bart_tau_mean=val_tau_mean,
        bart_tau_std=val_tau_std,
        gamma=1.0,
    )
    rep_a["on_policy_non_masked_fraction"] = on_policy_non_masked
    rep_a["train_time_sec"] = train_sec_a
    rep_a["speed"] = _benchmark_speed(ens, val_states)
    rep_a_sup = evaluate_surrogate_report(
        ensemble=ens,
        novelty=nov,
        val_states=val_states[val_sup],
        bart_tau_mean=val_tau_mean[val_sup],
        bart_tau_std=val_tau_std[val_sup],
        gamma=1.0,
    )
    rep_a["in_support_only"] = {
        "r2_tau_mean": rep_a_sup["r2_tau_mean"],
        "top_action_agreement_lcb": rep_a_sup["top_action_agreement_lcb"],
    }

    # --- Branch B: Weighted kNN Lookup (k=10, inverse-distance weights over standardized train states) ---
    t_b0 = time.perf_counter()
    knn_out = fit_knn_surrogate(
        states=sampled_states,
        tau_mean=tau_mean,
        tau_std=tau_std,
        in_support_mask=in_support_50k,
        gamma=1.0,
        k=10,
        eps=1e-4,
        seed=seed,
    )
    fit_sec_b = round(time.perf_counter() - t_b0, 3)
    knn = knn_out["knn"]
    knn_path = Path(f"/vol/s5/knn_seed{seed}_r0.npz")
    knn.save(knn_path)

    rep_b = evaluate_surrogate_report(
        ensemble=knn,
        novelty=nov,
        val_states=val_states,
        bart_tau_mean=val_tau_mean,
        bart_tau_std=val_tau_std,
        gamma=1.0,
    )
    rep_b["on_policy_non_masked_fraction"] = on_policy_non_masked
    rep_b["train_time_sec"] = fit_sec_b
    rep_b["speed"] = _benchmark_speed(knn, val_states)
    rep_b_sup = evaluate_surrogate_report(
        ensemble=knn,
        novelty=nov,
        val_states=val_states[val_sup],
        bart_tau_mean=val_tau_mean[val_sup],
        bart_tau_std=val_tau_std[val_sup],
        gamma=1.0,
    )
    rep_b["in_support_only"] = {
        "r2_tau_mean": rep_b_sup["r2_tau_mean"],
        "top_action_agreement_lcb": rep_b_sup["top_action_agreement_lcb"],
    }

    # Evaluate Gate G4 on both branches
    g4_a = evaluate_g4(rep_a)
    g4_b = evaluate_g4(rep_b)

    # Select best branch (prioritize passing G4, then higher R^2 + top_action_agreement)
    score_a = (10.0 if g4_a["passed"] else 0.0) + rep_a["r2_tau_mean"] + rep_a["top_action_agreement_lcb"]
    score_b = (10.0 if g4_b["passed"] else 0.0) + rep_b["r2_tau_mean"] + rep_b["top_action_agreement_lcb"]
    if score_b > score_a:
        selected_name = "branch_b_weighted_knn"
        selected_path = str(knn_path)
        selected_rep = rep_b
    else:
        selected_name = "branch_a_improved_surrogate"
        selected_path = str(ens_path)
        selected_rep = rep_a

    active_meta = {
        "selected_branch": selected_name,
        "artifact_path": selected_path,
        "novelty_path": nov_npz_path,
        "passed_g4": bool(g4_a["passed"] or g4_b["passed"]),
    }
    Path("/vol/s5/g4_active_model.json").write_text(json.dumps(active_meta, indent=2), encoding="utf-8")
    vol.commit()

    # Log to W&B
    mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
    run = wandb.init(
        project="causalxrl-lunarlander",
        name=f"s5-g4-fallback-seed{seed}-r0",
        tags=["s5", "g4-fallback", "surrogate-vs-knn"],
        mode=mode,
        config={"seed": seed, "selected_branch": selected_name},
        reinit=True,
    )
    wandb.log(
        {
            "branch_a/r2_tau_mean": rep_a["r2_tau_mean"],
            "branch_a/top_action_agreement_lcb": rep_a["top_action_agreement_lcb"],
            "branch_a/calibration_coverage_95": rep_a["calibration_coverage_95"],
            "branch_a/batch_2048_ms": rep_a["speed"]["batch_2048_median_ms"],
            "branch_b/r2_tau_mean": rep_b["r2_tau_mean"],
            "branch_b/top_action_agreement_lcb": rep_b["top_action_agreement_lcb"],
            "branch_b/calibration_coverage_95": rep_b["calibration_coverage_95"],
            "branch_b/batch_2048_ms": rep_b["speed"]["batch_2048_median_ms"],
        }
    )
    run.finish()

    return {
        "target_stats": target_stats,
        "branch_a_improved_surrogate": rep_a,
        "branch_b_weighted_knn": rep_b,
        "selected_branch": selected_name,
        "selected_artifact_path": selected_path,
        "selected_report": selected_rep,
    }


@app.local_entrypoint()
def main(seed: int = 100) -> None:
    env_t_cfg = _load_yaml("configs/env_t.yaml")
    print("[S5-G4] Running Branch A (Improved Surrogate) vs Branch B (Weighted kNN) on Modal...")
    res = run_g4_fallback_benchmark_remote.remote(
        d_npz_path=f"/vol/s5/D_seed{seed}_r0.npz",
        tau_npz_path=f"/vol/s5/bart_tau_50k_seed{seed}_r0.npz",
        nov_npz_path=f"/vol/s5/novelty_seed{seed}_r0.npz",
        env_t_cfg=env_t_cfg,
        seed=seed,
    )

    g4_a = evaluate_g4(res["branch_a_improved_surrogate"])
    g4_b = evaluate_g4(res["branch_b_weighted_knn"])
    g4_selected = evaluate_g4(res["selected_report"])

    runs_dir = Path("runs")
    gates_dir = runs_dir / "gates"
    gates_dir.mkdir(parents=True, exist_ok=True)
    (gates_dir / "g4.json").write_text(json.dumps(g4_selected, indent=2), encoding="utf-8")

    comp = {
        "selected_branch": res["selected_branch"],
        "selected_artifact_path": res["selected_artifact_path"],
        "target_stats": res["target_stats"],
        "branch_a_gate": g4_a,
        "branch_b_gate": g4_b,
        "branch_a_full": res["branch_a_improved_surrogate"],
        "branch_b_full": res["branch_b_weighted_knn"],
    }
    (runs_dir / "s5_g4_comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

    print("[S5-G4] Branch A (Improved Surrogate):", json.dumps(g4_a, indent=2))
    print("[S5-G4] Branch B (Weighted kNN):", json.dumps(g4_b, indent=2))
    print("[S5-G4] Selected:", res["selected_branch"], "->", res["selected_artifact_path"])
