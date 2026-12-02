"""Modal Stage S6 Pilot & Gate G5 runner on tune-seeds [100, 101].

1. Ensures seed-isolated S5 causal artifacts exist on /vol/s5/ for tune seeds [100, 101]
   (reuses seed=100; generates seed=101 D + nthread=1 BART dtheta + Novelty + Weighted kNN if missing).
2. Runs parallel 500k-budget E1 (Env-T-sparse) pilot across tune seeds [100, 101]:
   - C1 (full fine-tune control)
   - C4 across shaping_lambda in {0.05, 0.1, 0.25}
   - C8 (C4 + aux_loss beta=0.05, alpha_kl=0.1)
3. Evaluates Gate G5 (clean execution + median(|shaping|) <= 0.3), logs to W&B,
   and emits runs/gates/g5.json + runs/s6_g5_pilot.json.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal
import numpy as np
import yaml

from gates.g5 import evaluate_g5, write_g5_json
from modal_app.images import get_volume, get_wandb_secret, r_image, rl_image

app = modal.App("causalxrl-s6-g5-pilot")
vol = get_volume()
wandb_secret = get_wandb_secret()


def _load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@app.function(image=rl_image, cpu=2, memory=2048, timeout=300, volumes={"/vol": vol})
def check_s5_seed_artifacts_remote(seed: int) -> dict[str, Any]:
    vol.reload()
    d_ok = Path(f"/vol/s5/D_seed{seed}_r0.npz").exists()
    tau_ok = Path(f"/vol/s5/bart_tau_50k_seed{seed}_r0.npz").exists()
    nov_ok = Path(f"/vol/s5/novelty_seed{seed}_r0.npz").exists()
    knn_ok = Path(f"/vol/s5/knn_seed{seed}_r0.npz").exists()
    return {
        "seed": seed,
        "d_ok": d_ok,
        "tau_ok": tau_ok,
        "nov_ok": nov_ok,
        "knn_ok": knn_ok,
        "all_ok": bool(d_ok and tau_ok and nov_ok and knn_ok),
    }


@app.function(image=rl_image, cpu=4, memory=4096, timeout=900, volumes={"/vol": vol})
def collect_d_seed_remote(seed: int, env_t_cfg: dict[str, Any], n_steps: int = 100_000) -> str:
    import torch
    from causal.replay import collect_dataset
    from rl.ppo import ActorCritic, BudgetCounter

    vol.reload()
    out_path = Path(f"/vol/s5/D_seed{seed}_r0.npz")
    if out_path.exists():
        return str(out_path)

    ckpt = Path(f"/vol/s2/pi0_seed{seed}/model.pt")
    agent = ActorCritic()
    agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    agent.eval()

    budget = BudgetCounter(max_budget=n_steps)
    res = collect_dataset(
        agent=agent,
        n_steps=n_steps,
        seed=seed,
        env_mode="env_t_dense",
        env_t_cfg=env_t_cfg,
        eps_b=0.3,
        budget=budget,
        out_npz=out_path,
    )
    vol.commit()
    print(
        f"[S6-prep] Collected {res['states_t'].shape[0]} steps for seed={seed}, "
        f"min_b={float(np.min(res['b_probs'])):.4f}"
    )
    return str(out_path)


@app.function(image=r_image, cpu=4, memory=16384, timeout=3600, volumes={"/vol": vol})
def fit_bart_dtheta_seed_remote(d_npz_path: str, seed: int, m_sample: int = 50_000) -> str:
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri

    from causal.bart_r import fit_bart_delta_model
    from causal.tau import estimate_tau_from_bart

    numpy2ri.activate()
    vol.reload()
    out_tau = Path(f"/vol/s5/bart_tau_50k_seed{seed}_r0.npz")
    if out_tau.exists():
        return str(out_tau)

    d = np.load(d_npz_path)
    states_t = d["states_t"]
    actions = d["actions"]
    states_tp1 = d["states_tp1"]
    dtheta = (states_tp1[:, 4] - states_t[:, 4]).astype(np.float64)

    rng = np.random.default_rng(seed)
    sample_idx = np.sort(rng.choice(len(states_t), size=min(m_sample, len(states_t)), replace=False))
    sampled_states = states_t[sample_idx]

    model_dtheta = fit_bart_delta_model(
        states_t=states_t,
        actions_t=actions,
        target_y=dtheta,
        target_name="dtheta",
        feature_cols=list(range(12)),
        ntree=200,
        ndpost=500,
        nskip=200,
        nthread=1,
        test_size=0.2,
        seed=99,
    )
    tau_50k = estimate_tau_from_bart(model_dtheta, sampled_states, gamma=1.0, chunk_states=5_000)
    ro.r("gc(verbose=FALSE)")

    out_tau.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_tau,
        sample_indices=sample_idx,
        sampled_states=sampled_states.astype(np.float32),
        tau_mean=tau_50k["tau_mean"],
        tau_std=tau_50k["tau_std"],
        tau_tilde=tau_50k["tau_tilde"],
    )
    vol.commit()
    return str(out_tau)


@app.function(image=rl_image, cpu=4, memory=4096, timeout=600, volumes={"/vol": vol})
def fit_novelty_and_knn_seed_remote(d_npz_path: str, tau_npz_path: str, seed: int) -> dict[str, str]:
    from causal.novelty import NoveltyDetector
    from surrogate.knn import fit_knn_surrogate

    vol.reload()
    nov_path = Path(f"/vol/s5/novelty_seed{seed}_r0.npz")
    knn_path = Path(f"/vol/s5/knn_seed{seed}_r0.npz")

    d = np.load(d_npz_path)
    tau_d = np.load(tau_npz_path)

    nov = NoveltyDetector(k=10, percentile=95.0).fit(d["states_t"])
    nov.save(nov_path)

    sampled_states = tau_d["sampled_states"]
    in_sup = nov.is_in_support(sampled_states)
    knn_out = fit_knn_surrogate(
        states=sampled_states,
        tau_mean=tau_d["tau_mean"],
        tau_std=tau_d["tau_std"],
        in_support_mask=in_sup,
        gamma=1.0,
        k=10,
        eps=1e-4,
        seed=seed,
    )
    knn_out["knn"].save(knn_path)
    vol.commit()
    return {"novelty_path": str(nov_path), "knn_path": str(knn_path)}


@app.function(
    image=rl_image,
    cpu=4,
    memory=8192,
    timeout=3600,
    retries=1,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def run_pilot_arm_remote(
    config_name: str,
    seed: int,
    shaping_lambda: float | None,
    budget_total: int = 500_000,
) -> dict[str, Any]:
    import os
    import wandb
    from rl.run import load_experiment_config, run_experiment

    vol.reload()
    cfg_path = f"configs/{config_name.lower()}.yaml"
    cfg = load_experiment_config(
        cfg_path,
        regime="E1",
        budget_override=budget_total,
        shaping_lambda_override=shaping_lambda,
        eval_every_override=50_000,
        eval_episodes_override=50,
        final_eval_episodes_override=200,
    )
    pi0_ckpt = f"/vol/s2/pi0_seed{seed}/model.pt"
    round_arts = None
    if bool(cfg.get("is_causal", False)):
        round_arts = {
            0: {
                "novelty": f"/vol/s5/novelty_seed{seed}_r0.npz",
                "knn_path": f"/vol/s5/knn_seed{seed}_r0.npz",
            }
        }

    lam_tag = f"-lam{shaping_lambda}" if shaping_lambda is not None else ""
    mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
    run = wandb.init(
        project="causalxrl-lunarlander",
        name=f"s6-g5-{config_name.lower()}{lam_tag}-seed{seed}",
        tags=["s6", "g5-pilot", config_name.upper(), f"seed{seed}"],
        mode=mode,
        config={"config": config_name, "seed": seed, "shaping_lambda": shaping_lambda, "budget": budget_total},
        reinit=True,
    )

    out_dir = f"/vol/s6/g5_pilot/{config_name.lower()}{lam_tag}_seed{seed}"
    res = run_experiment(
        cfg=cfg,
        seed=seed,
        pi0_ckpt=pi0_ckpt,
        round_artifacts=round_arts,
        out_dir=out_dir,
        wandb_run=run,
    )
    summary = res["summary"]
    wandb.log(
        {
            "final_env_t/success_landed": summary["final_eval_env_t"]["success_landed_rate"],
            "final_env_t/return_original": summary["final_eval_env_t"]["mean_return_original"],
            "final_env_n/return_original": summary["final_eval_env_n"]["mean_return_original"],
            "final_env_n/success_landed": summary["final_eval_env_n"]["success_landed_rate"],
        },
        step=summary["budget"]["total_steps"],
    )
    run.finish()
    vol.commit()
    return {
        "config_name": config_name,
        "shaping_lambda": shaping_lambda,
        "seed": seed,
        "summary": summary,
    }


@app.function(image=rl_image, cpu=2, memory=2048, timeout=300, volumes={"/vol": vol})
def save_g5_pilot_volume_remote(payload: dict[str, Any]) -> str:
    vol.reload()
    out = Path("/vol/s6/g5_pilot_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    vol.commit()
    return str(out)


@app.local_entrypoint()
def main(budget_total: int = 500_000) -> None:
    env_t_cfg = _load_yaml("configs/env_t.yaml")
    tune_seeds = [100, 101]

    print("[S6-G5] 1. Checking/preparing S5 causal artifacts on /vol/s5/ for tune seeds [100, 101]...")
    for s in tune_seeds:
        st = check_s5_seed_artifacts_remote.remote(s)
        if st["all_ok"]:
            print(f"[S6-G5]    Seed {s}: reusing existing /vol/s5/ D, BART tau, Novelty, Weighted kNN.")
        else:
            print(f"[S6-G5]    Seed {s}: generating missing causal artifacts ({st})...")
            d_path = collect_d_seed_remote.remote(s, env_t_cfg, 100_000)
            tau_path = fit_bart_dtheta_seed_remote.remote(d_path, s, 50_000)
            fit_novelty_and_knn_seed_remote.remote(d_path, tau_path, s)

    # 2. Launch parallel pilot arms on tune seeds [100, 101]:
    #    C1 + C4(lam in {0.05, 0.1, 0.25}) + C8(lam=0.1, beta=0.05) = 10 runs in parallel
    arms = [
        ("c1", 100, None, budget_total),
        ("c1", 101, None, budget_total),
        ("c4", 100, 0.05, budget_total),
        ("c4", 101, 0.05, budget_total),
        ("c4", 100, 0.10, budget_total),
        ("c4", 101, 0.10, budget_total),
        ("c4", 100, 0.25, budget_total),
        ("c4", 101, 0.25, budget_total),
        ("c8", 100, 0.10, budget_total),
        ("c8", 101, 0.10, budget_total),
    ]
    print(f"[S6-G5] 2. Launching {len(arms)} parallel pilot runs (budget={budget_total}) via .starmap()...")
    results = list(run_pilot_arm_remote.starmap(arms))

    c1_runs = [r["summary"] for r in results if r["config_name"] == "c1"]
    c8_runs = [r["summary"] for r in results if r["config_name"] == "c8"]

    # Group C4 runs by lambda and compute lambda sweep table
    lam_sweep = []
    c4_by_lam: dict[float, list[dict[str, Any]]] = {}
    for lam in [0.05, 0.10, 0.25]:
        runs_l = [r["summary"] for r in results if r["config_name"] == "c4" and abs((r["shaping_lambda"] or 0.0) - lam) < 1e-6]
        c4_by_lam[lam] = runs_l
        med_shaping = [float(x["shaping_overall"]["median_abs_shaping"]) for x in runs_l]
        succ_t = [float(x["final_eval_env_t"]["success_landed_rate"]) for x in runs_l]
        ret_t = [float(x["final_eval_env_t"]["mean_return_original"]) for x in runs_l]
        ret_n = [float(x["final_eval_env_n"]["mean_return_original"]) for x in runs_l]
        lam_sweep.append(
            {
                "lambda": lam,
                "mean_env_t_success": float(np.mean(succ_t)),
                "env_t_success_per_seed": succ_t,
                "mean_env_t_return": float(np.mean(ret_t)),
                "mean_env_n_return": float(np.mean(ret_n)),
                "max_median_abs_shaping": float(max(med_shaping)),
                "median_abs_shaping_per_seed": med_shaping,
                "satisfies_shaping_cap": bool(max(med_shaping) <= 0.3),
            }
        )

    valid_lams = [row for row in lam_sweep if row["satisfies_shaping_cap"]]
    best_row = (
        max(valid_lams, key=lambda r: (r["mean_env_t_success"], r["mean_env_n_return"]))
        if valid_lams
        else min(lam_sweep, key=lambda r: r["max_median_abs_shaping"])
    )
    rec_lam = float(best_row["lambda"])

    g5 = evaluate_g5(
        c1_runs=c1_runs,
        c4_runs=c4_by_lam[rec_lam],
        lambda_sweep=lam_sweep,
        recommended_lambda=rec_lam,
    )
    # Include C8 auxiliary loss summary in pilot output
    c8_summary = {
        "mean_env_t_success": float(np.mean([x["final_eval_env_t"]["success_landed_rate"] for x in c8_runs])),
        "env_t_success_per_seed": [float(x["final_eval_env_t"]["success_landed_rate"]) for x in c8_runs],
        "mean_env_n_return": float(np.mean([x["final_eval_env_n"]["mean_return_original"] for x in c8_runs])),
        "max_median_abs_shaping": float(max(x["shaping_overall"]["median_abs_shaping"] for x in c8_runs)),
    }

    write_g5_json(g5, "runs/gates/g5.json")
    full_payload = {
        "budget_total": budget_total,
        "gate_g5": g5,
        "c8_pilot": c8_summary,
        "arms": results,
    }
    Path("runs/s6_g5_pilot.json").write_text(json.dumps(full_payload, indent=2), encoding="utf-8")
    save_g5_pilot_volume_remote.remote(full_payload)

    print("[S6-G5] Gate G5:", json.dumps(g5, indent=2))
    print("[S6-G5] C8 pilot:", json.dumps(c8_summary, indent=2))

