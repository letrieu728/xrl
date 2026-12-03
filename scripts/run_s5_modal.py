"""Modal Stage S5 runner: 100k collect_D, nthread=1 BART tau, novelty, surrogate, Global Graph, Gates G2b/G-stab/G4."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal
import numpy as np

from gates.g2b import evaluate_g2b
from gates.g4 import evaluate_g4
from gates.gstab import evaluate_gstab, graph_vs_reference_metrics
from modal_app.images import get_volume, get_wandb_secret, r_image, rl_image

app = modal.App("causalxrl-s5-bart-surrogate")
vol = get_volume()
wandb_secret = get_wandb_secret()


@app.function(
    image=rl_image,
    cpu=4,
    memory=4096,
    timeout=900,
    volumes={"/vol": vol},
)
def collect_d_100k_remote(
    seed: int, env_t_cfg: dict[str, Any], n_steps: int = 100_000
) -> dict[str, Any]:
    """Collect 100k transitions on Env-T with b(a|s) = 0.7*pi0(a|s) + 0.075."""
    import torch

    from causal.replay import collect_dataset
    from rl.ppo import ActorCritic, BudgetCounter

    vol.reload()
    out_npz = Path(f"/vol/s5/D_seed{seed}_r0.npz")
    ckpt = Path(f"/vol/s2/pi0_seed{seed}/model.pt")
    agent = ActorCritic()
    agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    agent.eval()

    budget = BudgetCounter(max_budget=n_steps)
    d = collect_dataset(
        agent=agent,
        n_steps=n_steps,
        seed=seed,
        env_mode="env_t_dense",
        env_t_cfg=env_t_cfg,
        eps_b=0.3,
        budget=budget,
        out_npz=out_npz,
    )
    vol.commit()
    return {
        "npz_path": str(out_npz),
        "n_steps": int(d["states_t"].shape[0]),
        "n_episodes": int(d["ep_seeds"].shape[0]),
        "min_b_prob": float(np.min(d["b_probs"])),
        "budget": budget.to_dict(),
    }


@app.function(
    image=r_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    retries=1,
    volumes={"/vol": vol},
)
def fit_bart_tau_remote(
    d_npz_path: str,
    sim_npz_path: str,
    seed: int = 100,
    m_sample: int = 50_000,
) -> dict[str, Any]:
    """Fit production BART models (nthread=1!) for dtheta & domega and estimate tau on 50k + 300 sim states."""
    import time

    import rpy2.robjects as ro
    import rpy2.robjects.numpy2ri as numpy2ri

    from causal.bart_r import fit_bart_delta_model
    from causal.tau import estimate_tau_from_bart

    numpy2ri.activate()
    vol.reload()

    d = np.load(d_npz_path)
    sim = np.load(sim_npz_path)

    states_t = d["states_t"]
    actions = d["actions"]
    states_tp1 = d["states_tp1"]
    ep_ids = d["episode_ids"]

    # Keep only valid intra-episode transitions for delta targets
    same_ep = ep_ids[:-1] == ep_ids[1:]
    # Note: states_tp1[i] is already the true next state from step i in collect_dataset!
    dtheta = (states_tp1[:, 4] - states_t[:, 4]).astype(np.float64)
    domega = (states_tp1[:, 5] - states_t[:, 5]).astype(np.float64)

    # 1. Production dtheta BART (nthread=1 for exact reproducibility)
    t0 = time.perf_counter()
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
    t_fit_dtheta = time.perf_counter() - t0

    # Sample M=50k states from D
    rng = np.random.default_rng(seed)
    sample_idx = np.sort(rng.choice(len(states_t), size=min(m_sample, len(states_t)), replace=False))
    sampled_states = states_t[sample_idx]

    t1 = time.perf_counter()
    tau_50k = estimate_tau_from_bart(model_dtheta, sampled_states, gamma=1.0, chunk_states=5_000)
    tau_on_sim = estimate_tau_from_bart(model_dtheta, sim["states"], gamma=1.0, chunk_states=300)
    t_pred_dtheta = time.perf_counter() - t1

    dtheta_metrics = dict(model_dtheta.fit_metrics)
    scaler_info = {
        "mean": model_dtheta.scaler.mean_.tolist(),
        "scale": model_dtheta.scaler.scale_.tolist(),
        "scale_col_positions": model_dtheta.scale_col_positions,
    }
    del model_dtheta
    ro.r("gc(verbose=FALSE)")

    # 2. Production domega BART (nthread=1)
    t2 = time.perf_counter()
    model_domega = fit_bart_delta_model(
        states_t=states_t,
        actions_t=actions,
        target_y=domega,
        target_name="domega",
        feature_cols=list(range(12)),
        ntree=200,
        ndpost=500,
        nskip=200,
        nthread=1,
        test_size=0.2,
        seed=100,
    )
    t_fit_domega = time.perf_counter() - t2
    domega_metrics = dict(model_domega.fit_metrics)
    del model_domega
    ro.r("gc(verbose=FALSE)")

    # 3. C5 unadjusted BART on (theta, one-hot(a)) only (nthread=1)
    model_c5 = fit_bart_delta_model(
        states_t=states_t,
        actions_t=actions,
        target_y=dtheta,
        target_name="dtheta_c5_unadjusted",
        feature_cols=[4, 8, 9, 10, 11],
        ntree=200,
        ndpost=500,
        nskip=200,
        nthread=1,
        test_size=0.2,
        seed=101,
    )
    tau_c5_50k = estimate_tau_from_bart(model_c5, sampled_states, gamma=1.0, chunk_states=5_000)
    tau_c5_sim = estimate_tau_from_bart(model_c5, sim["states"], gamma=1.0, chunk_states=300)
    c5_metrics = dict(model_c5.fit_metrics)
    del model_c5
    ro.r("gc(verbose=FALSE)")

    out_tau_npz = Path(f"/vol/s5/bart_tau_50k_seed{seed}_r0.npz")
    out_tau_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_tau_npz,
        sample_indices=sample_idx,
        sampled_states=sampled_states.astype(np.float32),
        tau_mean=tau_50k["tau_mean"],
        tau_std=tau_50k["tau_std"],
        tau_tilde=tau_50k["tau_tilde"],
        tau_mean_on_sim=tau_on_sim["tau_mean"],
        tau_std_on_sim=tau_on_sim["tau_std"],
        tau_c5_mean=tau_c5_50k["tau_mean"],
        tau_c5_std=tau_c5_50k["tau_std"],
        tau_c5_tilde=tau_c5_50k["tau_tilde"],
        tau_c5_on_sim=tau_c5_sim["tau_mean"],
    )
    Path(f"/vol/s5/bart_scaler_seed{seed}_r0.json").write_text(
        json.dumps(scaler_info, indent=2), encoding="utf-8"
    )
    vol.commit()

    return {
        "tau_npz_path": str(out_tau_npz),
        "n_same_ep_unused": int(np.sum(~same_ep)),
        "dtheta_metrics": dtheta_metrics,
        "domega_metrics": domega_metrics,
        "c5_metrics": c5_metrics,
        "elapsed_fit_dtheta_sec": round(t_fit_dtheta, 2),
        "elapsed_pred_dtheta_sec": round(t_pred_dtheta, 2),
        "elapsed_fit_domega_sec": round(t_fit_domega, 2),
        "tau_mean_on_sim": tau_on_sim["tau_mean"].tolist(),
        "sim_tau": sim["tau_sim"].tolist(),
        "tau_c5_on_sim": tau_c5_sim["tau_mean"].tolist(),
    }


@app.function(
    image=rl_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def fit_novelty_and_surrogate_remote(
    d_npz_path: str,
    tau_npz_path: str,
    sim_npz_path: str,
    env_t_cfg: dict[str, Any],
    seed: int = 100,
) -> dict[str, Any]:
    """Fit kNN novelty detector (k=10, 95th pct), 3-MLP SurrogateEnsemble, and C5b MLP forward."""
    import os

    import torch
    import wandb

    from causal.novelty import NoveltyDetector
    from causal.tau import estimate_tau_from_mlp_forward, fit_mlp_forward_model
    from envs.lunar_env import make_lunar_env
    from rl.ppo import ActorCritic
    from surrogate.ensemble import train_surrogate_ensemble
    from surrogate.report import evaluate_surrogate_report

    vol.reload()
    d = np.load(d_npz_path)
    tau_d = np.load(tau_npz_path)
    sim = np.load(sim_npz_path)

    # 1. Fit kNN NoveltyDetector on all 100k states of D
    nov = NoveltyDetector(k=10, percentile=95.0).fit(d["states_t"])
    nov_path = Path(f"/vol/s5/novelty_seed{seed}_r0.npz")
    nov.save(nov_path)

    sampled_states = tau_d["sampled_states"]
    in_support_50k = nov.is_in_support(sampled_states)

    # 2. Train 3-MLP SurrogateEnsemble
    ens_out = train_surrogate_ensemble(
        states=sampled_states,
        tau_mean=tau_d["tau_mean"],
        tau_std=tau_d["tau_std"],
        in_support_mask=in_support_50k,
        gamma=1.0,
        n_models=3,
        epochs=40,
        batch_size=512,
        lr=1e-3,
        seed=seed,
    )
    ens = ens_out["ensemble"]
    val_idx = ens_out["val_indices"]
    ens_path = Path(f"/vol/s5/surrogate_seed{seed}_r0.pt")
    ens.save(ens_path)

    report = evaluate_surrogate_report(
        ensemble=ens,
        novelty=nov,
        val_states=sampled_states[val_idx],
        bart_tau_mean=tau_d["tau_mean"][val_idx],
        bart_tau_std=tau_d["tau_std"][val_idx],
        gamma=1.0,
    )

    # Also measure non-masked fraction on fresh on-policy pi0 Env-T rollouts (2k steps)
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
    report["on_policy_non_masked_fraction"] = float(
        np.mean(nov.is_in_support(np.asarray(on_policy_obs, dtype=np.float32)))
    )

    # 3. Fit C5b MLP forward model and evaluate on sim states
    dtheta = (d["states_tp1"][:, 4] - d["states_t"][:, 4]).astype(np.float32)
    c5b_bundle = fit_mlp_forward_model(d["states_t"], d["actions"], dtheta, seed=seed, epochs=25)
    tau_c5b_50k = estimate_tau_from_mlp_forward(c5b_bundle, sampled_states)
    tau_c5b_sim = estimate_tau_from_mlp_forward(c5b_bundle, sim["states"])
    torch.save(
        {
            "state_dict": c5b_bundle["model"].state_dict(),
            "scaler": c5b_bundle["scaler"],
            "test_r2": c5b_bundle["test_r2"],
            "test_rmse": c5b_bundle["test_rmse"],
        },
        Path(f"/vol/s5/c5b_mlp_seed{seed}_r0.pt"),
    )
    np.savez_compressed(
        Path(f"/vol/s5/c5b_tau_50k_seed{seed}_r0.npz"),
        tau_mean=tau_c5b_50k["tau_mean"],
        tau_std=tau_c5b_50k["tau_std"],
        tau_tilde=tau_c5b_50k["tau_tilde"],
    )

    os.environ.setdefault("WANDB_MODE", "online")
    run = wandb.init(
        project="causalxrl-lunarlander",
        name=f"s5-surrogate-seed{seed}-r0",
        group="s5-causal-distill",
        tags=["S5", "surrogate", f"seed-{seed}"],
        config={"seed": seed, "n_models": 3, "epochs": 40, "knn_k": 10},
        reinit=True,
    )
    try:
        run.log({f"surrogate/{k}": v for k, v in report.items() if isinstance(v, (int, float))})
        run.log({"c5b/test_r2": c5b_bundle["test_r2"], "c5b/test_rmse": c5b_bundle["test_rmse"]})
    finally:
        run.finish()

    vol.commit()
    return {
        "novelty_path": str(nov_path),
        "surrogate_path": str(ens_path),
        "surrogate_report": report,
        "c5b_test_r2": c5b_bundle["test_r2"],
        "c5b_test_rmse": c5b_bundle["test_rmse"],
        "tau_c5b_on_sim": tau_c5b_sim["tau_mean"].tolist(),
    }


@app.function(
    image=r_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    retries=1,
    volumes={"/vol": vol},
)
def global_graph_bootstrap_remote(
    d_npz_path: str,
    boot_id: int,
    max_rows: int = 12_000,
    frac: float = 0.8,
) -> dict[str, Any]:
    """Fit full 12-node DBN (nthread=4) on an 80% episode bootstrap of D for G-stab and SHD."""
    import rpy2.robjects.numpy2ri as numpy2ri

    from causal.bart_r import compute_global_graph_dbn

    numpy2ri.activate()
    vol.reload()
    d = np.load(d_npz_path)

    ep_ids = d["episode_ids"]
    rng = np.random.default_rng(700 + boot_id)
    if boot_id < 0:
        # Full subsample (reference comparison graph)
        idx = np.sort(rng.choice(len(ep_ids), size=min(max_rows, len(ep_ids)), replace=False))
    else:
        unique_eps = np.unique(ep_ids)
        chosen_eps = rng.choice(
            unique_eps, size=max(1, int(round(frac * len(unique_eps)))), replace=False
        )
        mask = np.isin(ep_ids, chosen_eps)
        idx = np.flatnonzero(mask)
        if len(idx) > max_rows:
            idx = np.sort(rng.choice(idx, size=max_rows, replace=False))

    g = compute_global_graph_dbn(
        states_t=d["states_t"][idx],
        actions_t=d["actions"][idx],
        states_tp1=d["states_tp1"][idx],
        episode_ids=d["episode_ids"][idx],
        seed=800 + boot_id * 20,
        nthread=4,
    )
    g["boot_id"] = boot_id
    return g


@app.function(
    image=rl_image,
    cpu=2,
    memory=2048,
    timeout=300,
    volumes={"/vol": vol},
)
def check_existing_d_remote(seed: int) -> dict[str, Any] | None:
    vol.reload()
    out_npz = Path(f"/vol/s5/D_seed{seed}_r0.npz")
    if not out_npz.exists():
        return None
    d = np.load(out_npz)
    return {
        "npz_path": str(out_npz),
        "n_steps": int(d["states_t"].shape[0]),
        "n_episodes": int(d["ep_seeds"].shape[0]),
        "min_b_prob": float(np.min(d["b_probs"])),
        "budget": {"max_budget": 100000, "collection_steps": 100000, "rl_steps": 0, "total_steps": 100000, "remaining": 0},
    }


@app.local_entrypoint()
def main(seed: int = 100, n_boot: int = 5, reuse_d: bool = True) -> None:
    import yaml

    env_t_yaml = yaml.safe_load(Path("configs/env_t.yaml").read_text(encoding="utf-8"))
    env_t_cfg = {
        "env_id": env_t_yaml["env_id"],
        "enable_wind": bool(env_t_yaml["enable_wind"]),
        "wind_power": float(env_t_yaml["wind_power"]),
        "turbulence_power": float(env_t_yaml["turbulence_power"]),
    }

    d_info = check_existing_d_remote.remote(seed) if reuse_d else None
    if d_info is None:
        print(f"[S5] 1. Collecting 100k dataset D on Env-T (seed={seed})...")
        d_info = collect_d_100k_remote.remote(seed, env_t_cfg, 100_000)
    else:
        print(f"[S5] 1. Reusing saved 100k dataset D: {d_info['npz_path']}")
    print(f"[S5]    Collected {d_info['n_steps']} steps, min_b_prob={d_info['min_b_prob']:.4f}")

    sim_npz_vol = "/vol/s4/tau_sim_300x30.npz"

    print("[S5] 2. Fitting production BART (nthread=1) + global graph bootstraps in parallel...")
    bart_call = fit_bart_tau_remote.spawn(d_info["npz_path"], sim_npz_vol, seed, 50_000)
    boot_ids = [-1] + list(range(n_boot))
    graph_results = list(
        global_graph_bootstrap_remote.starmap([(d_info["npz_path"], bid) for bid in boot_ids])
    )
    bart_res = bart_call.get()

    print("[S5] 3. Fitting kNN NoveltyDetector + 3-MLP SurrogateEnsemble + C5b MLP...")
    surr_res = fit_novelty_and_surrogate_remote.remote(
        d_info["npz_path"], bart_res["tau_npz_path"], sim_npz_vol, env_t_cfg, seed
    )

    # Evaluate Gate G2b (BART tau_mean vs tau_sim; also check C5 and C5b)
    tau_bart_sim = np.asarray(bart_res["tau_mean_on_sim"], dtype=np.float64)
    tau_sim = np.asarray(bart_res["sim_tau"], dtype=np.float64)
    g2b = evaluate_g2b(tau_bart_sim, tau_sim)
    g2b_c5 = evaluate_g2b(np.asarray(bart_res["tau_c5_on_sim"], dtype=np.float64), tau_sim)
    g2b_c5b = evaluate_g2b(np.asarray(surr_res["tau_c5b_on_sim"], dtype=np.float64), tau_sim)
    g2b["metrics"]["c5_unadjusted_spearman"] = g2b_c5["metrics"]["spearman_overall_non_noop"]
    g2b["metrics"]["c5b_mlp_forward_spearman"] = g2b_c5b["metrics"]["spearman_overall_non_noop"]

    # Evaluate Gate G-stab + SHD vs S4 ref_graph
    s4_summary = json.loads(Path("runs/s4_summary.json").read_text(encoding="utf-8"))
    ref_adj = np.asarray(s4_summary["ref_graph"]["adjacency"], dtype=int)
    full_graph = graph_results[0]
    boot_graphs = graph_results[1:]
    ref_metrics = graph_vs_reference_metrics(
        np.asarray(full_graph["adjacency"], dtype=int), ref_adj
    )
    boot_edge_sets = [set(map(tuple, g["edges"])) for g in boot_graphs]
    gstab = evaluate_gstab(boot_edge_sets, ref_metrics=ref_metrics)

    # Evaluate Gate G4
    g4 = evaluate_g4(surr_res["surrogate_report"])

    Path("runs/gates").mkdir(parents=True, exist_ok=True)
    Path("runs/gates/g2b.json").write_text(json.dumps(g2b, indent=2), encoding="utf-8")
    Path("runs/gates/gstab.json").write_text(json.dumps(gstab, indent=2), encoding="utf-8")
    Path("runs/gates/g4.json").write_text(json.dumps(g4, indent=2), encoding="utf-8")

    s5_summary = {
        "seed": seed,
        "collect_d": d_info,
        "bart": {k: v for k, v in bart_res.items() if k not in ("tau_mean_on_sim", "sim_tau", "tau_c5_on_sim")},
        "surrogate": {k: v for k, v in surr_res.items() if k != "tau_c5b_on_sim"},
        "global_graph": full_graph,
        "gates": {"G2b": g2b, "G-stab": gstab, "G4": g4},
    }
    Path("runs/s5_summary.json").write_text(json.dumps(s5_summary, indent=2), encoding="utf-8")
    print("[S5] Gate G2b:", json.dumps(g2b, indent=2))
    print("[S5] Gate G-stab:", json.dumps(gstab, indent=2))
    print("[S5] Gate G4:", json.dumps(g4, indent=2))

