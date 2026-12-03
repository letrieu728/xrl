"""Modal remote functions for Stage S7 experiments and 4-panel W&B logging.

All functions keep RL/torch imports inside ``rl_image`` bodies and R/dbarts/rpy2
imports inside ``r_image`` bodies so cross-image imports never fail.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import modal
import numpy as np
import yaml

from modal_app.images import (
    REMOTE_PROJECT_DIR,
    get_volume,
    get_wandb_secret,
    r_image,
    rl_image,
)

app = modal.App("causalxrl-s7-experiments")
vol = get_volume()
wandb_secret = get_wandb_secret()


def _load_repo_yaml(rel_path: str) -> dict[str, Any]:
    for base in (Path.cwd(), Path(REMOTE_PROJECT_DIR), Path(__file__).resolve().parents[1]):
        cand = base / rel_path
        if cand.exists():
            with open(cand, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
    raise FileNotFoundError(f"Could not locate {rel_path}")


def _resolve_d_path(seed: int, round_idx: int) -> Path:
    s5 = Path(f"/vol/s5/D_seed{seed}_r{round_idx}.npz")
    if s5.exists():
        return s5
    return Path(f"/vol/s7/artifacts/D_seed{seed}_r{round_idx}.npz")


def _resolve_bart_tau_path(seed: int, round_idx: int) -> Path:
    s5 = Path(f"/vol/s5/bart_tau_50k_seed{seed}_r{round_idx}.npz")
    if s5.exists():
        return s5
    return Path(f"/vol/s7/artifacts/bart_tau_50k_seed{seed}_r{round_idx}.npz")


def _resolve_causal_paths(seed: int, round_idx: int) -> dict[str, Path]:
    nov_s5 = Path(f"/vol/s5/novelty_seed{seed}_r{round_idx}.npz")
    knn_s5 = Path(f"/vol/s5/knn_seed{seed}_r{round_idx}.npz")
    return {
        "novelty": nov_s5 if nov_s5.exists() else Path(f"/vol/s7/artifacts/novelty_seed{seed}_r{round_idx}.npz"),
        "knn": knn_s5 if knn_s5.exists() else Path(f"/vol/s7/artifacts/knn_seed{seed}_r{round_idx}.npz"),
        "c5b": Path(f"/vol/s7/artifacts/c5b_mlp_seed{seed}_r{round_idx}.pt"),
        "distill_metrics": Path(f"/vol/s7/artifacts/distill_metrics_seed{seed}_r{round_idx}.json"),
        "local_plot": Path(f"/vol/s7/plots/local_tau_seed{seed}_r{round_idx}.png"),
    }


@app.function(
    image=rl_image,
    cpu=4,
    memory=4096,
    timeout=3600,
    retries=1,
    volumes={"/vol": vol},
)
def train_pi0_remote(seed: int, total_timesteps: int = 1_000_000) -> dict[str, Any]:
    """Train or reuse nominal pi0 on Env-N (1M steps) + 200-ep eval on Env-N & Env-T."""
    import torch

    from modal_app.wandb_panels import evaluate_bad_behavior
    from rl.evaluate import evaluate_policy
    from rl.ppo import ActorCritic, BudgetCounter, PPOConfig, train_ppo

    vol.reload()
    out_dir = Path(f"/vol/s2/pi0_seed{seed}")
    model_path = out_dir / "model.pt"
    eval_meta_path = Path(f"/vol/s7/artifacts/pi0_eval_seed{seed}.json")
    env_t_cfg = _load_repo_yaml("configs/env_t.yaml")

    if model_path.exists() and eval_meta_path.exists():
        return json.loads(eval_meta_path.read_text(encoding="utf-8"))

    if model_path.exists():
        agent = ActorCritic()
        agent.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
        agent.eval()
        summary_path = out_dir / "train_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            eval_n = summary.get("final_eval_env_n") or evaluate_policy(
                agent, mode="eval_n", n_episodes=200, seed_offset=40_000
            )
            eval_t = summary.get("final_eval_env_t") or evaluate_policy(
                agent, mode="eval_t", env_t_cfg=env_t_cfg, n_episodes=200, seed_offset=30_000
            )
        else:
            eval_n = evaluate_policy(agent, mode="eval_n", n_episodes=200, seed_offset=40_000)
            eval_t = evaluate_policy(agent, mode="eval_t", env_t_cfg=env_t_cfg, n_episodes=200, seed_offset=30_000)
    else:
        cfg = PPOConfig(
            env_mode="env_n",
            eval_mode="eval_n",
            env_t_cfg=env_t_cfg,
            total_timesteps=int(total_timesteps),
            lr=3e-4,
            anneal_lr=True,
            target_kl=0.02,
            max_grad_norm=0.5,
            seed=int(seed),
            final_eval_episodes=200,
        )
        res = train_ppo(cfg=cfg, budget=BudgetCounter(max_budget=int(total_timesteps)), out_dir=out_dir)
        vol.commit()
        agent = res["agent"]
        eval_n = res["summary"]["final_eval_env_n"]
        eval_t = evaluate_policy(agent, mode="eval_t", env_t_cfg=env_t_cfg, n_episodes=200, seed_offset=30_000)

    bb_t = evaluate_bad_behavior(agent, mode="eval_t", env_t_cfg=env_t_cfg, n_episodes=200, seed_offset=35_000)
    meta = {
        "seed": int(seed),
        "model_path": str(model_path),
        "env_n_mean_return": float(eval_n["mean_return_original"]),
        "env_n_success": float(eval_n["success_landed_rate"]),
        "env_t_mean_return": float(eval_t["mean_return_original"]),
        "env_t_success": float(eval_t["success_landed_rate"]),
        "bad_behavior_env_t": bb_t,
    }
    eval_meta_path.parent.mkdir(parents=True, exist_ok=True)
    eval_meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    vol.commit()
    return meta


@app.function(
    image=rl_image,
    cpu=4,
    memory=4096,
    timeout=900,
    retries=1,
    volumes={"/vol": vol},
)
def collect_d_remote(
    seed: int,
    round_idx: int = 0,
    agent_ckpt: str | None = None,
    n_steps: int = 100_000,
) -> dict[str, Any]:
    """Collect 100k transitions on Env-T with b(a|s) = 0.7*pi + 0.075 (reusing cached r0)."""
    import torch

    from causal.replay import collect_dataset
    from rl.ppo import ActorCritic, BudgetCounter

    vol.reload()
    existing = _resolve_d_path(seed, round_idx)
    if existing.exists():
        d = np.load(existing)
        return {
            "d_npz_path": str(existing),
            "n_steps": int(d["states_t"].shape[0]),
            "min_b_prob": float(np.min(d["b_probs"])),
            "reused": True,
        }

    ckpt = Path(agent_ckpt or f"/vol/s2/pi0_seed{seed}/model.pt")
    agent = ActorCritic()
    agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    agent.eval()

    env_t_cfg = _load_repo_yaml("configs/env_t.yaml")
    out_path = Path(f"/vol/s7/artifacts/D_seed{seed}_r{round_idx}.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    budget = BudgetCounter(max_budget=int(n_steps))
    d = collect_dataset(
        agent=agent,
        n_steps=int(n_steps),
        seed=int(seed) + round_idx * 1000,
        env_mode="env_t_dense",
        env_t_cfg=env_t_cfg,
        eps_b=0.3,
        budget=budget,
        out_npz=out_path,
    )
    vol.commit()
    return {
        "d_npz_path": str(out_path),
        "n_steps": int(d["states_t"].shape[0]),
        "min_b_prob": float(np.min(d["b_probs"])),
        "reused": False,
    }


@app.function(
    image=r_image,
    cpu=4,
    memory=16384,
    timeout=3600,
    retries=1,
    volumes={"/vol": vol},
)
def fit_bart_remote(
    d_npz_path: str,
    seed: int,
    round_idx: int = 0,
    run_global_graph: bool = False,
    m_sample: int = 50_000,
    n_bootstrap: int = 5,
) -> dict[str, Any]:
    """Fit nthread=1 production BART (+ C5 unadjusted on r0) and optional nthread=4 Global Graph."""
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri

    from causal.bart_r import compute_global_graph_dbn, fit_bart_delta_model
    from causal.tau import estimate_tau_from_bart
    from gates.g2b import evaluate_g2b
    from gates.gstab import evaluate_gstab, graph_vs_reference_metrics

    numpy2ri.activate()
    vol.reload()

    sim_npz_path = Path("/vol/s4/tau_sim_300x30.npz")
    ref_graph_path = Path("/vol/s4/ref_graph.json")
    out_tau = _resolve_bart_tau_path(seed, round_idx)
    gg_meta_path = Path(f"/vol/s7/artifacts/global_graph_seed{seed}_r{round_idx}.json")

    resolved_d = Path(d_npz_path)
    if not resolved_d.exists():
        resolved_d = _resolve_d_path(seed, 0)
    d = np.load(resolved_d)
    sim = np.load(sim_npz_path)
    states_t = d["states_t"]
    actions = d["actions"]
    states_tp1 = d["states_tp1"]
    dtheta = (states_tp1[:, 4] - states_t[:, 4]).astype(np.float64)

    tau_info: dict[str, Any] = {}
    need_c5 = (round_idx == 0)
    reusable = False
    if out_tau.exists():
        cached = np.load(out_tau)
        has_sim = "tau_mean_on_sim" in cached.files
        has_c5 = (not need_c5) or ("tau_c5_mean" in cached.files)
        if has_sim and has_c5:
            reusable = True
            tau_info["reused"] = True
            tau_info["g2b"] = evaluate_g2b(cached["tau_mean_on_sim"], sim["tau_sim"])

    if not reusable:
        rng = np.random.default_rng(int(seed) + round_idx * 100)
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
            seed=99 + round_idx,
        )
        tau_50k = estimate_tau_from_bart(model_dtheta, sampled_states, gamma=1.0, chunk_states=5_000)
        tau_on_sim = estimate_tau_from_bart(model_dtheta, sim["states"], gamma=1.0, chunk_states=300)
        dtheta_metrics = dict(model_dtheta.fit_metrics)
        del model_dtheta
        ro.r("gc(verbose=FALSE)")

        save_kwargs: dict[str, Any] = {
            "sample_indices": sample_idx,
            "sampled_states": sampled_states.astype(np.float32),
            "tau_mean": tau_50k["tau_mean"],
            "tau_std": tau_50k["tau_std"],
            "tau_tilde": tau_50k["tau_tilde"],
            "tau_mean_on_sim": tau_on_sim["tau_mean"],
            "tau_std_on_sim": tau_on_sim["tau_std"],
        }

        if need_c5:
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
                seed=101 + round_idx,
            )
            tau_c5_50k = estimate_tau_from_bart(model_c5, sampled_states, gamma=1.0, chunk_states=5_000)
            save_kwargs["tau_c5_mean"] = tau_c5_50k["tau_mean"]
            save_kwargs["tau_c5_std"] = tau_c5_50k["tau_std"]
            save_kwargs["tau_c5_tilde"] = tau_c5_50k["tau_tilde"]
            del model_c5
            ro.r("gc(verbose=FALSE)")

        out_tau.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_tau, **save_kwargs)
        vol.commit()
        tau_info = {
            "reused": False,
            "dtheta_metrics": dtheta_metrics,
            "g2b": evaluate_g2b(tau_on_sim["tau_mean"], sim["tau_sim"]),
        }

    def _run_gg_subsample(boot_id: int, max_rows: int = 12_000, frac: float = 0.8) -> dict[str, Any]:
        ep_ids = d["episode_ids"]
        rng_g = np.random.default_rng(700 + boot_id + int(seed) * 17)
        if boot_id < 0:
            idx = np.sort(rng_g.choice(len(ep_ids), size=min(max_rows, len(ep_ids)), replace=False))
        else:
            unique_eps = np.unique(ep_ids)
            chosen_eps = rng_g.choice(
                unique_eps, size=max(1, int(round(frac * len(unique_eps)))), replace=False
            )
            mask = np.isin(ep_ids, chosen_eps)
            idx = np.flatnonzero(mask)
            if len(idx) > max_rows:
                idx = np.sort(rng_g.choice(idx, size=max_rows, replace=False))
        return compute_global_graph_dbn(
            states_t=states_t[idx],
            actions_t=actions[idx],
            states_tp1=states_tp1[idx],
            episode_ids=ep_ids[idx],
            seed=800 + boot_id * 20 + int(seed) + round_idx * 100,
            nthread=4,
        )

    gg_summary: dict[str, Any] | None = None
    if run_global_graph:
        if gg_meta_path.exists():
            gg_summary = json.loads(gg_meta_path.read_text(encoding="utf-8"))
        else:
            full_gg = _run_gg_subsample(boot_id=-1)
            boot_edge_sets = []
            for b_id in range(n_bootstrap):
                bg = _run_gg_subsample(boot_id=b_id)
                boot_edge_sets.append({tuple(e) for e in bg["edges"]})

            ref_data = json.loads(ref_graph_path.read_text(encoding="utf-8"))
            adj_learned = np.asarray(full_gg["adjacency"], dtype=int)
            adj_ref = np.asarray(ref_data["adjacency"], dtype=int)
            ref_metrics = graph_vs_reference_metrics(adj_learned, adj_ref)
            gstab = evaluate_gstab(edge_sets=boot_edge_sets, ref_metrics=ref_metrics)
            gg_summary = {
                "n_edges": int(full_gg["n_edges"]),
                "edges": full_gg["edges"],
                "adjacency": full_gg["adjacency"],
                "ref_adjacency": ref_data["adjacency"],
                "features": full_gg["features"],
                "gstab": gstab,
            }
            gg_meta_path.parent.mkdir(parents=True, exist_ok=True)
            gg_meta_path.write_text(json.dumps(gg_summary, indent=2), encoding="utf-8")

    vol.commit()
    return {
        "bart_tau_npz_path": str(out_tau),
        "tau_info": tau_info,
        "global_graph_path": str(gg_meta_path) if gg_summary is not None else None,
        "global_graph_summary": gg_summary,
    }


@app.function(
    image=rl_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    retries=1,
    volumes={"/vol": vol},
)
def distill_causal_models_remote(
    d_npz_path: str,
    bart_tau_npz_path: str,
    seed: int,
    round_idx: int = 0,
) -> dict[str, Any]:
    """Fit NoveltyDetector, Weighted kNN (G4 active model), C5b MLP forward, and Panel 3 plots."""
    import torch

    from causal.novelty import NoveltyDetector
    from causal.tau import estimate_tau_from_mlp_forward, fit_mlp_forward_model
    from envs.lunar_env import make_lunar_env
    from gates.g2b import evaluate_g2b
    from gates.g4 import evaluate_g4
    from modal_app.wandb_panels import render_global_graph_png, render_local_tau_png
    from rl.ppo import ActorCritic
    from surrogate.knn import KNNSurrogate, fit_knn_surrogate
    from surrogate.report import evaluate_surrogate_report

    vol.reload()
    paths = _resolve_causal_paths(seed, round_idx)
    resolved_d = Path(d_npz_path)
    if not resolved_d.exists():
        resolved_d = _resolve_d_path(seed, 0)
    d = np.load(resolved_d)
    tau_d = np.load(bart_tau_npz_path)
    sim = np.load("/vol/s4/tau_sim_300x30.npz")
    env_t_cfg = _load_repo_yaml("configs/env_t.yaml")

    sampled_states = tau_d["sampled_states"]
    tau_mean = tau_d["tau_mean"]
    tau_std = tau_d["tau_std"]

    if paths["novelty"].exists():
        nov = NoveltyDetector.load(paths["novelty"])
    else:
        nov = NoveltyDetector(k=10, percentile=95.0).fit(d["states_t"])
        nov.save(paths["novelty"])

    in_sup_50k = nov.is_in_support(sampled_states)

    if paths["knn"].exists():
        knn = KNNSurrogate.load(paths["knn"])
        from sklearn.model_selection import train_test_split

        _, val_idx = train_test_split(np.arange(len(sampled_states)), test_size=0.15, random_state=int(seed))
    else:
        knn_out = fit_knn_surrogate(
            states=sampled_states,
            tau_mean=tau_mean,
            tau_std=tau_std,
            in_support_mask=in_sup_50k,
            gamma=1.0,
            k=10,
            eps=1e-4,
            seed=int(seed),
        )
        knn = knn_out["knn"]
        val_idx = knn_out["val_indices"]
        knn.save(paths["knn"])

    val_states = sampled_states[val_idx]
    val_sup = nov.is_in_support(val_states)
    report = evaluate_surrogate_report(
        ensemble=knn,
        novelty=nov,
        val_states=val_states,
        bart_tau_mean=tau_mean[val_idx],
        bart_tau_std=tau_std[val_idx],
        gamma=1.0,
    )
    report_sup = evaluate_surrogate_report(
        ensemble=knn,
        novelty=nov,
        val_states=val_states[val_sup],
        bart_tau_mean=tau_mean[val_idx][val_sup],
        bart_tau_std=tau_std[val_idx][val_sup],
        gamma=1.0,
    )
    report["in_support_r2_tau_mean"] = float(report_sup["r2_tau_mean"])
    report["in_support_top_action_lcb"] = float(report_sup["top_action_agreement_lcb"])

    # On-policy support check under pi0
    ckpt = Path(f"/vol/s2/pi0_seed{seed}/model.pt")
    agent = ActorCritic()
    agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    agent.eval()
    env = make_lunar_env("env_t_dense", env_t_cfg=env_t_cfg)
    on_policy_obs = []
    obs, _ = env.reset(seed=60_000 + int(seed))
    for i in range(2000):
        on_policy_obs.append(obs)
        act = agent.act_deterministic(obs)
        obs, _, term, trunc, _ = env.step(act)
        if term or trunc:
            obs, _ = env.reset(seed=60_000 + int(seed) + i + 1)
    env.close()
    report["on_policy_non_masked_fraction"] = float(
        np.mean(nov.is_in_support(np.asarray(on_policy_obs, dtype=np.float32)))
    )

    # C5b MLP forward baseline (round 0)
    c5b_r2 = None
    if round_idx == 0:
        if not paths["c5b"].exists():
            dtheta = (d["states_tp1"][:, 4] - d["states_t"][:, 4]).astype(np.float32)
            c5b_bundle = fit_mlp_forward_model(d["states_t"], d["actions"], dtheta, seed=int(seed), epochs=25)
            paths["c5b"].parent.mkdir(parents=True, exist_ok=True)
            torch.save(c5b_bundle, paths["c5b"])
        else:
            c5b_bundle = torch.load(paths["c5b"], map_location="cpu", weights_only=False)
        c5b_r2 = float(c5b_bundle.get("test_r2", 0.0))

    # G2b evaluation
    tau_sim_bart = tau_d["tau_mean_on_sim"] if "tau_mean_on_sim" in tau_d.files else None
    g2b_rep = evaluate_g2b(tau_sim_bart, sim["tau_sim"]) if tau_sim_bart is not None else None
    g4_rep = evaluate_g4(report)

    # Panel 3 plots
    render_local_tau_png(
        causal_model=knn,
        novelty=nov,
        ref_states=sampled_states[:5000],
        out_path=paths["local_plot"],
        title=f"Local Causal tau_tilde | seed={seed}, round={round_idx}",
    )
    gg_meta_path = Path(f"/vol/s7/artifacts/global_graph_seed{seed}_r{round_idx}.json")
    gg_plot_path = Path(f"/vol/s7/plots/global_graph_seed{seed}_r{round_idx}.png")
    if gg_meta_path.exists():
        gg_data = json.loads(gg_meta_path.read_text(encoding="utf-8"))
        render_global_graph_png(
            adj_learned=np.asarray(gg_data["adjacency"], dtype=int),
            adj_ref=np.asarray(gg_data["ref_adjacency"], dtype=int),
            feature_names=gg_data["features"],
            ref_metrics=gg_data["gstab"]["metrics"]["ref_graph_comparison"],
            stab_metrics=gg_data["gstab"]["metrics"]["bootstrap_jaccard"],
            out_path=gg_plot_path,
        )

    metrics_payload = {
        "seed": int(seed),
        "round_idx": int(round_idx),
        "novelty_path": str(paths["novelty"]),
        "knn_path": str(paths["knn"]),
        "bart_tau_npz_path": str(bart_tau_npz_path),
        "c5b_ckpt_path": str(paths["c5b"]) if round_idx == 0 else None,
        "c5b_test_r2": c5b_r2,
        "g2b": g2b_rep,
        "g4": g4_rep,
        "local_plot": str(paths["local_plot"]),
        "global_plot": str(gg_plot_path) if gg_plot_path.exists() else None,
    }
    paths["distill_metrics"].parent.mkdir(parents=True, exist_ok=True)
    paths["distill_metrics"].write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    vol.commit()
    return metrics_payload


@app.function(
    image=r_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    retries=1,
    volumes={"/vol": vol},
)
def independent_chosen_cate_remote(
    d_npz_path: str,
    rollout_npz_path: str,
    seed: int,
) -> dict[str, float]:
    """Fit an independent BART (seed+7777, nthread=1) to estimate chosen-action CATE post-adaptation."""
    from rpy2.robjects import numpy2ri

    from causal.bart_r import fit_bart_delta_model
    from causal.tau import estimate_tau_from_bart

    numpy2ri.activate()
    vol.reload()

    resolved_d = Path(d_npz_path)
    if not resolved_d.exists():
        resolved_d = _resolve_d_path(seed, 0)
    d = np.load(resolved_d)
    roll = np.load(rollout_npz_path)
    dtheta = (d["states_tp1"][:, 4] - d["states_t"][:, 4]).astype(np.float64)

    indep_model = fit_bart_delta_model(
        states_t=d["states_t"],
        actions_t=d["actions"],
        target_y=dtheta,
        target_name="dtheta_independent_audit",
        feature_cols=list(range(12)),
        ntree=200,
        ndpost=500,
        nskip=200,
        nthread=1,
        test_size=0.2,
        seed=int(seed) + 7777,
    )
    states_eval = roll["states"]
    actions_eval = roll["actions"].astype(np.int64)
    tau_out = estimate_tau_from_bart(indep_model, states_eval, gamma=1.0, chunk_states=5_000)
    chosen_mean = tau_out["tau_mean"][np.arange(len(actions_eval)), actions_eval]
    chosen_tilde = tau_out["tau_tilde"][np.arange(len(actions_eval)), actions_eval]

    return {
        "independent_chosen_cate_mean": float(np.mean(chosen_mean)),
        "independent_chosen_cate_median": float(np.median(chosen_mean)),
        "independent_chosen_tau_tilde_mean": float(np.mean(chosen_tilde)),
        "independent_chosen_positive_frac": float(np.mean(chosen_mean > 0.0)),
        "n_rollout_states": int(len(actions_eval)),
    }


@app.function(
    image=rl_image,
    cpu=4,
    memory=8192,
    timeout=7200,
    retries=1,
    volumes={"/vol": vol},
    secrets=[wandb_secret],
)
def adapt_ppo_remote(
    config_name: str,
    seed: int,
    regime: str = "E1",
    k_rounds: int | None = None,
    lr_override: float | None = None,
    lora_r_override: int | None = None,
    shaping_lambda_override: float | None = None,
    run_group: str = "s7-matrix",
    skip_existing: bool = True,
) -> dict[str, Any]:
    """Run one full C0..C9 adaptation run and log Panels 1, 2, 3, 4 to W&B."""
    import torch
    import wandb

    from modal_app.wandb_panels import compute_learning_metrics, evaluate_bad_behavior
    from rl.ppo import ActorCritic, BudgetCounter, get_git_commit
    from rl.run import load_experiment_config, run_experiment

    vol.reload()
    cfg = load_experiment_config(
        f"configs/{config_name.lower()}.yaml",
        regime=regime,
        k_rounds_override=k_rounds,
        lr_override=lr_override,
        lora_r_override=lora_r_override,
        shaping_lambda_override=shaping_lambda_override,
    )
    k_eff = int(cfg["k_rounds"])
    tag_parts = [config_name.lower(), regime.lower(), f"k{k_eff}", f"s{seed}"]
    if lr_override is not None:
        tag_parts.append(f"lr{lr_override}")
    if lora_r_override is not None:
        tag_parts.append(f"r{lora_r_override}")
    if shaping_lambda_override is not None:
        tag_parts.append(f"lam{shaping_lambda_override}")
    run_id = "_".join(tag_parts)

    out_dir = Path(f"/vol/s7/results/{run_group}/{run_id}")
    summary_file = out_dir / "full_result.json"
    if skip_existing and summary_file.exists():
        return json.loads(summary_file.read_text(encoding="utf-8"))

    env_t_cfg = _load_repo_yaml("configs/env_t.yaml")
    pi0_meta_path = Path(f"/vol/s7/artifacts/pi0_eval_seed{seed}.json")
    pi0_env_n_ret = None
    if pi0_meta_path.exists():
        pi0_env_n_ret = float(json.loads(pi0_meta_path.read_text(encoding="utf-8"))["env_n_mean_return"])

    pi0_ckpt = f"/vol/s2/pi0_seed{seed}/model.pt"

    round_artifacts: dict[int, dict[str, Any]] | None = None
    distill_r0: dict[str, Any] | None = None
    if bool(cfg.get("is_causal", False)):
        paths0 = _resolve_causal_paths(seed, 0)
        d0 = _resolve_d_path(seed, 0)
        tau0 = _resolve_bart_tau_path(seed, 0)
        round_artifacts = {
            0: {
                "novelty": str(paths0["novelty"]),
                "knn_path": str(paths0["knn"]),
                "bart_tau_npz_path": str(tau0),
                "c5b_ckpt_path": str(paths0["c5b"]),
            }
        }
        if paths0["distill_metrics"].exists():
            distill_r0 = json.loads(paths0["distill_metrics"].read_text(encoding="utf-8"))

    def _collect_round_live(r_idx: int, agent_cur: ActorCritic, budget_obj: BudgetCounter, n_coll: int) -> dict[str, Any]:
        """For K >= 2 round >= 1: collect D using current adapted agent and charge single budget."""
        from causal.replay import collect_dataset

        d_out = Path(f"/vol/s7/results/{run_group}/{run_id}/D_r{r_idx}.npz")
        d_out.parent.mkdir(parents=True, exist_ok=True)
        collect_dataset(
            agent=agent_cur,
            n_steps=int(n_coll),
            seed=int(seed) + r_idx * 1000,
            env_mode="env_t_dense",
            env_t_cfg=env_t_cfg,
            eps_b=0.3,
            budget=budget_obj,
            out_npz=d_out,
        )
        vol.commit()
        bart_res = fit_bart_remote.remote(str(d_out), int(seed), int(r_idx), False)
        dist_res = distill_causal_models_remote.remote(str(d_out), bart_res["bart_tau_npz_path"], int(seed), int(r_idx))
        return {
            "novelty": dist_res["novelty_path"],
            "knn_path": dist_res["knn_path"],
            "bart_tau_npz_path": bart_res["bart_tau_npz_path"],
            "c5b_ckpt_path": dist_res.get("c5b_ckpt_path"),
        }

    git_commit = get_git_commit()
    mode = "online" if os.environ.get("WANDB_API_KEY") else "offline"
    wb_tags = [
        run_group,
        config_name.upper(),
        regime.upper(),
        f"seed{seed}",
        f"K{k_eff}",
        f"commit:{git_commit}",
    ]
    run = wandb.init(
        project="causalxrl-lunarlander",
        name=run_id,
        group=run_group,
        tags=wb_tags,
        mode=mode,
        config={**cfg, "seed": int(seed), "run_id": run_id, "git_commit": git_commit},
        reinit=True,
    )

    t0 = time.perf_counter()
    res = run_experiment(
        cfg=cfg,
        seed=int(seed),
        pi0_ckpt=pi0_ckpt if bool(cfg.get("warm_start", True)) else None,
        round_artifacts=round_artifacts,
        collect_round_fn=_collect_round_live if k_eff > 1 else None,
        out_dir=out_dir,
        wandb_run=run,
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)
    agent = res["agent"]
    summary = res["summary"]

    # Bad-behavior & rollout collection for independent_chosen_cate audit
    bb_eval = evaluate_bad_behavior(
        agent=agent,
        mode="eval_t",
        env_t_cfg=env_t_cfg,
        n_episodes=200,
        seed_offset=35_000,
        collect_rollout=True,
        max_rollout_steps=5000,
    )
    rollout_path = out_dir / "adapted_rollout.npz"
    rollout_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        rollout_path,
        states=bb_eval.pop("rollout_states"),
        actions=bb_eval.pop("rollout_actions"),
    )

    # Panel 1 metrics
    final_t = summary["final_eval_env_t"]
    final_n = summary["final_eval_env_n"]
    retention = (
        float(final_n["mean_return_original"] / pi0_env_n_ret)
        if pi0_env_n_ret and pi0_env_n_ret != 0.0
        else None
    )
    last_round_hist = summary["rounds"][-1]["eval_history"] if "rounds" in summary and summary["rounds"] else []
    learn_metrics = compute_learning_metrics(
        last_round_hist,
        target_success=float(cfg.get("h1_target_success", 0.652)),
    )

    log_payload: dict[str, Any] = {
        # Panel 1: Performance & Retention
        "final/env_t_success": float(final_t["success_landed_rate"]),
        "final/env_t_solved": float(final_t["solved_rate"]),
        "final/env_t_crash": float(final_t["crash_rate"]),
        "final/env_t_return": float(final_t["mean_return_original"]),
        "final/env_n_success": float(final_n["success_landed_rate"]),
        "final/env_n_return": float(final_n["mean_return_original"]),
        "final/retention": retention,
        "final/steps_to_threshold": learn_metrics["steps_to_threshold"],
        "final/auc_success": learn_metrics["auc_success"],
        "final/auc_return": learn_metrics["auc_return"],
        "final/budget_total_steps": int(summary["budget"]["total_steps"]),
        "final/elapsed_sec": elapsed_sec,
        # Panel 2: Bad-behavior frequency
        "causal/bad_behavior_side_low_alt_rate": float(bb_eval["side_engine_low_alt_stable_rate"]),
        "causal/bad_behavior_wrong_way_rate": float(bb_eval["wrong_way_side_engine_rate"]),
    }
    if summary.get("shaping_overall"):
        log_payload["causal/median_abs_shaping"] = float(summary["shaping_overall"]["median_abs_shaping"])
        log_payload["causal/shaping_active_fraction"] = float(summary["shaping_overall"]["mean_active_fraction"])

    # Panel 2 & Panel 3 causal health + plots from round 0 distillation / global graph
    if distill_r0 is not None:
        g4_m = distill_r0["g4"]["metrics"]
        log_payload.update(
            {
                "causal/knn_mse_tau_mean": float(g4_m["mse_tau_mean"]),
                "causal/knn_in_support_r2": float(g4_m.get("in_support_r2_tau_mean", g4_m["r2_tau_mean"])),
                "causal/knn_top_action_lcb": float(g4_m["top_action_agreement_lcb"]),
                "causal/calibration_coverage_95": float(g4_m["calibration_coverage_95"]),
                "causal/non_masked_fraction": float(g4_m["non_masked_fraction"]),
                "causal/on_policy_non_masked_fraction": float(g4_m.get("on_policy_non_masked_fraction", 0.0)),
            }
        )
        if distill_r0.get("g2b"):
            log_payload["causal/g2b_spearman"] = float(distill_r0["g2b"]["metrics"]["spearman_overall_non_noop"])
        if distill_r0.get("local_plot") and Path(distill_r0["local_plot"]).exists():
            log_payload["panel3/local_tau_landscape"] = wandb.Image(distill_r0["local_plot"])
        if distill_r0.get("global_plot") and Path(distill_r0["global_plot"]).exists():
            log_payload["panel3/global_causal_graph"] = wandb.Image(distill_r0["global_plot"])

    gg_meta_path = Path(f"/vol/s7/artifacts/global_graph_seed{seed}_r0.json")
    if gg_meta_path.exists():
        gg_m = json.loads(gg_meta_path.read_text(encoding="utf-8"))["gstab"]["metrics"]
        ref_c = gg_m["ref_graph_comparison"]
        log_payload.update(
            {
                "causal/shd_incl_self": int(ref_c["shd_incl_self"]),
                "causal/precision_incl_self": float(ref_c["precision_incl_self"]),
                "causal/recall_incl_self": float(ref_c["recall_incl_self"]),
                "causal/graph_density": float(ref_c["density_incl_self"]),
                "causal/bootstrap_jaccard": float(gg_m["bootstrap_jaccard"]["mean_jaccard"]),
            }
        )

    wandb.log(log_payload, step=int(summary["budget"]["total_steps"]))
    run.finish()

    full_result = {
        "run_id": run_id,
        "run_group": run_group,
        "config_name": config_name.upper(),
        "regime": regime.upper(),
        "k_rounds": k_eff,
        "seed": int(seed),
        "hyperparams": {
            "lr": float(cfg["ppo"]["lr"]),
            "lora_r": cfg.get("lora_r"),
            "shaping_lambda": cfg.get("shaping_lambda"),
        },
        "summary": summary,
        "bad_behavior": bb_eval,
        "rollout_path": str(rollout_path),
        "retention": retention,
        "learning_metrics": learn_metrics,
        "elapsed_sec": elapsed_sec,
    }
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.write_text(json.dumps(full_result, indent=2), encoding="utf-8")
    vol.commit()
    return full_result


@app.function(image=rl_image, cpu=2, memory=2048, timeout=300, volumes={"/vol": vol})
def save_s7_aggregate_volume_remote(rel_path: str, payload: dict[str, Any]) -> str:
    vol.reload()
    out = Path("/vol/s7") / rel_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    vol.commit()
    return str(out)
