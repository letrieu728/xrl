"""Modal Stage S3 runner: pi0 diagnostics with fixed cxrl, Gate G1b, and bad_behavior.yaml."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

from causal.bridge_replication import (
    FEATURES,
    compute_graph_summary,
    edge_set_from_causes,
    pairwise_jaccard,
)
from gates.g1b import evaluate_g1b
from modal_app.images import get_volume, r_image, rl_image
from scripts.freeze_bad_behavior import summarize_bad_behaviors, write_bad_behavior_yaml

app = modal.App("causalxrl-s3-bridge-diagnostics")
vol = get_volume()


@app.function(
    image=rl_image,
    cpu=4,
    memory=4096,
    timeout=900,
    volumes={"/vol": vol},
)
def collect_pi0_rollouts_remote(
    seed: int,
    mode: str,
    env_t_cfg: dict[str, Any] | None,
    n_episodes: int = 200,
) -> dict[str, Any]:
    """Collect 200 episodes of deterministic pi0 rollouts on Env-N or Env-T."""
    import numpy as np
    import torch

    from envs.lunar_env import make_lunar_env
    from rl.ppo import ActorCritic

    vol.reload()
    ckpt = Path(f"/vol/s2/pi0_seed{seed}/model.pt")
    agent = ActorCritic()
    agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    agent.eval()

    env = make_lunar_env(mode=mode, env_t_cfg=env_t_cfg)
    states, actions, rewards, ep_ids = [], [], [], []
    ep_returns, ep_success = [], []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=50_000 + ep)
        done = False
        ep_ret = 0.0
        last_r = 0.0
        terminated = False
        while not done:
            act = agent.act_deterministic(obs)
            next_obs, r, terminated, truncated, _info = env.step(act)
            states.append(obs)
            actions.append(act)
            rewards.append(float(r))
            ep_ids.append(ep)
            ep_ret += float(r)
            last_r = float(r)
            obs = next_obs
            done = terminated or truncated
        ep_returns.append(ep_ret)
        ep_success.append(bool(terminated and last_r >= 100.0))

    env.close()

    out_dir = Path("/vol/s3")
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = "env_n" if mode == "eval_n" else "env_t"
    out_npz = out_dir / f"pi0_seed{seed}_{tag}_200ep.npz"
    np.savez_compressed(
        out_npz,
        states=np.asarray(states, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.int64),
        rewards=np.asarray(rewards, dtype=np.float32),
        episode_ids=np.asarray(ep_ids, dtype=np.int64),
        episode_returns=np.asarray(ep_returns, dtype=np.float64),
        episode_success=np.asarray(ep_success, dtype=bool),
    )
    vol.commit()
    return {
        "mode": mode,
        "npz_path": str(out_npz),
        "n_transitions": len(states),
        "n_episodes": n_episodes,
        "mean_return": float(np.mean(ep_returns)),
        "success_rate": float(np.mean(ep_success)),
    }


@app.function(
    image=rl_image,
    cpu=2,
    memory=2048,
    timeout=300,
    volumes={"/vol": vol},
)
def propose_bad_behavior_remote(env_n_npz: str, env_t_npz: str) -> dict[str, Any]:
    vol.reload()
    return summarize_bad_behaviors(Path(env_n_npz), Path(env_t_npz))


@app.function(
    image=r_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    retries=1,
    volumes={"/vol": vol},
)
def fit_cxrl_single_target_remote(
    npz_path: str,
    target_idx: int,
    seed: int = 99,
) -> dict[str, Any]:
    """Run Algorithm 1 (method='hte') on one DBN target in an isolated Modal container."""
    import time

    import numpy as np
    import rpy2.robjects.numpy2ri as numpy2ri

    from causal.bridge_replication import (
        FEATURES,
        build_within_episode_pairs,
        fit_cxrl_target_hte,
    )

    numpy2ri.activate()
    vol.reload()
    d = np.load(npz_path)
    replay_t, replay_tp1, _pair_eps = build_within_episode_pairs(
        d["states"], d["actions"], d["episode_ids"]
    )
    t0 = time.perf_counter()
    res = fit_cxrl_target_hte(replay_t, replay_tp1[:, target_idx], seed=seed)
    elapsed = time.perf_counter() - t0
    return {
        "npz_path": npz_path,
        "target_idx": target_idx,
        "target_name": FEATURES[target_idx],
        "causes": [int(c) for c in res["causes"]],
        "cause_names": [FEATURES[c] for c in res["causes"]],
        "method": "hte",
        "elapsed_seconds": float(elapsed),
    }


@app.function(
    image=r_image,
    cpu=4,
    memory=8192,
    timeout=3600,
    retries=1,
    volumes={"/vol": vol},
)
def compute_fidelity_remote(npz_path: str, seed: int = 99) -> dict[str, Any]:
    import numpy as np
    import rpy2.robjects.numpy2ri as numpy2ri

    from causal.bridge_replication import build_within_episode_pairs, compute_local_fidelity

    numpy2ri.activate()
    vol.reload()
    d = np.load(npz_path)
    replay_t, replay_tp1, _ = build_within_episode_pairs(
        d["states"], d["actions"], d["episode_ids"]
    )
    return compute_local_fidelity(replay_t, replay_tp1, seed=seed)


@app.function(
    image=r_image,
    cpu=4,
    memory=8192,
    timeout=1800,
    retries=1,
    volumes={"/vol": vol},
)
def bootstrap_graph_resample_remote(
    npz_path: str,
    boot_id: int,
    frac: float = 0.8,
    max_rows: int = 12000,
) -> list[tuple[int, int]]:
    """Fit 12-target DBN on an 80%-episode bootstrap resample (subsampled to max_rows for tractability)."""
    import numpy as np
    import rpy2.robjects as ro
    import rpy2.robjects.numpy2ri as numpy2ri

    from causal.bridge_replication import (
        FEATURES,
        build_within_episode_pairs,
        fit_cxrl_target_hte,
    )

    numpy2ri.activate()
    vol.reload()
    d = np.load(npz_path)
    replay_t, replay_tp1, pair_eps = build_within_episode_pairs(
        d["states"], d["actions"], d["episode_ids"]
    )
    rng = np.random.default_rng(1000 + boot_id)
    unique_eps = np.unique(pair_eps)
    chosen_eps = rng.choice(unique_eps, size=max(1, int(round(frac * len(unique_eps)))), replace=False)
    mask = np.isin(pair_eps, chosen_eps)
    idx = np.flatnonzero(mask)
    if len(idx) > max_rows:
        idx = np.sort(rng.choice(idx, size=max_rows, replace=False))

    rt = replay_t[idx]
    rtp1 = replay_tp1[idx]
    edges: list[tuple[int, int]] = []
    for tgt in range(len(FEATURES)):
        res = fit_cxrl_target_hte(rt, rtp1[:, tgt], seed=2000 + boot_id * 20 + tgt)
        for c in res["causes"]:
            edges.append((int(c), int(tgt)))
        del res
        ro.r("gc(verbose=FALSE)")
    return edges


@app.function(
    image=rl_image,
    cpu=2,
    memory=2048,
    timeout=300,
    volumes={"/vol": vol},
)
def check_existing_rollout_remote(seed: int, mode: str) -> dict[str, Any] | None:
    """Return saved S3 rollout metadata from Volume if already collected."""
    import numpy as np

    vol.reload()
    tag = "env_n" if mode == "eval_n" else "env_t"
    npz_path = Path(f"/vol/s3/pi0_seed{seed}_{tag}_200ep.npz")
    if not npz_path.exists():
        return None
    d = np.load(npz_path)
    return {
        "mode": mode,
        "npz_path": str(npz_path),
        "n_transitions": int(d["states"].shape[0]),
        "n_episodes": int(d["episode_returns"].shape[0]),
        "mean_return": float(np.mean(d["episode_returns"])),
        "success_rate": float(np.mean(d["episode_success"])),
    }


@app.local_entrypoint()
def main(
    seed: int = 100,
    n_boot: int = 20,
    smoke_one_target: bool = False,
    reuse_rollouts: bool = True,
) -> None:
    import yaml

    env_t_yaml = yaml.safe_load(Path("configs/env_t.yaml").read_text(encoding="utf-8"))
    env_t_cfg = {
        "env_id": env_t_yaml["env_id"],
        "enable_wind": bool(env_t_yaml["enable_wind"]),
        "wind_power": float(env_t_yaml["wind_power"]),
        "turbulence_power": float(env_t_yaml["turbulence_power"]),
    }

    roll_n = check_existing_rollout_remote.remote(seed, "eval_n") if reuse_rollouts else None
    roll_t = check_existing_rollout_remote.remote(seed, "eval_t") if reuse_rollouts else None

    if roll_n is None or roll_t is None:
        print(f"[S3] Collecting 200-ep pi0 (seed={seed}) rollouts on Env-N and Env-T...")
        roll_n, roll_t = list(
            collect_pi0_rollouts_remote.starmap(
                [(seed, "eval_n", None, 200), (seed, "eval_t", env_t_cfg, 200)]
            )
        )
    else:
        print(f"[S3] Reusing saved rollouts: Env-N ({roll_n['n_transitions']} steps), Env-T ({roll_t['n_transitions']} steps)")

    if smoke_one_target:
        print("[S3 Smoke] Running single target (target_idx=4 'angle') on Env-T...")
        one_res = fit_cxrl_single_target_remote.remote(roll_t["npz_path"], 4, 99)
        print(json.dumps(one_res, indent=2))
        return

    print("[S3] Proposing candidate bad behaviors...")
    bb_summary = propose_bad_behavior_remote.remote(roll_n["npz_path"], roll_t["npz_path"])
    write_bad_behavior_yaml(bb_summary, Path("configs/bad_behavior.yaml"))

    print("[S3] Running 12-target fixed cxrl (method='hte') on Env-N and Env-T in parallel...")
    target_args = [(roll_n["npz_path"], t, 99) for t in range(len(FEATURES))] + [
        (roll_t["npz_path"], t, 99) for t in range(len(FEATURES))
    ]
    target_results = list(fit_cxrl_single_target_remote.starmap(target_args))
    causes_n = {r["target_idx"]: r["causes"] for r in target_results[: len(FEATURES)]}
    causes_t = {r["target_idx"]: r["causes"] for r in target_results[len(FEATURES) :]}

    graph_n = compute_graph_summary(causes_n)
    graph_t = compute_graph_summary(causes_t)

    print("[S3] Computing local-model fidelity on valid rows (Env-N and Env-T)...")
    fid_n, fid_t = list(
        compute_fidelity_remote.starmap([(roll_n["npz_path"], 99), (roll_t["npz_path"], 99)])
    )

    print(f"[S3] Running B={n_boot} bootstrap stability (80% episode resamples) on Env-N and Env-T...")
    boot_args_n = [(roll_n["npz_path"], b) for b in range(n_boot)]
    boot_args_t = [(roll_t["npz_path"], b) for b in range(n_boot)]
    boot_edges_n = [set(map(tuple, e)) for e in bootstrap_graph_resample_remote.starmap(boot_args_n)]
    boot_edges_t = [set(map(tuple, e)) for e in bootstrap_graph_resample_remote.starmap(boot_args_t)]
    jac_n = pairwise_jaccard(boot_edges_n)
    jac_t = pairwise_jaccard(boot_edges_t)

    g1b = evaluate_g1b(graph_n, graph_t)
    s3_report = {
        "seed": seed,
        "method": "hte (Algorithm 1 HTE clustering, explicitly specified)",
        "counterfactual_used": False,
        "env_n": {
            "rollout": roll_n,
            "graph": graph_n,
            "targets": target_results[: len(FEATURES)],
            "fidelity": fid_n,
            "bootstrap_stability": jac_n,
        },
        "env_t": {
            "rollout": roll_t,
            "graph": graph_t,
            "targets": target_results[len(FEATURES) :],
            "fidelity": fid_t,
            "bootstrap_stability": jac_t,
        },
        "bad_behavior_candidates": bb_summary,
    }

    Path("runs/s3_diagnostics.json").write_text(json.dumps(s3_report, indent=2), encoding="utf-8")
    g1b_path = Path("runs/gates/g1b.json")
    g1b_path.parent.mkdir(parents=True, exist_ok=True)
    g1b_path.write_text(json.dumps(g1b, indent=2), encoding="utf-8")
    print("[S3] Gate G1b result:")
    print(json.dumps(g1b, indent=2))

