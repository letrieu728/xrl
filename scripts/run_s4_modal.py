"""Modal Stage S4 runner: collect replayable pi0 dataset, compute ref_graph & tau_sim (N=300, R=30)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal
import numpy as np

from modal_app.images import get_volume, rl_image

app = modal.App("causalxrl-s4-sim-reference")
vol = get_volume()


@app.function(
    image=rl_image,
    cpu=4,
    memory=4096,
    timeout=900,
    volumes={"/vol": vol},
)
def prepare_replayable_dataset_remote(
    seed: int, env_t_cfg: dict[str, Any], n_steps: int = 20_000
) -> str:
    """Collect a replayable behavior-policy dataset (with ep_seeds/ep_actions) for S4 reference."""
    import torch

    from causal.replay import collect_dataset
    from rl.ppo import ActorCritic

    vol.reload()
    out_npz = Path(f"/vol/s4/pi0_seed{seed}_replayable_{n_steps}.npz")
    ckpt = Path(f"/vol/s2/pi0_seed{seed}/model.pt")
    agent = ActorCritic()
    agent.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    agent.eval()

    collect_dataset(
        agent=agent,
        n_steps=n_steps,
        seed=seed,
        env_mode="env_t_dense",
        env_t_cfg=env_t_cfg,
        eps_b=0.3,
        out_npz=out_npz,
    )
    vol.commit()
    return str(out_npz)


@app.function(
    image=rl_image,
    cpu=4,
    memory=4096,
    timeout=1800,
    volumes={"/vol": vol},
)
def compute_ref_graph_remote(
    npz_path: str, env_t_cfg: dict[str, Any], n_states: int = 200, r_noise: int = 10
) -> dict[str, Any]:
    from causal.ref_graph import compute_reference_graph

    vol.reload()
    dataset = dict(np.load(npz_path))
    ref = compute_reference_graph(
        dataset=dataset,
        env_t_cfg=env_t_cfg,
        n_states=n_states,
        r_noise=r_noise,
        delta_state=0.1,
        seed=42,
    )
    out_json = Path("/vol/s4/ref_graph.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(ref, indent=2), encoding="utf-8")
    vol.commit()
    return ref


@app.function(
    image=rl_image,
    cpu=4,
    memory=4096,
    timeout=1800,
    volumes={"/vol": vol},
)
def estimate_tau_sim_chunk_remote(
    npz_path: str,
    env_t_cfg: dict[str, Any],
    row_indices: list[int],
    chunk_id: int,
    r_cont: int = 30,
) -> dict[str, Any]:
    """Estimate tau_sim(kappa, a) with R=30 stochastic continuations on a chunk of states."""
    from causal.ref_graph import clone_by_replay, get_replay_spec_for_step

    vol.reload()
    dataset = dict(np.load(npz_path))
    n = len(row_indices)
    states_eval = np.asarray(dataset["states_t"][row_indices], dtype=np.float32)
    tau_sim = np.zeros((n, 4), dtype=np.float32)
    tau_sim_std = np.zeros((n, 4), dtype=np.float32)

    for local_i, row_idx in enumerate(row_indices):
        ep_seed, prefix, expected_obs = get_replay_spec_for_step(dataset, int(row_idx))
        neg_abs_theta = np.zeros((4, r_cont), dtype=np.float64)
        for r in range(r_cont):
            cseed = 50_000 + (chunk_id * 1000 + local_i) * 100 + r
            for act in range(4):
                env, _ = clone_by_replay(
                    ep_seed,
                    prefix,
                    cont_seed=cseed,
                    env_mode="env_t_dense",
                    env_t_cfg=env_t_cfg,
                    expected_obs=expected_obs,
                )
                next_obs, _, _, _, _ = env.step(act)
                env.close()
                neg_abs_theta[act, r] = -abs(float(next_obs[4]))

        diffs = neg_abs_theta - neg_abs_theta[0:1, :]
        tau_sim[local_i] = np.mean(diffs, axis=1).astype(np.float32)
        tau_sim_std[local_i] = np.std(diffs, axis=1).astype(np.float32)

    return {
        "chunk_id": chunk_id,
        "row_indices": row_indices,
        "states": states_eval.tolist(),
        "tau_sim": tau_sim.tolist(),
        "tau_sim_std": tau_sim_std.tolist(),
    }


@app.function(
    image=rl_image,
    cpu=2,
    memory=2048,
    timeout=300,
    volumes={"/vol": vol},
)
def sample_airborne_indices_remote(
    npz_path: str, n_states: int = 300, seed: int = 123
) -> list[int]:
    from causal.ref_graph import _sample_airborne_indices

    vol.reload()
    dataset = dict(np.load(npz_path))
    return [int(x) for x in _sample_airborne_indices(dataset, n_states=n_states, seed=seed)]


@app.function(
    image=rl_image,
    cpu=2,
    memory=2048,
    timeout=300,
    volumes={"/vol": vol},
)
def save_tau_sim_volume_remote(
    row_indices: list[int],
    states: list[list[float]],
    tau_sim: list[list[float]],
    tau_sim_std: list[list[float]],
    npz_path: str,
) -> str:
    out_path = Path("/vol/s4/tau_sim_300x30.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        source_npz=np.array(npz_path),
        row_indices=np.asarray(row_indices, dtype=np.int64),
        states=np.asarray(states, dtype=np.float32),
        tau_sim=np.asarray(tau_sim, dtype=np.float32),
        tau_sim_std=np.asarray(tau_sim_std, dtype=np.float32),
    )
    vol.commit()
    return str(out_path)


@app.local_entrypoint()
def main(seed: int = 100, n_states_tau: int = 300, r_cont: int = 30, n_chunks: int = 10) -> None:
    import yaml

    env_t_yaml = yaml.safe_load(Path("configs/env_t.yaml").read_text(encoding="utf-8"))
    env_t_cfg = {
        "env_id": env_t_yaml["env_id"],
        "enable_wind": bool(env_t_yaml["enable_wind"]),
        "wind_power": float(env_t_yaml["wind_power"]),
        "turbulence_power": float(env_t_yaml["turbulence_power"]),
    }

    print("[S4] Preparing replayable dataset on Modal...")
    npz_path = prepare_replayable_dataset_remote.remote(seed, env_t_cfg, 20_000)

    print("[S4] Sampling 300 airborne states and launching ref_graph + parallel tau_sim...")
    sampled_rows = sample_airborne_indices_remote.remote(npz_path, n_states_tau, 123)
    chunks = [sampled_rows[i::n_chunks] for i in range(n_chunks)]

    ref_call = compute_ref_graph_remote.spawn(npz_path, env_t_cfg, 200, 10)
    tau_chunks = list(
        estimate_tau_sim_chunk_remote.starmap(
            [(npz_path, env_t_cfg, chunk, cid, r_cont) for cid, chunk in enumerate(chunks)]
        )
    )
    ref_graph = ref_call.get()

    all_rows, all_states, all_tau, all_tau_std = [], [], [], []
    for ch in tau_chunks:
        all_rows.extend(ch["row_indices"])
        all_states.extend(ch["states"])
        all_tau.extend(ch["tau_sim"])
        all_tau_std.extend(ch["tau_sim_std"])

    tau_vol_path = save_tau_sim_volume_remote.remote(
        all_rows, all_states, all_tau, all_tau_std, npz_path
    )

    np.savez_compressed(
        "runs/s4_tau_sim.npz",
        row_indices=np.asarray(all_rows, dtype=np.int64),
        states=np.asarray(all_states, dtype=np.float32),
        tau_sim=np.asarray(all_tau, dtype=np.float32),
        tau_sim_std=np.asarray(all_tau_std, dtype=np.float32),
    )
    tau_arr = np.asarray(all_tau, dtype=np.float32)
    summary = {
        "source_npz": npz_path,
        "tau_sim_volume_npz": tau_vol_path,
        "ref_graph": ref_graph,
        "tau_sim_summary": {
            "n_states": int(tau_arr.shape[0]),
            "r_cont": int(r_cont),
            "mean_tau_per_action": [float(x) for x in np.mean(tau_arr, axis=0)],
            "std_tau_per_action": [float(x) for x in np.std(tau_arr, axis=0)],
        },
    }
    Path("runs/s4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[S4] Done! ref_graph edges={ref_graph['n_edges']}, "
        f"tau_sim mean={summary['tau_sim_summary']['mean_tau_per_action']}"
    )

