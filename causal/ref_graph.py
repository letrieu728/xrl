"""Simulator ground-truth reference causal graph and tau_sim via Box2D interventions."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from causal.bridge_replication import FEATURES
from causal.replay import clone_by_replay, get_replay_spec_for_step

# Constants verified from installed gymnasium.envs.box2d.lunar_lander (v1.4.0)
FPS = 50.0
SCALE = 30.0
VIEWPORT_W = 600.0
VIEWPORT_H = 400.0
LEG_DOWN = 18.0
W = VIEWPORT_W / SCALE
H = VIEWPORT_H / SCALE


def set_lander_state(env: Any, target_obs6: np.ndarray) -> None:
    """Directly set continuous lander Box2D body attributes to match normalized obs[0:6].

    Translates and rotates attached leg bodies consistently with the lander hull
    so Box2D revolute joints do not generate artificial constraint impulses.
    """
    u = env.unwrapped
    lander = u.lander
    legs = u.legs

    x, y, vx, vy, theta, omega = [float(v) for v in target_obs6]
    new_px = x * (W / 2.0) + (W / 2.0)
    new_py = y * (H / 2.0) + (u.helipad_y + LEG_DOWN / SCALE)
    new_vx = vx * FPS / (W / 2.0)
    new_vy = vy * FPS / (H / 2.0)
    new_omega = omega * FPS / 20.0

    old_px, old_py = float(lander.position.x), float(lander.position.y)
    old_angle = float(lander.angle)
    dtheta = theta - old_angle
    cos_dt = math.cos(dtheta)
    sin_dt = math.sin(dtheta)

    lander.position = (new_px, new_py)
    lander.angle = theta
    lander.linearVelocity = (new_vx, new_vy)
    lander.angularVelocity = new_omega
    lander.awake = True

    for leg in legs:
        rx = float(leg.position.x) - old_px
        ry = float(leg.position.y) - old_py
        rot_rx = cos_dt * rx - sin_dt * ry
        rot_ry = sin_dt * rx + cos_dt * ry
        leg.position = (new_px + rot_rx, new_py + rot_ry)
        leg.angle = float(leg.angle) + dtheta
        leg.linearVelocity = (new_vx, new_vy)
        leg.angularVelocity = new_omega
        leg.awake = True


def _sample_airborne_indices(dataset: dict[str, np.ndarray], n_states: int, seed: int) -> np.ndarray:
    states = dataset["states_t"]
    airborne = (states[:, 6] < 0.5) & (states[:, 7] < 0.5) & (states[:, 1] > 0.10) & (np.abs(states[:, 0]) < 0.85)
    pool = np.flatnonzero(airborne)
    if len(pool) < n_states:
        pool = np.arange(len(states))
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(pool, size=min(n_states, len(pool)), replace=False))


def compute_reference_graph(
    dataset: dict[str, np.ndarray],
    env_t_cfg: dict[str, Any] | str | None = None,
    n_states: int = 100,
    r_noise: int = 10,
    delta_state: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Build simulator reference causal graph over 12 nodes via direct Box2D & action interventions.

    - State interventions: perturb continuous variable j in {0..5} (x, y, vx, vy, theta, omega)
      by +delta_state via Box2D body attributes, step once with action=2 (main engine, which
      activates thruster dispersion RNG), and measure |delta kappa_i| vs baseline step.
    - Action interventions: intervene on action a in {1, 2, 3} vs a=0 at unperturbed state.
    - Noise floor: std of kappa_i across ``r_noise`` stochastic continuations (action=2, varying
      cont_seed) so thruster dispersion noise is calibrated directly.
    - Edge j -> i if median(|effect_{j->i}|) > 3 * noise_std_i (with floor 1e-6).
    """
    indices = _sample_airborne_indices(dataset, n_states=n_states, seed=seed)
    n_nodes = len(FEATURES)

    # 1. Calibrate per-variable stochastic step noise std using R=r_noise continuations (action=2)
    noise_samples = np.zeros((len(indices), r_noise, 8), dtype=np.float64)
    base_next_a2 = np.zeros((len(indices), 8), dtype=np.float64)

    for s_idx, row_idx in enumerate(indices):
        ep_seed, prefix, expected_obs = get_replay_spec_for_step(dataset, int(row_idx))
        for r in range(r_noise):
            env, _ = clone_by_replay(
                ep_seed, prefix, cont_seed=10_000 + s_idx * 100 + r,
                env_mode="env_t_dense", env_t_cfg=env_t_cfg, expected_obs=expected_obs,
            )
            next_obs, _, _, _, _ = env.step(2)
            env.close()
            noise_samples[s_idx, r] = next_obs
        base_next_a2[s_idx] = np.median(noise_samples[s_idx], axis=0)

    noise_std_8 = np.maximum(np.mean(np.std(noise_samples, axis=1), axis=0), 1e-6)
    noise_std_12 = np.concatenate([noise_std_8, np.full(4, 1e-6)])

    effect_medians = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    adj = np.zeros((n_nodes, n_nodes), dtype=int)

    # 2. Continuous Box2D state variable interventions j in {0..5}
    for j in range(6):
        deltas = np.zeros((len(indices), 8), dtype=np.float64)
        for s_idx, row_idx in enumerate(indices):
            ep_seed, prefix, expected_obs = get_replay_spec_for_step(dataset, int(row_idx))
            cseed = 20_000 + s_idx
            env_base, obs0 = clone_by_replay(
                ep_seed, prefix, cont_seed=cseed,
                env_mode="env_t_dense", env_t_cfg=env_t_cfg, expected_obs=expected_obs,
            )
            obs_base, _, _, _, _ = env_base.step(2)
            env_base.close()

            env_pert, _ = clone_by_replay(
                ep_seed, prefix, cont_seed=cseed,
                env_mode="env_t_dense", env_t_cfg=env_t_cfg, expected_obs=expected_obs,
            )
            pert_state = np.array(obs0[:6], dtype=np.float64)
            pert_state[j] += delta_state
            set_lander_state(env_pert, pert_state)
            obs_pert, _, _, _, _ = env_pert.step(2)
            env_pert.close()

            deltas[s_idx] = np.abs(np.asarray(obs_pert, dtype=np.float64) - np.asarray(obs_base, dtype=np.float64))

        med = np.median(deltas, axis=0)
        effect_medians[j, :8] = med
        for i in range(8):
            if med[i] > 3.0 * noise_std_12[i]:
                adj[j, i] = 1

    # 3. Direct discrete action interventions (action a in {1, 2, 3} vs a=0)
    for act in (1, 2, 3):
        a_node = 8 + act
        deltas = np.zeros((len(indices), 8), dtype=np.float64)
        for s_idx, row_idx in enumerate(indices):
            ep_seed, prefix, expected_obs = get_replay_spec_for_step(dataset, int(row_idx))
            cseed = 30_000 + s_idx
            env0, _ = clone_by_replay(
                ep_seed, prefix, cont_seed=cseed,
                env_mode="env_t_dense", env_t_cfg=env_t_cfg, expected_obs=expected_obs,
            )
            obs0_next, _, _, _, _ = env0.step(0)
            env0.close()

            env_a, _ = clone_by_replay(
                ep_seed, prefix, cont_seed=cseed,
                env_mode="env_t_dense", env_t_cfg=env_t_cfg, expected_obs=expected_obs,
            )
            obsa_next, _, _, _, _ = env_a.step(act)
            env_a.close()
            deltas[s_idx] = np.abs(np.asarray(obsa_next, dtype=np.float64) - np.asarray(obs0_next, dtype=np.float64))

        med = np.median(deltas, axis=0)
        effect_medians[a_node, :8] = med
        for i in range(8):
            if med[i] > 3.0 * noise_std_12[i]:
                adj[a_node, i] = 1

    edges = [
        {"cause": FEATURES[j], "target": FEATURES[i], "cause_idx": int(j), "target_idx": int(i), "median_effect": float(effect_medians[j, i])}
        for j in range(n_nodes)
        for i in range(n_nodes)
        if adj[j, i] == 1
    ]

    return {
        "n_states_sampled": int(len(indices)),
        "r_noise": int(r_noise),
        "delta_state": float(delta_state),
        "note": "leg1 and leg2 (cols 6-7) are Box2D ground-contact flags and are not directly teleported in isolation.",
        "noise_std_per_state": {FEATURES[i]: float(noise_std_8[i]) for i in range(8)},
        "adjacency": adj.tolist(),
        "effect_medians": effect_medians.tolist(),
        "edges": edges,
        "n_edges": len(edges),
    }


def estimate_tau_sim(
    dataset: dict[str, np.ndarray],
    env_t_cfg: dict[str, Any] | str | None = None,
    n_states: int = 300,
    r_cont: int = 30,
    seed: int = 123,
) -> dict[str, np.ndarray]:
    """Estimate simulator ground truth tau_sim(kappa, a) = E[-|theta'(a)|] - E[-|theta'(0)|].

    Uses R=30 stochastic continuations per (state, action) across N=300 replayed states.
    """
    indices = _sample_airborne_indices(dataset, n_states=n_states, seed=seed)
    n = len(indices)
    states_eval = np.asarray(dataset["states_t"][indices], dtype=np.float32)
    tau_sim = np.zeros((n, 4), dtype=np.float32)
    tau_sim_std = np.zeros((n, 4), dtype=np.float32)

    for s_idx, row_idx in enumerate(indices):
        ep_seed, prefix, expected_obs = get_replay_spec_for_step(dataset, int(row_idx))
        neg_abs_theta = np.zeros((4, r_cont), dtype=np.float64)
        for r in range(r_cont):
            cseed = 50_000 + s_idx * 100 + r
            for act in range(4):
                env, _ = clone_by_replay(
                    ep_seed, prefix, cont_seed=cseed,
                    env_mode="env_t_dense", env_t_cfg=env_t_cfg, expected_obs=expected_obs,
                )
                next_obs, _, _, _, _ = env.step(act)
                env.close()
                neg_abs_theta[act, r] = -abs(float(next_obs[4]))

        diffs = neg_abs_theta - neg_abs_theta[0:1, :]
        tau_sim[s_idx] = np.mean(diffs, axis=1).astype(np.float32)
        tau_sim_std[s_idx] = np.std(diffs, axis=1).astype(np.float32)

    return {
        "row_indices": indices,
        "states": states_eval,
        "tau_sim": tau_sim,
        "tau_sim_std": tau_sim_std,
    }

