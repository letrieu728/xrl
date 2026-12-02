"""Unit tests for Stage S4 Box2D simulator interventions, reference graph, and tau_sim."""

from __future__ import annotations

import numpy as np

from causal.bridge_replication import FEATURES
from causal.ref_graph import compute_reference_graph, estimate_tau_sim, set_lander_state
from causal.replay import clone_by_replay, collect_dataset
from rl.ppo import ActorCritic


def test_set_lander_state_and_ref_graph_and_tau_sim() -> None:
    agent = ActorCritic()
    dataset = collect_dataset(agent=agent, n_steps=300, seed=100, env_mode="env_t_dense")

    # Verify set_lander_state maps normalized obs6 accurately back to Box2D attributes
    env, obs0 = clone_by_replay(
        int(dataset["ep_seeds"][0]), [], cont_seed=11, env_mode="env_t_dense"
    )
    target6 = np.array(obs0[:6], dtype=np.float64)
    target6[4] += 0.15  # perturb theta
    target6[5] -= 0.10  # perturb omega
    set_lander_state(env, target6)
    assert abs(float(env.unwrapped.lander.angle) - target6[4]) < 1e-6
    env.close()

    ref = compute_reference_graph(dataset, n_states=8, r_noise=4, delta_state=0.1, seed=7)
    adj = np.asarray(ref["adjacency"], dtype=int)
    assert adj.shape == (12, 12)
    # Sanity physics check: theta (4) -> theta (4), omega (5) -> angle (4) & omega (5)
    assert adj[4, 4] == 1
    assert adj[5, 4] == 1
    assert adj[5, 5] == 1
    # Main engine (col 10) -> vy (3); side engines (9, 11) -> omega (5)
    assert adj[10, 3] == 1
    assert adj[9, 5] == 1 or adj[11, 5] == 1
    assert ref["n_edges"] == len(ref["edges"])

    tau_res = estimate_tau_sim(dataset, n_states=4, r_cont=5, seed=9)
    assert tau_res["tau_sim"].shape == (4, 4)
    assert np.all(tau_res["tau_sim"][:, 0] == 0.0)
    assert len(FEATURES) == 12

