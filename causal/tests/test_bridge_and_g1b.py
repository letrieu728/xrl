"""Unit tests for Stage S3 bridge helpers, Gate G1b routing, and bad behavior detectors."""

from __future__ import annotations

import numpy as np

from causal.bridge_replication import (
    FEATURES,
    build_within_episode_pairs,
    compute_graph_summary,
    pairwise_jaccard,
)
from gates.g1b import evaluate_g1b
from scripts.freeze_bad_behavior import (
    detect_side_engine_low_alt_stable,
    detect_wrong_way_side_engine,
)


def test_within_episode_pairs_do_not_cross_episodes() -> None:
    states = np.arange(5 * 8, dtype=np.float64).reshape(5, 8)
    actions = np.array([0, 1, 2, 3, 0])
    ep_ids = np.array([0, 0, 0, 1, 1])

    rep_t, rep_tp1, pair_eps = build_within_episode_pairs(states, actions, ep_ids)
    # Valid pairs: (0->1), (1->2) in ep 0; (3->4) in ep 1. Pair (2->3) crosses episode boundary!
    assert rep_t.shape == (3, 12)
    assert rep_tp1.shape == (3, 12)
    assert np.array_equal(pair_eps, np.array([0, 0, 1]))
    assert np.allclose(rep_t[2, :8], states[3])
    assert np.allclose(rep_tp1[2, :8], states[4])


def test_graph_summary_and_g1b_routing() -> None:
    # Degenerate action: only 1 state cause ('angle' -> col 4) across action targets
    causes_deg = {i: [i] for i in range(len(FEATURES))}
    causes_deg[9] = [4, 9]
    summary_deg = compute_graph_summary(causes_deg)
    assert summary_deg["n_nodes"] == 12
    assert summary_deg["action_nodes_counted"] is True
    assert summary_deg["n_action_global_causes"] == 1

    # Non-degenerate: 2 state causes ('x'=0, 'angle'=4)
    causes_ok = {i: [i] for i in range(len(FEATURES))}
    causes_ok[9] = [0, 4, 9]
    summary_ok = compute_graph_summary(causes_ok)
    assert summary_ok["n_action_global_causes"] == 2

    g1b_deg = evaluate_g1b(summary_deg, summary_ok)
    assert g1b_deg["passed"] is True
    assert g1b_deg["routing"]["h4_diagnosis_mode"] == "global_graph_and_simulator_interventions"

    g1b_ok = evaluate_g1b(summary_ok, summary_ok)
    assert g1b_ok["routing"]["h4_diagnosis_mode"] == "local_and_global_plus_simulator"


def test_pairwise_jaccard() -> None:
    s1 = {(0, 1), (1, 2)}
    s2 = {(0, 1), (2, 3)}
    res = pairwise_jaccard([s1, s2])
    assert abs(res["mean_jaccard"] - (1.0 / 3.0)) < 1e-9


def test_bad_behavior_detectors() -> None:
    states = np.zeros((3, 8), dtype=np.float64)
    # Row 0: low y=0.2, small theta=0.02, small omega=0.02, leg_free -> side engine 1 is bad
    states[0, 1] = 0.2
    states[0, 4] = 0.02
    states[0, 5] = 0.02
    # Row 1: high y=0.8 -> not low alt
    states[1, 1] = 0.8
    # Row 2: tilted theta=0.25, action=3 -> wrong-way side engine
    states[2, 4] = 0.25

    actions = np.array([1, 1, 3])
    c1 = detect_side_engine_low_alt_stable(states, actions)
    c2 = detect_wrong_way_side_engine(states, actions)
    assert c1.tolist() == [True, False, False]
    assert c2.tolist() == [False, False, True]

