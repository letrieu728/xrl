"""Unit tests for batch ShapingHook, CausalAuxLoss, adapters, and eval reward isolation."""

from __future__ import annotations

import numpy as np
import torch

from causal.novelty import NoveltyDetector
from rl.aux_loss import CausalAuxLoss
from rl.evaluate import evaluate_policy
from rl.ppo import ActorCritic
from rl.shaping import ShapingHook, ShuffledCausalAdapter
from surrogate.knn import fit_knn_surrogate


def _make_dummy_knn_and_novelty(seed: int = 100):
    rng = np.random.default_rng(seed)
    states = rng.normal(loc=0.0, scale=1.0, size=(600, 8)).astype(np.float32)
    tau_mean = np.zeros((600, 4), dtype=np.float32)
    tau_mean[:, 1] = -0.01 * states[:, 4]
    tau_mean[:, 2] = 0.001 * states[:, 3]
    tau_mean[:, 3] = 0.01 * states[:, 4]
    tau_std = np.full((600, 4), 0.0005, dtype=np.float32)
    tau_std[:, 0] = 0.0

    nov = NoveltyDetector(k=10, percentile=95.0).fit(states)
    mask = nov.is_in_support(states)
    knn = fit_knn_surrogate(states, tau_mean, tau_std, in_support_mask=mask, k=10, seed=seed)["knn"]
    return states, nov, knn


def test_shaping_zero_when_masked_and_zero_action_mean_centering() -> None:
    states, nov, knn = _make_dummy_knn_and_novelty()
    hook = ShapingHook(causal_model=knn, novelty=nov, lam=0.1, clip_c=3.0, decay_start=0.8)

    # Mix in-support states and extreme OOD states that MUST be masked (mask == False)
    in_sup = states[:8]
    ood = np.full((8, 8), 50.0, dtype=np.float32)
    mixed = np.vstack([in_sup, ood])

    z_unclipped, z_clipped, mask, _tau = hook.compute_z(mixed)
    assert np.any(mask[:8])
    assert not np.any(mask[8:])

    # Zero action-mean centering of unclipped z on supported states
    sup_z = z_unclipped[mask]
    assert np.allclose(np.mean(sup_z, axis=-1), 0.0, atol=1e-5)

    # Verify batch shape, clip [-3, 3], raw_rewards immutability, and exact 0 when mask==False
    obs_t = torch.from_numpy(mixed).reshape(4, 4, 8)
    actions_t = torch.tensor([[1, 2, 3, 0], [0, 1, 2, 3], [1, 3, 1, 3], [2, 2, 2, 2]], dtype=torch.long)
    raw_r = torch.full((4, 4), -0.5, dtype=torch.float32)
    raw_r_orig = raw_r.clone()

    shaped, stats = hook.shape_batch(obs_t, actions_t, raw_r, phase_progress=0.5)
    assert torch.equal(raw_r, raw_r_orig), "raw_rewards must not be modified in-place"

    delta = (shaped - raw_r).reshape(-1).numpy()
    assert np.all(delta[~mask] == 0.0), "masked-out states must receive strictly 0 shaping"
    assert np.max(np.abs(delta)) <= 0.1 * 3.0 + 1e-6
    assert abs(stats["shaping/lambda_t"] - 0.1) < 1e-6


def test_shaping_linear_decay_last_20_percent() -> None:
    states, nov, knn = _make_dummy_knn_and_novelty()
    hook = ShapingHook(causal_model=knn, novelty=nov, lam=0.2, clip_c=3.0, decay_start=0.8)

    assert abs(hook.current_lambda(0.0) - 0.2) < 1e-7
    assert abs(hook.current_lambda(0.8) - 0.2) < 1e-7
    assert abs(hook.current_lambda(0.9) - 0.1) < 1e-6
    assert abs(hook.current_lambda(1.0) - 0.0) < 1e-7


def test_c6_shuffled_adapter_and_c8_aux_loss() -> None:
    states, nov, knn = _make_dummy_knn_and_novelty()
    c6 = ShuffledCausalAdapter(knn, seed=100)
    p_orig = knn.predict(states[:20])["tau_tilde"]
    p_shuf = c6.predict(states[:20])["tau_tilde"]
    assert np.all(p_shuf[:, 0] == 0.0)
    assert not np.allclose(p_orig[:, 1], p_shuf[:, 1])

    agent = ActorCritic()
    pi0_ref = ActorCritic()
    pi0_ref.load_state_dict(agent.state_dict())

    hook = ShapingHook(causal_model=knn, novelty=nov, lam=0.1, clip_c=3.0)
    aux = CausalAuxLoss(shaping_hook=hook, beta=0.05, alpha_h=0.01, alpha_kl=0.1)

    obs = torch.from_numpy(states[:16])
    _, _, entropy, _, logits = agent.get_action_and_value(obs)
    aux_term, info = aux(agent=agent, pi0_ref=pi0_ref, obs=obs, logits=logits, entropy=entropy)
    assert torch.isfinite(aux_term)
    assert abs(info["aux/kl_pi_pi0"]) < 1e-6

    # Cached rollout lookup must match uncached evaluation identically and avoid extra compute_z calls
    calls = {"n": 0}
    orig_compute_z = hook.compute_z

    def _counted_compute_z(obs_np):
        calls["n"] += 1
        return orig_compute_z(obs_np)

    hook.compute_z = _counted_compute_z  # type: ignore[method-assign]
    actions_dummy = torch.zeros(16, dtype=torch.long)
    raw_dummy = torch.zeros(16, dtype=torch.float32)
    hook.shape_batch(obs, actions_dummy, raw_dummy, phase_progress=0.5)
    assert calls["n"] == 1

    cache = aux.prepare_rollout_cache(b_obs=obs, pi0_ref=pi0_ref)
    assert calls["n"] == 1, "prepare_rollout_cache must reuse shape_batch output without extra kNN calls"
    aux_cached, info_cached = aux(
        agent=agent,
        pi0_ref=pi0_ref,
        obs=obs,
        logits=logits,
        entropy=entropy,
        z_mb=cache["z_t"],
        mask_mb=cache["mask_t"],
        log_probs0_mb=cache["log_probs0"],
    )
    assert calls["n"] == 1
    assert torch.allclose(aux_term, aux_cached, atol=1e-7)
    for k in info:
        assert abs(info[k] - info_cached[k]) < 1e-7

    aux_term.backward()
    assert any(p.grad is not None for p in agent.actor_head.parameters())


def test_eval_reward_isolation() -> None:
    """evaluate_policy must report unwrapped original LunarLander returns cleanly."""
    agent = ActorCritic()
    res = evaluate_policy(agent, mode="eval_n", n_episodes=2, seed_offset=45_000)
    assert "mean_return_original" in res
    assert np.isfinite(res["mean_return_original"])


def test_g5_gate_thresholds() -> None:
    from gates.g5 import evaluate_g5

    c1_runs = [
        {"seed": 100, "final_eval_env_t": {"mean_return_original": 120.0, "success_landed_rate": 0.45}},
        {"seed": 101, "final_eval_env_t": {"mean_return_original": 130.0, "success_landed_rate": 0.48}},
    ]
    c4_ok = [
        {
            "seed": 100,
            "final_eval_env_t": {"mean_return_original": 150.0, "success_landed_rate": 0.55},
            "shaping_overall": {"median_abs_shaping": 0.12},
        },
        {
            "seed": 101,
            "final_eval_env_t": {"mean_return_original": 160.0, "success_landed_rate": 0.58},
            "shaping_overall": {"median_abs_shaping": 0.15},
        },
    ]
    g5_ok = evaluate_g5(c1_runs, c4_ok, recommended_lambda=0.1)
    assert g5_ok["passed"] is True

    c4_high = [
        dict(c4_ok[0], shaping_overall={"median_abs_shaping": 0.35}),
        c4_ok[1],
    ]
    g5_fail = evaluate_g5(c1_runs, c4_high, recommended_lambda=0.25)
    assert g5_fail["passed"] is False

