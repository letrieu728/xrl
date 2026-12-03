"""Acceptance tests for Stage S1 (LunarLander environments and wrappers)."""

from __future__ import annotations

import numpy as np

from envs import EvalWrapper, FaultWrapper, SparseLunarWrapper, make_lunar_env


def pd_heuristic_policy(state: np.ndarray) -> int:
    """PD controller from the replication repository (muc3/scripts/lunarlander_collect.py)."""
    x, y, vx, vy, angle, angular_velocity, left_contact, right_contact = state
    target_angle = np.clip(0.5 * x + vx, -0.4, 0.4)
    target_y = 0.55 * abs(x)
    angle_control = 0.5 * (target_angle - angle) - angular_velocity
    hover_control = 0.5 * (target_y - y) - 0.5 * vy
    if left_contact or right_contact:
        angle_control = 0.0
        hover_control = -0.5 * vy
    if hover_control > abs(angle_control) and hover_control > 0.05:
        return 2
    if angle_control < -0.05:
        return 3
    if angle_control > 0.05:
        return 1
    return 0


def _fuel_cost(action: int) -> float:
    if action == 2:
        return -0.30
    if action in (1, 3):
        return -0.03
    return 0.0


def test_sparse_reward_cancels_shaping_random_and_heuristic() -> None:
    """Over random and heuristic episodes, sum(r_sparse) == terminal_reward + fuel_costs."""
    env = make_lunar_env("env_t_sparse")
    rng = np.random.default_rng(2026)

    max_err = 0.0
    saw_landed = False
    saw_crash = False

    # 25 random episodes + 25 PD-heuristic episodes
    for ep in range(50):
        obs, _ = env.reset(seed=1000 + ep)
        sparse_rewards = []
        nonterminal_fuel = 0.0
        terminal_bonus = 0.0
        done = False
        use_heuristic = ep >= 25
        while not done:
            action = pd_heuristic_policy(obs) if use_heuristic else int(rng.integers(0, 4))
            obs, r_sparse, terminated, truncated, info = env.step(action)
            sparse_rewards.append(r_sparse)
            if terminated:
                orig = info["original_reward"]
                assert orig in (100.0, -100.0), f"Unexpected terminal reward: {orig}"
                terminal_bonus = orig
                if orig >= 100.0:
                    saw_landed = True
                else:
                    saw_crash = True
            else:
                nonterminal_fuel += _fuel_cost(action)
            done = terminated or truncated

        expected_sum = terminal_bonus + nonterminal_fuel
        err = abs(sum(sparse_rewards) - expected_sum)
        max_err = max(max_err, err)
        # Discrepancy comes solely from float32 obs vs float64 internal state in LunarLander.step
        assert err < 1e-2, f"Episode {ep} sparse cancellation mismatch: err={err}"

    env.close()
    assert saw_landed, "Expected at least one +100 landing in heuristic rollouts."
    assert saw_crash, "Expected at least one -100 crash in random rollouts."
    assert max_err < 1e-2
    print(f"50-episode sparse cancellation max_abs_diff = {max_err:.6e}")


def test_terminal_override_step_unmodified() -> None:
    """On terminal steps (crash -100 or landing +100), r_sparse == raw reward unchanged."""
    from envs.sparse_wrapper import compute_potential

    env = make_lunar_env("env_t_sparse")
    checked_crash = False
    checked_landing = False

    # 1. Forced crash (repeatedly fire left engine to go out-of-bounds or hit ground)
    obs, _ = env.reset(seed=101)
    prev_s = compute_potential(obs)
    for _ in range(1000):
        obs, r_sparse, terminated, truncated, info = env.step(1)
        curr_s = compute_potential(obs)
        if terminated:
            orig = info["original_reward"]
            assert orig == -100.0
            assert abs(curr_s - prev_s) > 1e-3, "Expected non-zero potential delta at crash."
            assert r_sparse == orig, f"Terminal reward modified: {r_sparse} != {orig}"
            assert r_sparse != orig - (curr_s - prev_s)
            checked_crash = True
            break
        prev_s = curr_s
        if truncated:
            break

    # 2. Forced landing via PD heuristic
    obs, _ = env.reset(seed=5)
    prev_s = compute_potential(obs)
    for _ in range(1000):
        obs, r_sparse, terminated, truncated, info = env.step(pd_heuristic_policy(obs))
        curr_s = compute_potential(obs)
        if terminated:
            orig = info["original_reward"]
            if orig == 100.0:
                assert r_sparse == orig, f"Terminal landing reward modified: {r_sparse} != {orig}"
                checked_landing = True
            break
        prev_s = curr_s
        if truncated:
            break

    env.close()
    assert checked_crash, "Did not observe crash termination."
    assert checked_landing, "Did not observe +100 landing termination."


def test_wrappers_preserve_dynamics() -> None:
    """SparseLunarWrapper and EvalWrapper must not alter observations or termination."""
    for seed in (0, 1, 7, 42):
        rng = np.random.default_rng(100 + seed)
        actions = rng.integers(0, 4, size=150).tolist()

        env_raw = make_lunar_env("env_t_dense")
        env_sparse = make_lunar_env("env_t_sparse")
        env_eval = make_lunar_env("eval_t")

        obs_r, _ = env_raw.reset(seed=seed)
        obs_s, _ = env_sparse.reset(seed=seed)
        obs_e, _ = env_eval.reset(seed=seed)

        assert np.array_equal(obs_r, obs_s)
        assert np.array_equal(obs_r, obs_e)

        for a in actions:
            obs_r, rew_r, term_r, trunc_r, _ = env_raw.step(int(a))
            obs_s, _rew_s, term_s, trunc_s, info_s = env_sparse.step(int(a))
            obs_e, rew_e, term_e, trunc_e, _ = env_eval.step(int(a))

            assert np.array_equal(obs_r, obs_s)
            assert np.array_equal(obs_r, obs_e)
            assert term_r == term_s == term_e
            assert trunc_r == trunc_s == trunc_e
            assert rew_r == rew_e == info_s["original_reward"]
            if term_r or trunc_r:
                break

        env_raw.close()
        env_sparse.close()
        env_eval.close()


def test_np_random_setter_replay_determinism() -> None:
    """Verify env.unwrapped.np_random setter works for deterministic replay continuations."""
    env_a = make_lunar_env("env_t_dense")
    env_b = make_lunar_env("env_t_dense")
    env_c = make_lunar_env("env_t_dense")

    prefix_actions = [2, 0, 1, 2, 3, 2, 0, 2, 1, 3]
    for env in (env_a, env_b, env_c):
        env.reset(seed=42)
        for a in prefix_actions:
            env.step(a)

    env_a.unwrapped.np_random = np.random.default_rng(777)
    env_b.unwrapped.np_random = np.random.default_rng(777)
    env_c.unwrapped.np_random = np.random.default_rng(999)

    assert env_a.unwrapped.np_random_seed == -1

    same_diffs = []
    diff_diffs = []
    for _ in range(25):
        obs_a, _, term_a, trunc_a, _ = env_a.step(2)
        obs_b, _, term_b, trunc_b, _ = env_b.step(2)
        obs_c, _, _, _, _ = env_c.step(2)
        same_diffs.append(float(np.max(np.abs(obs_a - obs_b))))
        diff_diffs.append(float(np.max(np.abs(obs_a - obs_c))))
        assert term_a == term_b and trunc_a == trunc_b
        if term_a or trunc_a:
            break

    env_a.close()
    env_b.close()
    env_c.close()

    assert max(same_diffs) == 0.0
    assert max(diff_diffs) > 1e-4


def test_eval_wrapper_metrics() -> None:
    """EvalWrapper emits accurate original-reward metrics at episode completion."""
    env_n = make_lunar_env("eval_n")
    obs, _ = env_n.reset(seed=5)
    done = False
    ep_info = None
    total_r = 0.0
    while not done:
        obs, r, term, trunc, info = env_n.step(pd_heuristic_policy(obs))
        total_r += float(r)
        done = term or trunc
        if done:
            ep_info = info["eval_episode"]
    env_n.close()

    assert ep_info is not None
    assert abs(ep_info["return_original"] - total_r) < 1e-9
    assert ep_info["solved"] == (total_r >= 200.0)
    assert ep_info["success_landed"] is True
    assert ep_info["crash"] is False


def test_fault_wrapper_env_t2() -> None:
    """FaultWrapper ignores action==2 at ~fault_prob and leaves other actions intact."""
    env = make_lunar_env("env_t2_dense", fault_prob=0.3)
    env.reset(seed=11)
    env.unwrapped.np_random = np.random.default_rng(123)

    # Non-main actions never fault
    for a in (0, 1, 3):
        _, _, term, trunc, info = env.step(a)
        assert info["fault_injected"] is False
        assert info["effective_action"] == a
        if term or trunc:
            env.reset(seed=11)

    dropped = 0
    trials = 400
    for _ in range(trials):
        _, _, term, trunc, info = env.step(2)
        if info["fault_injected"]:
            dropped += 1
            assert info["effective_action"] == 0
        else:
            assert info["effective_action"] == 2
        if term or trunc:
            env.reset(seed=11)
    env.close()

    rate = dropped / trials
    assert 0.22 <= rate <= 0.38, f"Unexpected fault drop rate: {rate}"

