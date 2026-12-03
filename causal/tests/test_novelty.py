"""Unit tests for Stage S5 kNN novelty detector."""

from __future__ import annotations

import numpy as np

from causal.novelty import NoveltyDetector


def test_novelty_detector_loo_95th_and_roundtrip(tmp_path) -> None:
    rng = np.random.default_rng(42)
    states = rng.normal(size=(500, 8)).astype(np.float32)

    det = NoveltyDetector(k=10, percentile=95.0).fit(states)
    in_mask = det.is_in_support(states)
    frac = float(np.mean(in_mask))
    assert 0.93 <= frac <= 0.97

    # Far out-of-distribution states must be masked (False)
    ood = np.full((10, 8), 20.0, dtype=np.float32)
    assert not np.any(det.is_in_support(ood))

    save_path = tmp_path / "novelty.npz"
    det.save(save_path)
    loaded = NoveltyDetector.load(save_path)
    assert np.array_equal(loaded.is_in_support(states), in_mask)
    assert np.allclose(loaded.kth_distance(ood), det.kth_distance(ood))

