"""Unit tests for SurrogateEnsemble and Stage S5 gates (G2b, G-stab, G4)."""

from __future__ import annotations

import numpy as np

from causal.novelty import NoveltyDetector
from gates.g2b import evaluate_g2b
from gates.g4 import evaluate_g4
from gates.gstab import evaluate_gstab, graph_vs_reference_metrics
from surrogate.ensemble import SurrogateEnsemble, train_surrogate_ensemble
from surrogate.report import evaluate_surrogate_report


def test_surrogate_ensemble_and_g4(tmp_path) -> None:
    rng = np.random.default_rng(123)
    states = rng.normal(size=(1200, 8)).astype(np.float32)
    theta = states[:, 4:5]
    tau_mean = np.zeros((1200, 4), dtype=np.float32)
    tau_mean[:, 1] = (-0.005 * np.tanh(2.0 * theta[:, 0]) + 0.002 * states[:, 5]).astype(np.float32)
    tau_mean[:, 2] = (0.0005 * states[:, 3]).astype(np.float32)
    tau_mean[:, 3] = -tau_mean[:, 1]
    tau_std = np.full((1200, 4), 0.0004, dtype=np.float32)
    tau_std[:, 0] = 0.0

    nov = NoveltyDetector(k=10, percentile=95.0).fit(states)
    mask = nov.is_in_support(states)

    out = train_surrogate_ensemble(
        states=states,
        tau_mean=tau_mean,
        tau_std=tau_std,
        in_support_mask=mask,
        epochs=35,
        batch_size=128,
        seed=100,
    )
    ens: SurrogateEnsemble = out["ensemble"]
    val_idx = out["val_indices"]

    report = evaluate_surrogate_report(
        ensemble=ens,
        novelty=nov,
        val_states=states[val_idx],
        bart_tau_mean=tau_mean[val_idx],
        bart_tau_std=tau_std[val_idx],
    )
    assert report["r2_tau_mean"] >= 0.80
    assert report["top_action_agreement_lcb"] >= 0.80
    assert report["non_masked_fraction"] >= 0.50

    g4 = evaluate_g4(report)
    assert g4["gate"] == "G4"
    assert g4["passed"] is True

    ckpt = tmp_path / "surrogate.pt"
    ens.save(ckpt)
    ens2 = SurrogateEnsemble.load(ckpt)
    p1 = ens.predict(states[:10])["tau_tilde"]
    p2 = ens2.predict(states[:10])["tau_tilde"]
    assert np.allclose(p1, p2)
    assert np.all(p1[:, 0] == 0.0)


def test_g2b_and_gstab_gates() -> None:
    rng = np.random.default_rng(0)
    tau_sim = rng.normal(size=(100, 4))
    tau_sim[:, 0] = 0.0
    tau_bart = tau_sim + rng.normal(scale=0.1, size=(100, 4))
    tau_bart[:, 0] = 0.0

    g2b_ok = evaluate_g2b(tau_bart, tau_sim)
    assert g2b_ok["passed"] is True

    g2b_fail = evaluate_g2b(-tau_bart, tau_sim)
    assert g2b_fail["passed"] is False
    assert g2b_fail["thresholds"]["spearman_min_proposal"] == 0.70

    edges_a = {(0, 0), (1, 1), (9, 4), (9, 5)}
    edges_b = {(0, 0), (1, 1), (9, 4), (10, 3)}
    adj_l = np.zeros((12, 12), dtype=int)
    adj_r = np.zeros((12, 12), dtype=int)
    for c, t in edges_a:
        adj_l[c, t] = 1
        adj_r[c, t] = 1
    ref_m = graph_vs_reference_metrics(adj_l, adj_r)
    assert ref_m["shd_incl_self"] == 0

    gstab_fail = evaluate_gstab([edges_a, edges_b], ref_metrics=ref_m)
    assert gstab_fail["passed"] is False  # 3/5 = 0.6 < 0.7
    gstab_ok = evaluate_gstab([edges_a, edges_a], ref_metrics=ref_m)
    assert gstab_ok["passed"] is True


def test_knn_and_improved_surrogate_g4(tmp_path) -> None:
    from surrogate.knn import KNNSurrogate, fit_knn_surrogate

    rng = np.random.default_rng(7)
    states = rng.normal(size=(2500, 8)).astype(np.float32)
    tau_mean = np.zeros((2500, 4), dtype=np.float32)
    tau_mean[:, 1] = (-0.006 * np.tanh(2.0 * states[:, 4]) + 0.002 * states[:, 5]).astype(np.float32)
    tau_mean[:, 2] = (0.0005 * states[:, 3]).astype(np.float32)
    tau_mean[:, 3] = -tau_mean[:, 1]
    tau_std = np.full((2500, 4), 0.0003, dtype=np.float32)
    tau_std[:, 0] = 0.0

    nov = NoveltyDetector(k=10, percentile=95.0).fit(states)
    mask = nov.is_in_support(states)

    # Branch A: improved separate-head cosine SurrogateEnsemble
    out_a = train_surrogate_ensemble(
        states=states,
        tau_mean=tau_mean,
        tau_std=tau_std,
        in_support_mask=mask,
        epochs=60,
        batch_size=128,
        lr=2e-3,
        seed=100,
        hidden_dim=128,
        n_hidden=3,
        act="gelu",
        use_layernorm=True,
        separate_heads=True,
        use_cosine=True,
        lsd_weight=0.02,
        use_bootstrap=False,
    )
    ens_a: SurrogateEnsemble = out_a["ensemble"]
    val_idx = out_a["val_indices"]
    rep_a = evaluate_surrogate_report(
        ensemble=ens_a,
        novelty=nov,
        val_states=states[val_idx],
        bart_tau_mean=tau_mean[val_idx],
        bart_tau_std=tau_std[val_idx],
    )
    assert rep_a["r2_tau_mean"] >= 0.80
    assert rep_a["top_action_agreement_lcb"] >= 0.80

    ckpt_a = tmp_path / "surrogate_improved.pt"
    ens_a.save(ckpt_a)
    ens_a2 = SurrogateEnsemble.load(ckpt_a)
    assert np.allclose(ens_a.predict(states[:12])["tau_tilde"], ens_a2.predict(states[:12])["tau_tilde"])

    # Branch B: Weighted kNN lookup
    out_b = fit_knn_surrogate(
        states=states,
        tau_mean=tau_mean,
        tau_std=tau_std,
        in_support_mask=mask,
        k=10,
        seed=100,
    )
    knn: KNNSurrogate = out_b["knn"]
    rep_b = evaluate_surrogate_report(
        ensemble=knn,
        novelty=nov,
        val_states=states[val_idx],
        bart_tau_mean=tau_mean[val_idx],
        bart_tau_std=tau_std[val_idx],
    )
    assert rep_b["non_masked_fraction"] >= 0.50
    assert np.all(knn.predict(states[:12])["tau_tilde"][:, 0] == 0.0)

    ckpt_b = tmp_path / "knn.npz"
    knn.save(ckpt_b)
    knn2 = KNNSurrogate.load(ckpt_b)
    assert np.allclose(knn.predict(states[:12])["tau_tilde"], knn2.predict(states[:12])["tau_tilde"])


