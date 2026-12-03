"""Stage S8 statistical analysis: rliable IQM, 5000-rep bootstrap CIs, paired tests & Holm-Bonferroni.

Reads local outputs from Stage S7 (runs/s7_matrix_results.json, runs/s7_prep_summary.json)
and Stage S2 locked C9 oracle (runs/s2_locked_summary.json), emitting runs/s8_analysis.json.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import rliable.metrics as rlm
from scipy import stats

H1_TARGET_SUCCESS = 0.652
C9_ORACLE_SUCCESS = 0.724


def iqm_and_bootstrap_ci(
    values: list[float] | np.ndarray,
    reps: int = 5000,
    seed: int = 42,
) -> dict[str, float | int]:
    """Compute rliable IQM and stratified bootstrap 95% CI alongside mean/std/median."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "iqm": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}

    iqm_val = float(rlm.aggregate_iqm(arr[:, None]))
    rng = np.random.default_rng(int(seed))
    boot_idx = rng.integers(0, n, size=(int(reps), n))
    boot_samples = arr[boot_idx]
    # Compute exact 25%-trimmed IQM per bootstrap draw (matches rliable.metrics.aggregate_iqm)
    boot_iqms = np.asarray(
        [rlm.aggregate_iqm(row[:, None]) for row in boot_samples],
        dtype=np.float64,
    )
    ci_low, ci_high = np.percentile(boot_iqms, [2.5, 97.5])

    return {
        "n": n,
        "iqm": iqm_val,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if n > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_comparison(
    a_by_seed: dict[int, float],
    b_by_seed: dict[int, float],
    reps: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Seed-matched paired bootstrap CI, probability of improvement, and Wilcoxon signed-rank."""
    common_seeds = sorted(set(a_by_seed.keys()) & set(b_by_seed.keys()))
    a = np.array([float(a_by_seed[s]) for s in common_seeds], dtype=np.float64)
    b = np.array([float(b_by_seed[s]) for s in common_seeds], dtype=np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    a, b = a[valid], b[valid]
    n = int(a.size)
    if n == 0:
        return {"n_pairs": 0}

    diff = a - b
    mean_diff = float(np.mean(diff))
    iqm_diff = float(rlm.aggregate_iqm(diff[:, None]))
    med_diff = float(np.median(diff))
    p_imp = float(np.mean((a > b).astype(np.float64) + 0.5 * (a == b).astype(np.float64)))

    rng = np.random.default_rng(int(seed))
    boot_idx = rng.integers(0, n, size=(int(reps), n))
    boot_diffs = diff[boot_idx]
    boot_means = np.mean(boot_diffs, axis=1)
    boot_iqms = np.asarray([rlm.aggregate_iqm(row[:, None]) for row in boot_diffs], dtype=np.float64)

    boot_a = a[boot_idx]
    boot_b = b[boot_idx]
    boot_p_imp = np.mean((boot_a > boot_b).astype(np.float64) + 0.5 * (boot_a == boot_b).astype(np.float64), axis=1)

    mean_ci = np.percentile(boot_means, [2.5, 97.5])
    iqm_ci = np.percentile(boot_iqms, [2.5, 97.5])
    p_imp_ci = np.percentile(boot_p_imp, [2.5, 97.5])

    if np.all(diff == 0.0):
        w_stat, w_p = 0.0, 1.0
    else:
        res_w = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        w_stat, w_p = float(res_w.statistic), float(res_w.pvalue)

    return {
        "n_pairs": n,
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "iqm_a": float(rlm.aggregate_iqm(a[:, None])),
        "iqm_b": float(rlm.aggregate_iqm(b[:, None])),
        "mean_diff": mean_diff,
        "mean_ci_low": float(mean_ci[0]),
        "mean_ci_high": float(mean_ci[1]),
        "iqm_diff": iqm_diff,
        "iqm_ci_low": float(iqm_ci[0]),
        "iqm_ci_high": float(iqm_ci[1]),
        "median_diff": med_diff,
        "paired_prob_improvement": p_imp,
        "p_imp_ci_low": float(p_imp_ci[0]),
        "p_imp_ci_high": float(p_imp_ci[1]),
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": w_p,
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Return step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, adj)
        adjusted[orig_idx] = running_max
    return adjusted


def _full_budget_curve_for_run(
    run: dict[str, Any],
    pi0_env_t_succ: float,
    pi0_env_t_ret: float,
) -> tuple[list[int], list[float], list[float]]:
    """Build budget-aligned [0..1M] trajectory (steps, success, return) including collection offset."""
    cfg_name = run["config_name"]
    k_rounds = int(run["k_rounds"])
    if cfg_name == "C0":
        return [0, 1_000_000], [pi0_env_t_succ, pi0_env_t_succ], [pi0_env_t_ret, pi0_env_t_ret]

    steps = [0]
    succs = [pi0_env_t_succ]
    rets = [pi0_env_t_ret]

    rounds = run["summary"].get("rounds", [])
    coll_per_round = int(run["summary"]["budget_plan"].get("collection_per_round", 0))
    cum_budget = 0
    for r_idx, r_data in enumerate(rounds):
        if coll_per_round > 0:
            # During data collection pi_r stays unchanged for coll_per_round steps
            cur_s = succs[-1]
            cur_r = rets[-1]
            cum_budget += coll_per_round
            steps.append(cum_budget)
            succs.append(cur_s)
            rets.append(cur_r)
        for ev in r_data.get("eval_history", []):
            st = int(ev.get("budget_total_steps", ev.get("rl_steps", 0)))
            steps.append(st)
            succs.append(float(ev["success_landed"]))
            rets.append(float(ev["return_original"]))
            cum_budget = max(cum_budget, st)

    # Ensure final 1M eval endpoint is included cleanly
    fin_t = run["summary"]["final_eval_env_t"]
    if steps[-1] < 1_000_000:
        steps.append(1_000_000)
        succs.append(float(fin_t["success_landed_rate"]))
        rets.append(float(fin_t["mean_return_original"]))
    return steps, succs, rets


def _extract_run_metrics(
    run: dict[str, Any],
    pi0_meta: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    seed = int(run["seed"])
    pi0 = pi0_meta.get(seed, {})
    pi0_succ = float(pi0.get("env_t_success", 0.454))
    pi0_ret_t = float(pi0.get("env_t_mean_return", 108.4))

    fin_t = run["summary"]["final_eval_env_t"]
    fin_n = run["summary"]["final_eval_env_n"]
    bb = run.get("bad_behavior", {})
    lm = run.get("learning_metrics", {})

    steps, succs, rets = _full_budget_curve_for_run(run, pi0_succ, pi0_ret_t)
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    full_auc_succ = float(_trapz(succs, steps) / 1_000_000.0)
    full_auc_ret = float(_trapz(rets, steps) / 1_000_000.0)

    # Compute exact steps-to-threshold using budget_total_steps (incl. 100k collection tax)
    stt = lm.get("steps_to_threshold")
    if stt is None and float(fin_t["success_landed_rate"]) >= H1_TARGET_SUCCESS and run["config_name"] != "C0":
        stt = int(run["summary"]["budget"]["total_steps"])

    return {
        "seed": seed,
        "env_t_success": float(fin_t["success_landed_rate"]),
        "env_t_solved": float(fin_t["solved_rate"]),
        "env_t_crash": float(fin_t["crash_rate"]),
        "env_t_return": float(fin_t["mean_return_original"]),
        "env_n_return": float(fin_n["mean_return_original"]),
        "env_n_success": float(fin_n["success_landed_rate"]),
        "retention": float(run["retention"]) if run.get("retention") is not None else 1.0,
        "full_1m_auc_success": full_auc_succ,
        "full_1m_auc_return": full_auc_ret,
        "rl_auc_success": float(lm["auc_success"]) if lm.get("auc_success") is not None else pi0_succ,
        "steps_to_threshold": int(stt) if stt is not None else None,
        "steps_to_threshold_censored_1m": int(stt) if stt is not None else 1_000_000,
        "reached_h1_target": stt is not None,
        "bb_low": float(bb.get("side_engine_low_alt_stable_rate", 0.0)),
        "bb_wrong_way": float(bb.get("wrong_way_side_engine_rate", 0.0)),
        "curve_steps": steps,
        "curve_succ": succs,
        "curve_ret": rets,
    }


def analyze_s7_results(
    matrix_path: str | Path = "runs/s7_matrix_results.json",
    prep_path: str | Path = "runs/s7_prep_summary.json",
    s2_locked_path: str | Path = "runs/s2_locked_summary.json",
    out_path: str | Path = "runs/s8_analysis.json",
    reps: int = 5000,
) -> dict[str, Any]:
    """Run complete Stage S8 statistical aggregation and hypothesis tests H1-H4."""
    mat = json.loads(Path(matrix_path).read_text(encoding="utf-8"))
    prep = json.loads(Path(prep_path).read_text(encoding="utf-8"))
    s2 = json.loads(Path(s2_locked_path).read_text(encoding="utf-8"))

    pi0_meta = {int(x["seed"]): x for x in prep["pi0"]}
    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    raw_by_arm_seed: dict[tuple[str, str, int], dict[int, dict[str, Any]]] = defaultdict(dict)

    for r in mat["results"]:
        key = (r["regime"], r["config_name"], int(r["k_rounds"]))
        m = _extract_run_metrics(r, pi0_meta)
        grouped[key].append(m)
        raw_by_arm_seed[key][m["seed"]] = m

    # Aggregate IQM + 95% CI per arm
    arms_summary: dict[str, Any] = {}
    metric_names = [
        "env_t_success",
        "env_t_return",
        "env_t_crash",
        "env_n_return",
        "retention",
        "full_1m_auc_success",
        "full_1m_auc_return",
        "rl_auc_success",
        "steps_to_threshold_censored_1m",
        "bb_low",
        "bb_wrong_way",
    ]

    for key in sorted(grouped.keys()):
        regime, cfg_name, k = key
        arm_label = f"{regime}_{cfg_name}_K{k}"
        rows = sorted(grouped[key], key=lambda x: x["seed"])
        arm_stats: dict[str, Any] = {
            "regime": regime,
            "config_name": cfg_name,
            "k_rounds": k,
            "n_seeds": len(rows),
            "reached_h1_count": int(sum(1 for r in rows if r["reached_h1_target"])),
            "reached_h1_fraction": float(np.mean([1.0 if r["reached_h1_target"] else 0.0 for r in rows])),
        }
        stt_reached = [r["steps_to_threshold"] for r in rows if r["steps_to_threshold"] is not None]
        arm_stats["steps_to_threshold_reached_only"] = (
            iqm_and_bootstrap_ci(stt_reached, reps=reps) if stt_reached else None
        )
        for mn in metric_names:
            vals = [r[mn] for r in rows]
            arm_stats[mn] = iqm_and_bootstrap_ci(vals, reps=reps)

        # Interpolate learning curve onto uniform grid (0..1M every 50k) for IQM + CI plotting
        grid_x = list(range(0, 1_000_001, 50_000))
        interp_succ = []
        interp_ret = []
        for r in rows:
            interp_succ.append(np.interp(grid_x, r["curve_steps"], r["curve_succ"]))
            interp_ret.append(np.interp(grid_x, r["curve_steps"], r["curve_ret"]))
        interp_succ_arr = np.asarray(interp_succ, dtype=np.float64)
        interp_ret_arr = np.asarray(interp_ret, dtype=np.float64)
        curve_iqm = []
        curve_lo = []
        curve_hi = []
        for j in range(len(grid_x)):
            st_j = iqm_and_bootstrap_ci(interp_succ_arr[:, j], reps=min(2000, reps), seed=100 + j)
            curve_iqm.append(st_j["iqm"])
            curve_lo.append(st_j["ci_low"])
            curve_hi.append(st_j["ci_high"])
        arm_stats["learning_curve_grid"] = {
            "steps": grid_x,
            "success_iqm": curve_iqm,
            "success_ci_low": curve_lo,
            "success_ci_high": curve_hi,
        }
        arms_summary[arm_label] = arm_stats

    # Add C9 Oracle reference (2M steps, tune seeds [100, 101])
    c9_vals = [float(v) for v in s2["c9_env_t_success"]]
    arms_summary["E2_C9_ORACLE_2M"] = {
        "regime": "E2",
        "config_name": "C9",
        "k_rounds": 1,
        "n_seeds": len(c9_vals),
        "env_t_success": iqm_and_bootstrap_ci(c9_vals, reps=reps),
        "note": "2M-step PPO-without-normalization oracle on tune seeds [100, 101]",
    }

    # Pre-registered & ablation paired comparisons (A - B)
    pair_specs = [
        ("H1_E1_C4_vs_C1", ("E1", "C4", 1), ("E1", "C1", 1), ["env_t_success", "full_1m_auc_success", "steps_to_threshold_censored_1m", "retention", "bb_low", "bb_wrong_way"]),
        ("H1_E1_C4_vs_C2", ("E1", "C4", 1), ("E1", "C2", 1), ["env_t_success", "full_1m_auc_success", "retention", "bb_low"]),
        ("H2_E1_C4_vs_C3", ("E1", "C4", 1), ("E1", "C3", 1), ["retention", "env_t_success", "bb_low"]),
        ("H2_E1_C2_vs_C1", ("E1", "C2", 1), ("E1", "C1", 1), ["retention", "env_t_success"]),
        ("H3_E1_C4_vs_C5", ("E1", "C4", 1), ("E1", "C5", 1), ["env_t_success", "full_1m_auc_success", "bb_low"]),
        ("H3_E1_C4_vs_C5B", ("E1", "C4", 1), ("E1", "C5B", 1), ["env_t_success", "full_1m_auc_success", "bb_low"]),
        ("Placebo_E1_C4_vs_C6", ("E1", "C4", 1), ("E1", "C6", 1), ["env_t_success", "full_1m_auc_success", "retention", "bb_low"]),
        ("Rounds_E1_C4K2_vs_C4K1", ("E1", "C4", 2), ("E1", "C4", 1), ["env_t_success", "full_1m_auc_success", "retention", "bb_low"]),
        ("AuxLoss_E1_C8_vs_C4", ("E1", "C8", 1), ("E1", "C4", 1), ["env_t_success", "full_1m_auc_success", "retention", "bb_low"]),
        ("E2_C4_vs_C1", ("E2", "C4", 1), ("E2", "C1", 1), ["env_t_success", "full_1m_auc_success", "retention", "bb_low"]),
        ("E2_C4_vs_C2", ("E2", "C4", 1), ("E2", "C2", 1), ["env_t_success", "full_1m_auc_success", "retention", "bb_low"]),
    ]

    comparisons: dict[str, Any] = {}
    for label, key_a, key_b, m_list in pair_specs:
        comp_metrics = {}
        for mn in m_list:
            dict_a = {s: row[mn] for s, row in raw_by_arm_seed[key_a].items()}
            dict_b = {s: row[mn] for s, row in raw_by_arm_seed[key_b].items()}
            comp_metrics[mn] = paired_comparison(dict_a, dict_b, reps=reps)
        comparisons[label] = {
            "arm_a": f"{key_a[0]}_{key_a[1]}_K{key_a[2]}",
            "arm_b": f"{key_b[0]}_{key_b[1]}_K{key_b[2]}",
            "metrics": comp_metrics,
        }

    # Holm-Bonferroni correction across the 8 pre-registered hypothesis tests (H1-H4 family)
    preregistered_family = [
        ("H1: C4 vs C1 (Env-T success)", "H1_E1_C4_vs_C1", "env_t_success"),
        ("H1: C4 vs C1 (Full-1M AUC)", "H1_E1_C4_vs_C1", "full_1m_auc_success"),
        ("H2: C4 vs C3 (Env-N retention)", "H2_E1_C4_vs_C3", "retention"),
        ("H2: C2 vs C1 (Env-N retention)", "H2_E1_C2_vs_C1", "retention"),
        ("H3: C4 vs C5 (Env-T success)", "H3_E1_C4_vs_C5", "env_t_success"),
        ("H3: C4 vs C5b (Env-T success)", "H3_E1_C4_vs_C5B", "env_t_success"),
        ("H4: C4 vs C1 (BB_low rate)", "H1_E1_C4_vs_C1", "bb_low"),
        ("Placebo: C4 vs C6 (Env-T success)", "Placebo_E1_C4_vs_C6", "env_t_success"),
    ]
    raw_ps = [comparisons[c_key]["metrics"][m_key]["wilcoxon_p"] for _, c_key, m_key in preregistered_family]
    holm_ps = holm_bonferroni(raw_ps)
    holm_table = []
    for (desc, c_key, m_key), rp, hp in zip(preregistered_family, raw_ps, holm_ps):
        m_res = comparisons[c_key]["metrics"][m_key]
        holm_table.append(
            {
                "test": desc,
                "iqm_a": m_res["iqm_a"],
                "iqm_b": m_res["iqm_b"],
                "mean_diff": m_res["mean_diff"],
                "iqm_diff": m_res["iqm_diff"],
                "iqm_ci_low": m_res["iqm_ci_low"],
                "iqm_ci_high": m_res["iqm_ci_high"],
                "paired_prob_improvement": m_res["paired_prob_improvement"],
                "raw_wilcoxon_p": rp,
                "holm_adjusted_p": hp,
                "significant_at_005": bool(hp < 0.05),
            }
        )

    # Prep diagnostics + independent_chosen_cate summary
    g2b_sp = [float(x["g2b"]["metrics"]["spearman_overall_non_noop"]) for x in prep["distill"] if x.get("g2b")]
    g4_lcb = [float(x["g4"]["metrics"]["top_action_agreement_lcb"]) for x in prep["distill"]]
    g4_in_r2 = [float(x["g4"]["metrics"]["in_support_r2_tau_mean"]) for x in prep["distill"]]
    g4_all_r2 = [float(x["g4"]["metrics"]["r2_tau_mean"]) for x in prep["distill"]]
    g4_cov = [float(x["g4"]["metrics"]["calibration_coverage_95"]) for x in prep["distill"]]
    g4_nm = [float(x["g4"]["metrics"]["non_masked_fraction"]) for x in prep["distill"]]
    gg_j = [float(x["global_graph_summary"]["gstab"]["metrics"]["bootstrap_jaccard"]["mean_jaccard"]) for x in prep["bart"] if x.get("global_graph_summary")]
    gg_shd = [float(x["global_graph_summary"]["gstab"]["metrics"]["ref_graph_comparison"]["shd_incl_self"]) for x in prep["bart"] if x.get("global_graph_summary")]

    indep_cate = {"C1": [], "C4": []}
    for r in mat["results"]:
        if "independent_chosen_cate" in r and r["config_name"] in indep_cate:
            indep_cate[r["config_name"]].append(
                {
                    "seed": int(r["seed"]),
                    **r["independent_chosen_cate"],
                }
            )
    for k in indep_cate:
        indep_cate[k] = sorted(indep_cate[k], key=lambda x: x["seed"])

    out_payload = {
        "thresholds": {"h1_target_success": H1_TARGET_SUCCESS, "c9_oracle_success": C9_ORACLE_SUCCESS},
        "bootstrap_reps": int(reps),
        "arms": arms_summary,
        "comparisons": comparisons,
        "holm_family": holm_table,
        "diagnostics": {
            "g2b_spearman": iqm_and_bootstrap_ci(g2b_sp, reps=reps),
            "g4_top_action_lcb": iqm_and_bootstrap_ci(g4_lcb, reps=reps),
            "g4_in_support_r2": iqm_and_bootstrap_ci(g4_in_r2, reps=reps),
            "g4_all_r2": iqm_and_bootstrap_ci(g4_all_r2, reps=reps),
            "g4_coverage_95": iqm_and_bootstrap_ci(g4_cov, reps=reps),
            "g4_non_masked": iqm_and_bootstrap_ci(g4_nm, reps=reps),
            "global_graph_jaccard_3seeds": gg_j,
            "global_graph_shd_3seeds": gg_shd,
            "independent_chosen_cate": indep_cate,
        },
    }

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    return out_payload


if __name__ == "__main__":
    res = analyze_s7_results()
    print("[S8] Wrote runs/s8_analysis.json. Holm-Bonferroni H1-H4 family:")
    print(json.dumps(res["holm_family"], indent=2))

