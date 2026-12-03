"""Modal Stage S7 Experiment Orchestrator (CLI + local dry-run planner).

Usage:
  # 1. Inspect exact execution plan & cost estimate locally (0 Modal compute):
  python -m modal_app.orchestrator --phase dry-run

  # 2. Run on Modal (with --detach after user approval):
  modal run --detach modal_app/orchestrator.py --phase prep-eval
  modal run --detach modal_app/orchestrator.py --phase matrix
  modal run --detach modal_app/orchestrator.py --phase tune-sweep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from modal_app.functions import (
    adapt_ppo_remote,
    app,
    collect_d_remote,
    distill_causal_models_remote,
    fit_bart_remote,
    independent_chosen_cate_remote,
    save_s7_aggregate_volume_remote,
    train_pi0_remote,
)
from modal_app.plan import build_execution_plan


@app.local_entrypoint()
def main(
    phase: str = "dry-run",
    n_eval_seeds: int = 10,
    include_e2: bool = True,
    include_k2: bool = True,
    include_c8: bool = True,
    include_tune_sweep: bool = False,
    n_tune_seeds: int = 5,
    skip_existing: bool = True,
) -> None:
    plan = build_execution_plan(
        n_eval_seeds=n_eval_seeds,
        include_e2=include_e2,
        include_k2=include_k2,
        include_c8=include_c8,
        include_tune_sweep=include_tune_sweep,
        n_tune_seeds=n_tune_seeds,
    )
    summary_view = {k: v for k, v in plan.items() if k not in ("matrix_arms", "tune_arms")}
    print("[S7-Plan]", json.dumps(summary_view, indent=2))

    if phase == "dry-run":
        print("[S7] Dry-run complete (no Modal jobs dispatched).")
        return

    eval_seeds = plan["eval_seeds"]

    if phase in ("prep-eval", "all"):
        print(f"[S7] 1/3 Preparing pi0 + r0 causal artifacts for {len(eval_seeds)} eval seeds...")
        pi0_metas = list(train_pi0_remote.starmap([(s,) for s in eval_seeds]))
        d_metas = list(collect_d_remote.starmap([(s, 0, None, 100_000) for s in eval_seeds]))
        gg_flags = [i < 3 for i in range(len(eval_seeds))]
        bart_metas = list(
            fit_bart_remote.starmap(
                [(d_metas[i]["d_npz_path"], eval_seeds[i], 0, gg_flags[i]) for i in range(len(eval_seeds))]
            )
        )
        dist_metas = list(
            distill_causal_models_remote.starmap(
                [(d_metas[i]["d_npz_path"], bart_metas[i]["bart_tau_npz_path"], eval_seeds[i], 0) for i in range(len(eval_seeds))]
            )
        )
        Path("runs/s7_prep_summary.json").write_text(
            json.dumps({"pi0": pi0_metas, "d": d_metas, "bart": bart_metas, "distill": dist_metas}, indent=2),
            encoding="utf-8",
        )
        print("[S7] Eval seed prep complete.")

    if phase in ("tune-sweep",):
        tune_seeds = plan["tune_seeds"]
        print(f"[S7] Preparing tune seeds {tune_seeds} & running Panel 4 sweep ({len(plan['tune_arms'])} runs)...")
        list(train_pi0_remote.starmap([(s,) for s in tune_seeds]))
        d_tune = list(collect_d_remote.starmap([(s, 0, None, 100_000) for s in tune_seeds]))
        bart_tune = list(
            fit_bart_remote.starmap([(d_tune[i]["d_npz_path"], tune_seeds[i], 0, False) for i in range(len(tune_seeds))])
        )
        list(
            distill_causal_models_remote.starmap(
                [(d_tune[i]["d_npz_path"], bart_tune[i]["bart_tau_npz_path"], tune_seeds[i], 0) for i in range(len(tune_seeds))]
            )
        )
        sweep_jobs = [
            (
                a["config_name"],
                a["seed"],
                a["regime"],
                1,
                a.get("lr"),
                a.get("lora_r"),
                a.get("shaping_lambda"),
                "s7-tune-sweep",
                skip_existing,
            )
            for a in plan["tune_arms"]
        ]
        sweep_results = list(adapt_ppo_remote.starmap(sweep_jobs))
        Path("runs/s7_tune_sweep.json").write_text(json.dumps(sweep_results, indent=2), encoding="utf-8")
        save_s7_aggregate_volume_remote.remote("s7_tune_sweep.json", {"results": sweep_results})
        print(f"[S7] Tune sweep complete ({len(sweep_results)} runs).")

    if phase in ("matrix", "all"):
        print(f"[S7] 2/3 Launching main matrix ({len(plan['matrix_arms'])} runs) via .starmap()...")
        jobs = [
            (
                a["config_name"],
                a["seed"],
                a["regime"],
                a["k_rounds"],
                None,
                None,
                None,
                "s7-matrix",
                skip_existing,
            )
            for a in plan["matrix_arms"]
        ]
        matrix_results = list(adapt_ppo_remote.starmap(jobs))

        print("[S7] 3/3 Running independent_chosen_cate audits on C1 vs C4 (first 3 eval seeds)...")
        audit_seeds = set(eval_seeds[:3])
        audit_targets = [
            r
            for r in matrix_results
            if r["regime"] == "E1" and r["k_rounds"] == 1 and r["config_name"] in ("C1", "C4") and r["seed"] in audit_seeds
        ]
        audit_jobs = [
            (f"/vol/s7/artifacts/D_seed{r['seed']}_r0.npz", r["rollout_path"], r["seed"])
            for r in audit_targets
        ]
        audit_out = list(independent_chosen_cate_remote.starmap(audit_jobs)) if audit_jobs else []
        for r, aud in zip(audit_targets, audit_out):
            r["independent_chosen_cate"] = aud

        runs_dir = Path("runs")
        runs_dir.mkdir(parents=True, exist_ok=True)
        payload = {"plan": summary_view, "results": matrix_results}
        (runs_dir / "s7_matrix_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        save_s7_aggregate_volume_remote.remote("s7_matrix_results.json", payload)
        print(f"[S7] Matrix complete: {len(matrix_results)} runs saved to runs/s7_matrix_results.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage S7 dry-run plan preview")
    parser.add_argument("--n-eval-seeds", type=int, default=10)
    parser.add_argument("--include-e2", action="store_true", default=True)
    parser.add_argument("--no-e2", dest="include_e2", action="store_false")
    parser.add_argument("--include-k2", action="store_true", default=True)
    parser.add_argument("--no-k2", dest="include_k2", action="store_false")
    parser.add_argument("--include-c8", action="store_true", default=True)
    parser.add_argument("--no-c8", dest="include_c8", action="store_false")
    parser.add_argument("--include-tune-sweep", action="store_true", default=False)
    args = parser.parse_args()
    plan = build_execution_plan(
        n_eval_seeds=args.n_eval_seeds,
        include_e2=args.include_e2,
        include_k2=args.include_k2,
        include_c8=args.include_c8,
        include_tune_sweep=args.include_tune_sweep,
    )
    view = {k: v for k, v in plan.items() if k not in ("matrix_arms", "tune_arms")}
    print(json.dumps(view, indent=2))
