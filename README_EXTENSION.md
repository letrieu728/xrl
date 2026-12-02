# Causal-Guided Adaptation on LunarLander (CausalXRL Extension)

Extension codebase built on `feat/causal-adaptation` alongside Nhóm 19's `Mục 3` replication ([README_MUC3.md](README_MUC3.md)).

## Locked Experimental Regime (Stage S2 Closure)
- **Nominal Environment (`Env-N`)**: `LunarLander-v3`, `enable_wind=false`.
  - $\pi_0$ (1M steps, no obs/reward normalization): mean return `269.66` on tune seeds `[100, 101]` (`277.23`, `262.08`).
- **Wind-Shifted Environment (`Env-T`)**: `configs/env_t.yaml` (`wind_power=15.0`, `turbulence_power=1.0`).
  - $\pi_0$ zero-shot success (200 eps): `0.450` (`[0.540, 0.360]`, inside `[0.30, 0.60]`).
- **Gate G3 & H1 Thresholds**:
  - `G3_oracle_threshold = 0.724` (measured as `mean(last 5 eval points)` at 2M steps with `lr=3e-4, anneal_lr=True, num_minibatches=32, target_kl=0.02, max_grad_norm=0.5, gamma=0.999`).
  - `h1_target_success = 0.652` (`0.9 * 0.724 = 0.6516`).
  - **Note**: *"C9 ceiling (0.724 at wind=15.0, turbulence=1.0, 2M steps) reflects the PPO-without-normalization algorithm family shared by C0–C9; not claimed as task-optimal."*
- **Seed Separation (Rule 5)**: `tune_seeds = [100, 101, 102, 103, 104]` disjoint from `eval_seeds = [0..9]`.

