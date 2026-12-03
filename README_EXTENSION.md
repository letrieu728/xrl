# CausalXRL Extension — Assumptions, Calibrations & Spec Deviations

This document records the locked experimental regime and **every assumption, calibration, and fallback deviation** relative to the original CausalXRL paper and the initial Stage S0–S9 project specification.

---

## 1. Locked Experimental Regime
- **Nominal Environment (`Env-N`)**: `LunarLander-v3` (`gymnasium==1.4.0`, `enable_wind=false`).
  - $\pi_0$ (1M steps, no obs/reward normalization): mean return `269.66` on tune seeds `[100, 101]`; mean return `265.91` on `eval_seeds [0..9]`.
- **Wind-Shifted Environment (`Env-T`)**: `configs/env_t.yaml` (`wind_power=15.0`, `turbulence_power=1.0`).
  - $\pi_0$ zero-shot landing success: `0.450` on `[100, 101]` and `0.4540` on `eval_seeds [0..9]` (inside the target `[0.30, 0.60]` difficulty band).
- **Gate G3 & H1 Thresholds**:
  - `g3_oracle_threshold = 0.724` (`mean(last 5 eval points)` of `C9` 2M-step oracle on `Env-T-dense` with `lr=3e-4, anneal_lr=True, num_minibatches=32, target_kl=0.02, max_grad_norm=0.5, gamma=0.999`).
  - `h1_target_success = 0.652` (`0.9 * 0.724 = 0.6516`).
- **Strict Seed Disjointness**: `tune_seeds = [100..104]` never overlap `eval_seeds = [0..9]`.

---

## 2. Complete Audit Table of Assumptions, Calibrations & Deviations

| Area | Original Spec / Paper Baseline | Applied Setting / Fallback | Measured Justification & Rationale |
| :--- | :--- | :--- | :--- |
| **`Env-T` & Gate `G3` Oracle** | Initial grid searched `wind_power in {10..25} x turb in {1..2.5}` aiming for `C9 >= 0.80` at 2M steps (`lr=3e-4`). | Locked `wind_power=15.0, turbulence_power=1.0` (`pi0 = 0.450`), `C9` ceiling **`0.724`** (`mean(last 5 eval points)`), **`H1 = 0.652`**. Added `anneal_lr=True, num_minibatches=32, target_kl=0.02, max_grad_norm=0.5`. | Under PPO without obs/reward normalization (Rule 8), `0.724` represents the empirical 2M ceiling shared by `C0–C9` (approved by supervisor before S3 rather than breaking Rule 8). |
| **Bridge Replication (`S3`)** | Paper's `muc3` code had 4 known bugs (scale mismatch, `infer_DBN` ignoring $t+1$, default `method="ate"` calling HTE, broken `counterfactual()`). | Isolated wrapper [bridge_replication.py](causal/bridge_replication.py) keeps `muc3/causal-xrl-patched` untouched, passes explicit `method="hte"` on intra-episode pairs with `StandardScaler` + `DTYPE` shim; never calls `counterfactual()`. | Reproduces clean diagnostics (`8` global action causes in `Env-N` & `Env-T`, fidelity `69.53%/66.97%` on `Env-T`, `G1b` passed). |
| **R / `dbarts` Threading (`S0/S1/S5`)** | Multi-threaded R BART (`nthread=4`) for speed. | **Production $\tau$ fits strictly enforce `nthread=1`**; `nthread=4` restricted solely to evaluation Global DBN graphs. | S0 Modal check proved `nthread=4` gave non-deterministic draws (`max_diff = 3.0872` across identical seeds), whereas `nthread=1` gave `0.0` exact determinism. |
| **Global Graph Stability (`G-stab`)** | Proposed variant `C4g` prunes BART covariates to global DBN parents of $\Delta\theta$ if bootstrap/round Jaccard `>= 0.70`. | **`G-stab` FAILED** (`S5` Jaccard = `0.5869 < 0.70`; `S7` `[0.6662, 0.6198, 0.6372]`, SHD `[31, 33, 29]`). **Fallback applied: `C4g` dropped; `C4` retains full 8D state covariates.** | Aligns with Stage S3 & causal discovery literature: 12-node DBN edge selection is noisy under wind shift, while full-covariate conditional $\tau$ (`G2b`) achieves `0.861` Spearman vs simulator. |
| **Surrogate Distillation (`G4`)** | 3-MLP `256x2` ReLU ensemble distilling BART $(\tau_{\text{mean}}, \log\tau_{\text{std}})$ with target $R^2 \ge 0.80$ & top-action agreement $\ge 0.80$. | Both 40-ep MLP (`R^2=0.392, top_lcb=0.739`) and upgraded 180-ep `512x3` separate-head MLP (`R^2=0.478, top_lcb=0.772`) missed `R^2>=0.80` on full val. **Applied official G4 fallback: Weighted kNN (`k=10`, inverse distance)**. | `Weighted kNN` passed `top_action_agreement_lcb = 0.8587 >= 0.80` (`mean = 0.9255`), `calibration_coverage_95 = 0.9898`, `in_support R^2 = 0.7682` (outlier extrapolation in `4.81%` masked-out tail lowers all-state $R^2$ to `0.4778`), and runs `4.1x` faster (`5.2 s / 1M steps`). |
| **Shaping Calibration (`G5`)** | Starting point $\lambda = 0.1$, clip $c = 3$, decay last 20%. | **Pilot calibrated `shaping_lambda = 0.05`** (`tune_seeds [100, 101]`): `Env-T` `0.5925` vs `0.5800` (`0.1`) and `0.3750` (`0.25`); `max_median_abs_shaping = 0.00654 <= 0.30`. | Stronger $\lambda = 0.25$ over-shaped sparse trajectories and degraded both `Env-T` and `Env-N`. |
| **`C8` Auxiliary Loss (`rl/aux_loss.py`)** | Spec formula includes `-alpha_H * H(pi)` ($\alpha_H = 0.01$) alongside `L_PPO`. | `CausalAuxLoss` defaults `alpha_h = 0.0` inside PPO runs (since `PPOConfig.ent_coef = 0.01` already subtracts `-0.01 * H(pi)`) and caches `(z_clipped, mask, log_probs0)` once per rollout update (`26.0x` speedup). | Prevents double-counting entropy regularization (`-0.02*H`) and eliminates 128x redundant kNN queries per update. |
| **Stage S8 Bootstrap (`analysis/aggregate.py`)** | `rliable` IQM with bootstrap CIs (`5,000–10,000` reps). | Uses `rliable.metrics.aggregate_iqm` with explicit `5,000`-rep stratified bootstrap + paired Wilcoxon + Holm-Bonferroni; avoids importing `rliable.library`. | `rliable.library` imports `arch.bootstrap`, which raises `TypeError` under pinned `pandas==3.1.2` (`deprecate_kwarg` API change). Computing exact `aggregate_iqm` directly over `5,000` resamples preserves mathematical equivalence without altering pinned dependencies. |
| **Stage S7 Seed Scope (`Gói A`)** | Optional `45`-run `tune-sweep` (`Panel 4`) + `140`-run `eval_seeds [0..9]` matrix. | Executed full `140`-run `eval_seeds [0..9]` matrix (`E1 C0–C8`, `E2 C1/C2/C4`, `E1 C4 K=2`) + `43` prep jobs + `6` `independent_chosen_cate` audits (`100%` pass); skipped redundant 45-run tune sweep after `G5` calibrated `lambda = 0.05`. | Focused compute budget (`~26.4` container-hrs, `~$6.68 USD`) on statistical power across all 10 held-out eval seeds. |
