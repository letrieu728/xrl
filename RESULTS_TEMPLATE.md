# Results — Causal-Guided Adaptation on LunarLander (`CausalXRL` Extension)

> Template for populated `RESULTS.md` generated strictly from verified run artifacts (`runs/s8_analysis.json`, `runs/gates/*.json`, `runs/figures/*`). No numbers may be inserted manually or estimated outside measured outputs.

## 1. Experimental Setup & Locked Gates
- **Nominal Environment (`Env-N`)**: `LunarLander-v3` (`enable_wind: false`), $\pi_0$ trained 1M steps (`eval_seeds [0..9]`).
- **Target Environment (`Env-T`)**: `configs/env_t.yaml` (`wind_power: <WP>`, `turbulence_power: <TP>`).
- **Locked Thresholds**: `C9` Oracle (`2M` steps `Env-T-dense`) = `<G3_ORACLE>`, `H1` Target (`0.9 * G3`) = `<H1_TARGET>`.
- **Active Causal Regime**:
  - `G1b`: `<G1B_STATUS>` (`<N_ACTION_CAUSES>` action causes)
  - `G2b`: `<G2B_STATUS>` (`Spearman = <G2B_SPEARMAN>`)
  - `G-stab`: `<GSTAB_STATUS>` (`C4g` dropped/retained)
  - `G4`: `<G4_STATUS>` (active model: `<ACTIVE_CAUSAL_MODEL>`)
  - `G5`: `<G5_STATUS>` (`shaping_lambda = <LAMBDA>`)

## 2. Main Results Table (`rliable` IQM & 95% Stratified Bootstrap CI, `5,000` Reps)
| Regime & Config | `K` | `n` | `Env-T` Success IQM [95% CI] | Full-1M AUC IQM [95% CI] | Reached `H1` (`0.652`) | Steps-to-Threshold | `Env-N` Retention IQM [95% CI] | `BB_low` (%) IQM [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ... | ... | ... | ... | ... | ... | ... | ... | ... |

## 3. Pre-Registered Hypothesis Tests (`H1–H4`) & Holm-Bonferroni Correction
| Hypothesis / Comparison | Metric | IQM A vs B | Paired IQM Diff [95% CI] | Paired $P(\text{A}>\text{B})$ | Wilcoxon $p$ | Holm-adj $p$ | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ... | ... | ... | ... | ... | ... | ... | ... |

## 4. Additional Ablations & Diagnostics
- `C4` vs `C2`, `C4` vs `C6 (Placebo)`, `C4 (K=2)` vs `C4 (K=1)`, `C8` vs `C4`, `E2` (`Env-T-dense`), `independent_chosen_cate`.

## 5. Figures
- `runs/figures/fig1_learning_curves.png`
- `runs/figures/fig2_paired_forest.png`
- `runs/figures/fig3_adaptation_vs_retention.png`
- `runs/figures/fig4_causal_health_bad_behavior.png`

