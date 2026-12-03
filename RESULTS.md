# Results — Causal-Guided Adaptation on LunarLander (`CausalXRL` Extension)

All quantitative values below are populated exclusively from verified experimental outputs in [s8_analysis.json](runs/s8_analysis.json), [s7_matrix_results.json](runs/s7_matrix_results.json), [s7_prep_summary.json](runs/s7_prep_summary.json), [s2_locked_summary.json](runs/s2_locked_summary.json), and `runs/gates/*.json` across `eval_seeds = [0..9]` (`tune_seeds = [100..104]` kept strictly disjoint).

---

## 1. Experimental Setup & Gate History

- **Nominal Environment (`Env-N`)**: `LunarLander-v3` (`enable_wind: false`). $\pi_0$ (`1M` RL steps, no obs/reward normalization) achieved mean return **`265.91`** on `Env-N` across `eval_seeds [0..9]` and zero-shot `Env-T` success **`0.4540`** (IQM `0.4492 [0.3783, 0.5225]`).
- **Target Environment (`Env-T`)**: `configs/env_t.yaml` (`wind_power: 15.0, turbulence_power: 1.0`).
- **Locked Thresholds (`Gate G3`)**: `C9` Oracle (`2M` dense PPO, tune seeds `[100, 101]`) = **`0.724`** (`[0.700, 0.748]`); `H1` target (`0.9 * 0.724`) = **`0.652`**.
- **Causal Pipeline Gates**:
  - `G1b`: `passed: true` (`8` action causes in `Env-N` and `Env-T`, routed to global graph + simulator interventions + BART $\tau$).
  - `G2b`: `passed: true` (`nthread=1` BART $\tau$ vs $\tau_{\text{sim}}$ Spearman = `0.8608` in S5; across `10` eval seeds in S7 IQM = `0.7847 [0.7405, 0.8073]`).
  - `G-stab`: `passed: false` (S5 bootstrap Jaccard `0.5869 < 0.70`; S7 3-seed eval `[0.6662, 0.6198, 0.6372]`, SHD `[31, 33, 29]`) $\rightarrow$ **Fallback applied: `C4g` dropped, `C4` uses full state covariates**.
  - `G4`: Switched via official fallback to **Weighted kNN (`k=10`)** (`top_action_agreement_lcb` IQM = `0.8597 [0.8380, 0.8756]`, `in_support R^2` IQM = `0.7566 [0.6923, 0.8333]`, all-state `R^2` IQM = `0.4243`, `coverage_95` IQM = `0.9929`, `non_masked` IQM = `0.9538`).
  - `G5`: `passed: true` (`tune_seeds [100, 101]`, locked `shaping_lambda = 0.05`, `max_median_abs_shaping = 0.00654 <= 0.30`).

---

## 2. Main Results Table (`rliable` IQM & 95% Bootstrap CI, `5,000` Reps)

Budget is strictly equal (`B = 1,000,000` total steps across collection + RL for `C1–C8`; `0` for `C0`; `2,000,000` for `C9` oracle). `Full-1M AUC` anchors `[0..100k]` collection at each seed's $\pi_0$ zero-shot performance so causal and non-causal budgets are compared fairly over `[0, 1M]`.

| Regime & Arm | `K` | `n` | `Env-T` Success IQM [95% CI] | Full-1M AUC IQM [95% CI] | Reached `0.652` | Median STT (Reached) | `Env-N` Retention IQM [95% CI] | `BB_low` (%) IQM [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`E1` `C0`** (zero-shot $\pi_0$) | `0` | `10` | `0.4492 [0.3783, 0.5225]` | `0.4492 [0.3783, 0.5225]` | `0/10` | `N/A` | `1.0000 [1.0000, 1.0000]` | `2.37% [2.14, 2.79]` |
| **`E1` `C1`** (full FT control) | `1` | `10` | **`0.6717 [0.6292, 0.7233]`** | **`0.5685 [0.5304, 0.6082]`** | `9/10` | `450,560` | `0.9729 [0.9106, 1.0163]` | `3.49% [2.46, 5.79]` |
| **`E1` `C2`** (LoRA control) | `1` | `10` | `0.6642 [0.5683, 0.7600]` | `0.5351 [0.4951, 0.5964]` | `8/10` | `476,160` | `0.9662 [0.9251, 1.0134]` | `3.35% [1.90, 6.15]` |
| **`E1` `C3`** (full FT + causal) | `1` | `10` | `0.6292 [0.6033, 0.7100]` | `0.5681 [0.5203, 0.6383]` | `7/10` | `351,904` | `0.9516 [0.9276, 0.9760]` | `3.14% [2.56, 4.22]` |
| **`E1` `C4`** (**LoRA + causal**) | `1` | `10` | `0.6583 [0.5908, 0.7333]` | `0.4881 [0.4356, 0.5410]` | `8/10` | `801,440` | `0.9382 [0.7971, 1.0024]` | `2.96% [2.13, 3.57]` |
| **`E1` `C4`** (`K=2` rounds) | `2` | `10` | `0.5875 [0.5508, 0.6508]` | `0.4878 [0.4603, 0.5521]` | `4/10` | `776,128` | `0.9638 [0.9323, 0.9953]` | `2.42% [1.92, 3.82]` |
| **`E1` `C5`** (unadjusted BART) | `1` | `10` | `0.6167 [0.5500, 0.6692]` | `0.4665 [0.4351, 0.5033]` | `5/10` | `851,616` | `0.9433 [0.8638, 0.9884]` | `2.36% [1.50, 3.48]` |
| **`E1` `C5b`** (MLP forward) | `1` | `10` | `0.6158 [0.5408, 0.6883]` | `0.5095 [0.4641, 0.5627]` | `8/10` | `475,808` | `0.9386 [0.8765, 0.9810]` | `2.92% [1.96, 4.30]` |
| **`E1` `C6`** (shuffled placebo) | `1` | `10` | `0.6458 [0.5908, 0.7108]` | `0.5081 [0.4560, 0.5698]` | `7/10` | `650,912` | `0.9664 [0.8990, 1.0134]` | `2.80% [2.13, 3.70]` |
| **`E1` `C7`** (dense upper) | `1` | `10` | `0.6158 [0.5458, 0.6808]` | `0.5272 [0.4975, 0.5608]` | `7/10` | `450,560` | `0.9424 [0.8725, 0.9795]` | `3.26% [2.56, 4.78]` |
| **`E1` `C8`** (`C4` + aux KL) | `1` | `10` | `0.5358 [0.4533, 0.6517]` | `0.4714 [0.4168, 0.5398]` | `3/10` | `401,056` | **`0.9954 [0.9791, 1.0116]`** | **`2.34% [1.84, 3.13]`** |
| **`E2` `C1`** (dense full FT) | `1` | `10` | `0.6367 [0.5833, 0.6958]` | `0.5707 [0.5363, 0.6395]` | `9/10` | `550,912` | `0.9793 [0.9437, 1.0305]` | `3.67% [2.50, 5.00]` |
| **`E2` `C2`** (dense LoRA) | `1` | `10` | `0.6083 [0.4767, 0.7250]` | `0.5040 [0.4468, 0.5799]` | `7/10` | `651,264` | `0.9702 [0.8926, 1.0055]` | `3.36% [2.44, 4.36]` |
| **`E2` `C4`** (dense LoRA+causal) | `1` | `10` | `0.6250 [0.4575, 0.7333]` | `0.5401 [0.4672, 0.6035]` | `8/10` | `375,456` | `0.9080 [0.8444, 0.9483]` | `2.81% [1.95, 4.76]` |
| **`E2` `C9` Oracle** (`2M` dense) | `1` | `2` | `0.7240 [0.7000, 0.7480]` | — | `2/2` | — | — | — |

---

## 3. Pre-Registered Hypothesis Tests (`H1–H4`) & Holm-Bonferroni Family

| Hypothesis / Test | Metric | IQM A vs B | Paired IQM Diff [95% CI] | Mean Diff | Paired $P(\text{A}>\text{B})$ | Raw Wilcoxon $p$ | Holm-adj $p$ | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **H1:** `C4 vs C1` | `Env-T` Success | `0.6583 vs 0.6717` | `-0.0167 [-0.0575, +0.0192]` | `-0.0175` | `0.40` | `0.4453` | `1.0000` | **Not supported** (parity on final success; hits `0.652` target) |
| **H1:** `C4 vs C1` | Full-1M AUC | `0.4881 vs 0.5685` | **`-0.0866 [-0.1167, -0.0453]`** | `-0.0831` | `0.00` | `0.0020` | **`0.0156`** | **Refuted** (`C1` has higher 1M AUC due to `C4`'s 100k collection tax) |
| **H2:** `C4 vs C3` | `Env-N` Retention | `0.9382 vs 0.9516` | `-0.0297 [-0.1535, +0.0560]` | `-0.0496` | `0.40` | `0.4922` | `1.0000` | **Not supported** (`C3` full-FT with `lr=1e-4` already retains `95%`) |
| **H2:** `C2 vs C1` | `Env-N` Retention | `0.9662 vs 0.9729` | `-0.0015 [-0.0355, +0.0468]` | `+0.0083` | `0.60` | `1.0000` | `1.0000` | **Not supported** (`C1` already retains `97.3%` under `target_kl=0.02`) |
| **H3:** `C4 vs C5` | `Env-T` Success | `0.6583 vs 0.6167` | `+0.0617 [-0.0600, +0.1583]` | `+0.0515` | `0.60` | `0.1934` | `1.0000` | **Directional only** (`+6.2 pp` IQM & `8/10` vs `5/10` reaching `0.652`, $p_{\text{adj}}=1.0$) |
| **H3:** `C4 vs C5b` | `Env-T` Success | `0.6583 vs 0.6158` | `+0.0625 [-0.0267, +0.1042]` | `+0.0400` | `0.70` | `0.2871` | `1.0000` | **Directional only** (`+6.3 pp` IQM, $P=0.70$, $p_{\text{adj}}=1.0$) |
| **H4:** `C4 vs C1` | `BB_low` Rate | `2.96% vs 3.49%` | `-0.0088 [-0.0325, +0.0067]` | `-0.0147` | `0.40` | `0.1934` | `1.0000` | **Directional only** (`-34.4%` mean reduction `2.80% vs 4.27%`, $p_{\text{adj}}=1.0$) |
| **Placebo:** `C4 vs C6` | `Env-T` Success | `0.6583 vs 0.6458` | `+0.0208 [-0.0733, +0.0925]` | `+0.0060` | `0.60` | `0.6250` | `1.0000` | **Null difference** (`C6` achieves `0.6458`, showing LoRA + small reward noise regularizes similarly) |

---

## 4. Additional Ablations & Causal Diagnostics

- **`C4 vs C2` (`E1`)**: `Env-T` success IQM diff = `+0.0067 [-0.0500, +0.0492]` ($p_w = 0.9414$); Full-1M AUC diff = `-0.0522 [-0.0888, -0.0216]` ($p_w = 0.0195$).
- **`C4 (K=2)` vs `C4 (K=1)` (`E1`)**: Double data collection (`200k` total) and resetting LR twice drops `Env-T` success (`0.5875 vs 0.6583`, IQM diff `-0.0642 [-0.1317, +0.0075]`, $p_w = 0.0645$), while increasing `Env-N` retention (`0.9638 vs 0.9382`, IQM diff `+0.0353`).
- **`C8` (`C4 + Aux KL`) vs `C4`**: Auxiliary KL (`alpha_kl = 0.1`) achieves near-perfect `Env-N` retention (**`0.9954`** vs `0.9382`, IQM diff `+0.0574`, $p_w = 0.0488$) and lowest `BB_low` (`2.34%`), but restricts `Env-T` adaptation (`0.5358 vs 0.6583`, IQM diff `-0.0908 [-0.1658, -0.0542]`, $p_w = 0.0039$).
- **`E2` (`Env-T-dense`)**: `C1` (`0.6367`) $\approx$ `C4` (`0.6250`, diff `-0.0325`, $p_w = 0.3223$) $\approx$ `C2` (`0.6083`), while `C4` had lower retention (`0.9080 vs 0.9793`, $p_w = 0.0020$). Notably, under dense reward `C4` reached `H1 = 0.652` fastest (`median STT = 375,456` vs `C1` `550,912` and `C2` `651,264`).
- **Post-Adaptation Independent BART Audit (`independent_chosen_cate`, `eval_seeds [0, 1, 2]`, `5,000` states/seed)**:
  - `C1`: `[+2.635e-4, -5.599e-5, +1.867e-4]` (`2/3` positive)
  - `C4`: `[+3.685e-4, +7.980e-5, +1.538e-4]` (`3/3` positive)

---

## 5. Figures

![Learning Curves](runs/figures/fig1_learning_curves.png)
![Paired Forest Plot](runs/figures/fig2_paired_forest.png)
![Adaptation vs Retention](runs/figures/fig3_adaptation_vs_retention.png)
![Bad Behavior & Independent CATE](runs/figures/fig4_causal_health_bad_behavior.png)

