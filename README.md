# Causal-Guided Adaptation on LunarLander (`CausalXRL` Extension)

Experimental codebase extending Nhóm 19's replication of *CausalXRL: Explainable Reinforcement Learning through Causal Graph Reasoning* (original `Mục 3` documentation preserved in [README_MUC3.md](README_MUC3.md); see [RESULTS.md](RESULTS.md) for empirical outcomes across 140 Modal runs on `eval_seeds [0..9]`).

---

## 1. Repository Structure

| Directory / File | Contents |
| :--- | :--- |
| `envs/` | `LunarLander-v3` wind/nominal factories, `SparseWrapper` (preserving terminal +/-100 override), `EvalWrapper` (unwrapped original reward), `FaultWrapper`, and `envs/tests/` |
| `rl/` | CleanRL discrete CPU PPO (`8-256-256-256-out` tanh, raw obs/rewards, single `BudgetCounter`), actor `LoRALinear`, batch `ShapingHook`, `C8` `CausalAuxLoss`, unified CLI `rl/run.py`, `rl/evaluate.py` |
| `causal/` | `nthread=1` `dbarts` delta models (`bart_r.py`, one `StandardScaler` per model), chunked $\tau$ (`tau.py`), kNN `NoveltyDetector` (`novelty.py`), Box2D `clone_by_replay` (`replay.py`), simulator `ref_graph.py`, `Mục 3` bridge diagnostics (`bridge_replication.py`) |
| `surrogate/` | Weighted `KNNSurrogate` (`knn.py`, active G4 fallback), 3-MLP `SurrogateEnsemble` (`ensemble.py`), evaluation report (`report.py`) |
| `gates/` | Standardized JSON gates (`g3.py`, `g1b.py`, `g2b.py`, `gstab.py`, `g4.py`, `g5.py`) saved under `runs/gates/` |
| `configs/` | `env_t.yaml`, `h1_eval.yaml`, `bad_behavior.yaml` (frozen), `sweep.yaml`, `c0.yaml`–`c9.yaml` (`C4g` dropped per `G-stab`) |
| `modal_app/` | `rl_image` + `r_image` (`images.py`), Modal remote functions (`functions.py`), 4-panel W&B logging (`wandb_panels.py`), plan builder (`plan.py`), and `orchestrator.py` |
| `analysis/` | `rliable` IQM + 5,000-rep bootstrap CI + Wilcoxon + Holm-Bonferroni (`aggregate.py`) and 300 DPI PNG/SVG figures (`figures.py`) |
| `scripts/` & `tests/` | Stage S0–S6 Modal runners, calibration/freeze scripts, and cross-stage tests |

---

## 2. Quick Setup (Local Python 3.11, CPU-Only)

Pinned dependencies match Modal's `rl_image` (`torch==2.5.1+cpu`, `gymnasium[box2d]==1.4.0`, `box2d==2.3.10`, `rliable==1.2.0`, `wandb==0.31.2`, `modal==1.7.0`):

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r requirements.txt
.venv\Scripts\python.exe -m pytest -q
```

Or via `Makefile`:
```powershell
make setup
make test
```

---

## 3. Reproducing Each Stage (`S0–S8`)

- **Run full local test suite (15 test files across `tests/`, `envs/`, `rl/`, `causal/`, `surrogate/`)**:
  ```powershell
  make test
  ```
- **Inspect all Gate JSON statuses (`g3`, `g1b`, `g2b`, `gstab`, `g4`, `g5`)**:
  ```powershell
  make gates-check
  ```
- **Run a single local RL experiment via unified CLI (`C0–C9`)**:
  ```powershell
  .venv\Scripts\python.exe -m rl.run --config configs/c4.yaml --regime E1 --seed 100 --budget-override 4096 --pi0-ckpt <path> --knn-path <path> --novelty-path <path>
  ```
- **Reproduce Stage S8 statistical tables & 300 DPI PNG/SVG figures locally (from `runs/s7_matrix_results.json`)**:
  ```powershell
  make s8
  ```
- **Cloud Modal Pipeline (`S0–S7`, requires Modal auth + `wandb-secret`)**:
  ```powershell
  make modal-s7-dryrun   # Preview full plan & cost estimate ($0 compute)
  make modal-s7-all      # Full 10 eval-seed matrix (140 runs + prep + CATE audits) with --detach
  ```

---

## 4. Seed Separation (`Rule 5`)

- **Tune / Calibration / Pilot Seeds (disjoint)**: `tune_seeds = [100, 101, 102, 103, 104]` (used for `Env-T` calibration, `C9` oracle, S3/S4 diagnostics, S5 development, and S6 `G5` pilot).
- **Held-Out Evaluation Seeds**: `eval_seeds = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]` (10 seeds used exclusively for Stage S7 matrix runs and Stage S8 hypothesis testing).

---

## 5. Summary of Assumptions, Calibrations & Deviations vs. Paper and Original Spec

See [README_EXTENSION.md](README_EXTENSION.md) for the full audit table of all locked configurations, protocol calibrations, fallback branches (`G-stab`, `G4`, `G5`), and implementation adjustments applied across Stages S0–S8.
