# Causal-Guided Adaptation on LunarLander (CausalXRL Extension)

Experimental codebase for **Causal-Guided Adaptation on LunarLander** (extending Nhóm 19's replication of *CausalXRL: Explainable Reinforcement Learning through Causal Graph Reasoning*).

> [!NOTE]
> The original `Mục 3` replication documentation has been preserved in [README_MUC3.md](README_MUC3.md).

## Current Status
- **Branch**: `feat/causal-adaptation`
- **Stage S0 (Bootstrap)**: Pinned Python 3.11 CPU environment (`requirements.txt`, `requirements-lock.txt`) and Modal containers (`modal_app/images.py`).

## Quick Setup (Local Python 3.11)
```powershell
uv venv .venv --python 3.11
uv pip install --python .venv\Scripts\python.exe --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r requirements.txt
.venv\Scripts\python.exe -m pytest tests/test_s0_bootstrap.py
```

## Cloud Execution (Modal + W&B)
```powershell
.venv\Scripts\modal.exe run scripts/verify_s0_modal.py
```

