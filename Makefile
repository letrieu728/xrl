# Causal-Guided Adaptation on LunarLander (CausalXRL Extension)
# Compatible with GNU Make on Windows (override PYTHON/MODAL if using Linux/WSL).

PYTHON ?= .venv/Scripts/python.exe
MODAL  ?= .venv/Scripts/modal.exe
SEED   ?= 100
EVAL_SEEDS ?= 10

.PHONY: help setup test smoke gates-check s8-aggregate s8-figures s8 \
        modal-s0 modal-s2 modal-s3 modal-s4 modal-s5 modal-s5-g4 modal-s6-g5 \
        modal-s7-dryrun modal-s7-prep modal-s7-matrix modal-s7-all modal-s7-tune

help:
	@echo "Targets:"
	@echo "  setup           Create Python 3.11 .venv and install pinned CPU dependencies"
	@echo "  test            Run full local pytest verification suite"
	@echo "  smoke           Run local E1 C1 vs C4 mini smoke run (rl/run.py)"
	@echo "  gates-check     Verify and summarize all gate JSON reports (g1b,g2b,g3,gstab,g4,g5)"
	@echo "  s8              Reproduce Stage S8 statistical tables (runs/s8_analysis.json) & figures"
	@echo "  modal-s7-dryrun Preview Stage S7 Modal execution plan & cost estimate (0 credits)"
	@echo "  modal-s7-all    Launch full 10-eval-seed Stage S7 matrix on Modal (--detach)"

setup:
	uv venv .venv --python 3.11
	uv pip install --python $(PYTHON) --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -r requirements.txt

test:
	$(PYTHON) -m pytest -q

smoke:
	$(PYTHON) -m pytest rl/tests/test_budget_accounting.py rl/tests/test_shaping.py -v

gates-check:
	$(PYTHON) -c "import json, glob; [print(p, '-> passed:', json.load(open(p)).get('passed')) for p in sorted(glob.glob('runs/gates/*.json'))]"

s8-aggregate:
	$(PYTHON) -m analysis.aggregate

s8-figures:
	$(PYTHON) -m analysis.figures

s8: s8-aggregate s8-figures

modal-s0:
	$(MODAL) run scripts/verify_s0_modal.py

modal-s2:
	$(MODAL) run --detach scripts/run_s2_modal.py

modal-s3:
	$(MODAL) run --detach scripts/run_s3_modal.py

modal-s4:
	$(MODAL) run --detach scripts/run_s4_modal.py

modal-s5:
	$(MODAL) run --detach scripts/run_s5_modal.py

modal-s5-g4:
	$(MODAL) run scripts/run_s5_g4_fallback_modal.py

modal-s6-g5:
	$(MODAL) run --detach scripts/run_s6_g5_modal.py

modal-s7-dryrun:
	$(MODAL) run modal_app/orchestrator.py --phase dry-run --n-eval-seeds $(EVAL_SEEDS)

modal-s7-prep:
	$(MODAL) run --detach modal_app/orchestrator.py --phase prep-eval --n-eval-seeds $(EVAL_SEEDS)

modal-s7-matrix:
	$(MODAL) run --detach modal_app/orchestrator.py --phase matrix --n-eval-seeds $(EVAL_SEEDS)

modal-s7-all:
	$(MODAL) run --detach modal_app/orchestrator.py --phase all --n-eval-seeds $(EVAL_SEEDS)

modal-s7-tune:
	$(MODAL) run --detach modal_app/orchestrator.py --phase tune-sweep

