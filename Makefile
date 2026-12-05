.PHONY: pradan-guide ingest audit prepare sfd baseline train evaluate plan plan-replan onnx figures test demo all clean

PYTHON ?= python3

demo:
	@echo "Running DRISHTI zero-download end-to-end verification (physics -> U-Net -> A* -> ONNX)..."
	$(PYTHON) -m pytest -v tests/test_physics_and_mission.py tests/test_model_and_onnx.py tests/test_planning.py

pradan-guide:
	$(PYTHON) main.py pradan-guide

ingest:
	$(PYTHON) main.py ingest

audit:
	$(PYTHON) main.py audit

prepare:
	$(PYTHON) main.py prepare

sfd:
	$(PYTHON) main.py sfd

baseline:
	$(PYTHON) main.py baseline

train:
	$(PYTHON) main.py train

evaluate:
	$(PYTHON) main.py evaluate

plan:
	$(PYTHON) main.py plan

plan-replan:
	$(PYTHON) main.py plan-replan

onnx:
	$(PYTHON) main.py onnx

figures:
	$(PYTHON) main.py figures

test:
	$(PYTHON) -m pytest -v

all: ingest audit prepare sfd baseline train evaluate plan onnx figures test

clean:
	rm -rf data/processed outputs/reports outputs/figures outputs/models .pytest_cache
