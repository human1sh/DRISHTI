.PHONY: pradan-guide ingest audit prepare sfd baseline train evaluate plan plan-replan onnx figures test all clean

PYTHON ?= python3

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
