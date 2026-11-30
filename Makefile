.PHONY: pradan-guide ingest audit prepare baseline train evaluate plan onnx test all clean

PYTHON ?= python3

pradan-guide:
	$(PYTHON) main.py pradan-guide

ingest:
	$(PYTHON) main.py ingest

audit:
	$(PYTHON) main.py audit

prepare:
	$(PYTHON) main.py prepare

baseline:
	$(PYTHON) main.py baseline

train:
	$(PYTHON) main.py train

evaluate:
	$(PYTHON) main.py evaluate

plan:
	$(PYTHON) main.py plan

onnx:
	$(PYTHON) main.py onnx

test:
	$(PYTHON) -m pytest -v

all: ingest audit prepare baseline train evaluate plan onnx test

clean:
	rm -rf data/processed outputs/reports outputs/figures outputs/models .pytest_cache
