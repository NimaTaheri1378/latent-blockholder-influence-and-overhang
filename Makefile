PYTHON ?= python
CONFIG ?= configs/project.yml
MODE ?= smoke

.PHONY: install test scan smoke full-downstream figures dashboard summarize

install:
	$(PYTHON) -m pip install -e ".[wrds,ml,dev]"

test:
	PYTHONPATH=src $(PYTHON) -m pytest -q

scan:
	PYTHONPATH=src $(PYTHON) -m lbi.cli scan-secrets --config $(CONFIG)

smoke:
	PYTHONPATH=src $(PYTHON) -m lbi.cli pipeline --config $(CONFIG) --mode smoke

full-downstream:
	PYTHONPATH=src $(PYTHON) scripts/run_final_rebuild.py --config $(CONFIG) --mode full

figures:
	PYTHONPATH=src $(PYTHON) -m lbi.cli make-figures --config $(CONFIG) --mode $(MODE)

dashboard:
	PYTHONPATH=src $(PYTHON) -m lbi.cli make-dashboard --config $(CONFIG) --mode $(MODE)

summarize:
	PYTHONPATH=src $(PYTHON) scripts/summarize_results.py
