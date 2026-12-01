.PHONY: test lint typecheck eval-mock eval-real report verify-reports

PYTHON ?= python

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src scripts tests

typecheck:
	$(PYTHON) -m mypy src

eval-mock:
	$(PYTHON) -m scripts.run_baselines --source builtin_sample --backend mock --output-dir outputs
	$(PYTHON) -m scripts.run_wake_sleep_loop --output-dir outputs

eval-real:
	$(PYTHON) -m scripts.eval_local_mab --config configs/local-qwen.yaml --parquet $${WS_HOME:-data}/bench/Conflict_Resolution-00000-of-00001.parquet --queries 50 --output reports/conflict-qwen05b-50q.json

report:
	$(PYTHON) -m scripts.verify_report_consistency

verify-reports: report
