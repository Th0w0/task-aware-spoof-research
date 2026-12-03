check:
	PYTHONPATH=src python -m unittest discover -s tests -v
	PYTHONPATH=src python -m task_aware.audit check-config configs/baseline.json
	python scripts/check_tracked.py
