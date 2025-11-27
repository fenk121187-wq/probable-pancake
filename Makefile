PY=python3

.PHONY: install test run-local

install:
	$(PY) -m pip install -r requirements.txt

test:
	$(PY) -m pytest -q

run-local:
	$(PY) src/agent0/train.py --config configs/default.yaml --mode debug
