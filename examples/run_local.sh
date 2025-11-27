#!/usr/bin/env bash
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/agent0/train.py --config configs/default.yaml --mode debug
