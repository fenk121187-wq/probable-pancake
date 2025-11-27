#!/usr/bin/env bash
set -euo pipefail
python -m src.agent0.train --config configs/default.yaml --mode debug
