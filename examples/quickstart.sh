#!/usr/bin/env bash
set -euo pipefail

python -m pip install -e ".[dev]"
python -m soh_prediction.train --epochs 10 --output-dir artifacts/quickstart
