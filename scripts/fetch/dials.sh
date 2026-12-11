#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Fetch Muon0 per-LS Muons/ 1D histograms from DIALS into output/01_data/.
UV_PROJECT_ENVIRONMENT=.venv-dials exec uv run --managed-python --locked --only-group dials \
    python -u -m src.fetch.dials "$@"
