#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Official Muon certification masks, including separate low-PU snapshots.
UV_PROJECT_ENVIRONMENT=.venv-metadata uv run --managed-python --locked --only-group metadata python -m scripts.data.metadata muon "$@"
