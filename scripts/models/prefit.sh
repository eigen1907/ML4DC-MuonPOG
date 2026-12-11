#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Select per-ME Gaussian component counts K in {2, 4, 8, 16, 32} on reserved runs.
exec uv run --locked python -u -m src.prefit.complexity --campaign dcs_rr_muon "$@"
