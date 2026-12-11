#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

exec uv run --locked python -u -m src.prefit.select_complexity --campaign dcs_rr_muon "$@"
