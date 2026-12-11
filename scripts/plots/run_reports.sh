#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Generate Muon-6 Fail & All-Good Golden-JSON run tables and 1-slide-per-run Muon PDFs.
exec uv run --locked python -m src.plotting.slides.run_reports "$@"
