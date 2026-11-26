#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# All RR component LS states, comments and causes; default years: 2024–2026.
UV_PROJECT_ENVIRONMENT=.venv-metadata uv run --managed-python --locked --only-group metadata --only-group kerberos python -m scripts.data.metadata rr "$@"
