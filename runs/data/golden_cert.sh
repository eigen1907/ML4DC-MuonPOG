#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Official annual CMS Golden certification masks, preserved verbatim.
UV_PROJECT_ENVIRONMENT=.venv-metadata uv run --managed-python --locked --only-group metadata python -m scripts.data.metadata golden "$@"
