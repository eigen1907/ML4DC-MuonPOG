#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Collect official CMS metadata snapshots into metadata/.
# Subcommands: dcs | golden | muon | special | oms | oms_runs | rr
if [[ $# -lt 1 ]]; then
    printf 'Usage: bash scripts/fetch/metadata.sh <dcs|golden|muon|special|oms|oms_runs|rr> [OPTIONS]\n' >&2
    exit 2
fi

groups=(--only-group metadata)
if [[ "$1" == "rr" ]]; then
    groups+=(--only-group kerberos)
fi

UV_PROJECT_ENVIRONMENT=.venv-metadata exec uv run --managed-python --locked "${groups[@]}" \
    python -m src.fetch.metadata "$@"
