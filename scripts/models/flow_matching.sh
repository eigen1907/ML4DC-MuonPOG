#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Flow Matching side experiment (03_flow_matching) workflow.
# Usage: bash scripts/models/flow_matching.sh [--ls-mode MODE ...] [--skip-dataset]
modes=()
skip_dataset=0
while (($# > 0)); do
    case "$1" in
        --ls-mode)
            [[ $# -ge 2 ]] || { printf 'Missing value for --ls-mode\n' >&2; exit 2; }
            modes+=("$2")
            shift 2
            ;;
        --skip-dataset)
            skip_dataset=1
            shift
            ;;
        -h|--help)
            printf 'Usage: bash scripts/models/flow_matching.sh [--ls-mode ls_group_1pb|ls_no_group ...] [--skip-dataset]\n'
            exit 0
            ;;
        *)
            printf 'Unknown option: %s\n' "$1" >&2
            exit 2
            ;;
    esac
done
if ((${#modes[@]} == 0)); then
    modes=(ls_group_1pb ls_no_group)
fi

((skip_dataset)) || bash scripts/dataset.sh

for mode in "${modes[@]}"; do
    uv run --locked python -u -m src.models.flow_matching --campaign dcs_rr_muon --ls-mode "$mode"
    uv run --locked python -m src.plotting.models.good_runs \
        --input "output/03_models/03_predict/$mode/03_flow_matching"
done
