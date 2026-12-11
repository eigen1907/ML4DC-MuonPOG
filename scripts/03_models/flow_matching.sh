#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Flow Matching side experiment (03_flow_matching) for both LS modes.
bash scripts/02_dataset/build.sh
for mode in ls_group_1pb ls_no_group; do
    mkdir -p "output/logs/$mode"
    printf 'Starting Flow Matching: %s\n' "$mode"
    uv run --locked python -u -m src.models.flow_matching --campaign dcs_rr_muon --ls-mode "$mode" \
        > "output/logs/$mode/03_flow_matching.log" 2>&1
    bash scripts/plotting/good_runs.sh --input "output/03_models/03_predict/$mode/03_flow_matching" \
        > "output/logs/$mode/03_flow_matching_good_runs.log" 2>&1
    printf 'Completed Flow Matching: %s\n' "$mode"
done
