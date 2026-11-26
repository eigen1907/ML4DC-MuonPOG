#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Side experiment only: reuse each campaign's run roles, no Gaussian Prefit.
if [[ $# -eq 0 ]]; then set -- 02_json_dcs_rr_muon; fi
for campaign in "$@"; do
    case "$campaign" in 01_rr_muon|02_json_dcs_rr_muon|03_json_golden_rr_all) ;;
        *) printf 'Unknown campaign: %s\n' "$campaign" >&2; exit 2 ;; esac
done
for campaign in "$@"; do
    for mode in ls_group_1pb ls_no_group; do
        folder="output/logs/$campaign/$mode"
        mkdir -p "$folder"
        printf 'Starting Flow Matching: %s/%s\n' "$campaign" "$mode"
        uv run --locked python -u -m scripts.flow_matching --campaign "$campaign" --ls-mode "$mode" \
            > "$folder/05_flow_matching.log" 2>&1
        bash runs/plotting/good_runs.sh --input "output/predict/$campaign/$mode/05_flow_matching" \
            > "$folder/05_flow_matching_good_runs.log" 2>&1
        printf 'Completed Flow Matching: %s/%s\n' "$campaign" "$mode"
    done
done
