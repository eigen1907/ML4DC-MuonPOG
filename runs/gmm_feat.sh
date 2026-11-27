#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Change only the training objective; reuse adaptive prefits and raw-deviance scoring.
campaign=${1:-02_json_dcs_rr_muon}
name=03-1_ae_gmm_deviance_feat
for mode in ls_group_1pb ls_no_group; do
    relative="$campaign/$mode/$name"
    mkdir -p "output/logs/$campaign/$mode"
    printf 'Starting %s\n' "$relative"
    (
        bash runs/train.sh "model_$name" --campaign "$campaign" --years 2024 2025 2026 --ls-mode "$mode"
        bash runs/predict.sh "output/model/$relative" data/dials "output/predict/$relative" \
            --years 2024 2025 2026 --prompt-reco --reuse
        uv run --locked python -m scripts.evaluate_gmm --input "output/predict/$relative"
        bash runs/plotting/components.sh --input "output/predict/$relative"
        bash runs/plotting/good_runs.sh --input "output/predict/$relative"
    ) > "output/logs/$relative.log" 2>&1
    printf 'Completed %s\n' "$relative"
done
