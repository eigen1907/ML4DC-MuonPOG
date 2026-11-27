#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Same data and architecture as 03/04, with exactly 16 Gaussians for every ME.
campaign=${1:-02_json_dcs_rr_muon}
for mode in ls_group_1pb ls_no_group; do
    for name in 03-2_ae_gmm_deviance_16gaussian 04-2_ae_gmm_deviance_norm_me_16gaussian; do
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
done
