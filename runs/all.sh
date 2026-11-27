#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
trap 'pipeline_status=$?; if ((pipeline_status)); then printf "Pipeline failed (exit %d)\n" "$pipeline_status" >&2; fi' EXIT

if [[ $# -eq 0 ]]; then set -- 01_rr_muon 02_json_dcs_rr_muon 03_json_golden_rr_all; fi
campaigns=("$@")
gaussian_counts=$(uv run --locked python -c 'from scripts.models.complexity import CANDIDATES; print(", ".join(map(str, CANDIDATES)))')
for campaign in "${campaigns[@]}"; do
    case "$campaign" in 01_rr_muon|02_json_dcs_rr_muon|03_json_golden_rr_all) ;;
        *) printf 'Unknown campaign: %s\n' "$campaign" >&2; exit 2 ;; esac
    mkdir -p "output/logs/$campaign"
    printf 'Selecting Gaussian counts: %s (K=%s, full grid)\n' "$campaign" "$gaussian_counts"
    uv run --locked python -u -m scripts.select_complexity --campaign "$campaign" \
        > "output/logs/$campaign/complexity.log" 2>&1
done
# Finish both 2feat modes before Prefit; 03 supplies the remaining GMM references.
for name in 01_ae_2feat 03_ae_gmm_deviance 02_ae_gmm_mse 04_ae_gmm_deviance_norm_me; do
    for mode in ls_group_1pb ls_no_group; do
        for campaign in "${campaigns[@]}"; do
            relative="$campaign/$mode"
            mkdir -p "output/logs/$relative"
            printf 'Starting %s/%s\n' "$relative" "$name"
            (
                bash runs/train.sh "model_$name" --campaign "$campaign" --years 2024 2025 2026 --ls-mode "$mode"
                bash runs/predict.sh "output/model/$relative/$name" data/dials \
                    "output/predict/$relative/$name" --years 2024 2025 2026 --prompt-reco --reuse
                if [[ "$name" == *_ae_gmm* ]]; then
                    uv run --locked python -m scripts.evaluate_gmm --input "output/predict/$relative/$name"
                    bash runs/plotting/components.sh --input "output/predict/$relative/$name"
                else
                    bash runs/plotting/scores.sh --input "output/predict/$relative/$name"
                fi
                if [[ "$name" == 01_ae_2feat || "$name" == *_ae_gmm* ]]; then
                    bash runs/plotting/good_runs.sh --input "output/predict/$relative/$name"
                fi
                if [[ "$name" == 03_ae_gmm_deviance ]]; then
                    bash runs/plotting/good_runs.sh --input "output/predict/$relative/00_ref_score"
                    bash runs/plotting/coverage.sh --input "output/dataset/$relative"
                fi
            ) > "output/logs/$relative/$name.log" 2>&1
            printf 'Completed %s/%s\n' "$relative" "$name"
        done
    done
done
printf 'Quality campaign comparisons completed\n'
