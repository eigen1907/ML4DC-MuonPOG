#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
trap 'pipeline_status=$?; if ((pipeline_status)); then printf "Pipeline failed (exit %d)\n" "$pipeline_status" >&2; fi' EXIT

mkdir -p output/logs
printf '02_dataset: building filtered, split, and grouped datasets\n'
bash scripts/02_dataset/build.sh > output/logs/02_dataset.log 2>&1

gaussian_counts=$(uv run --locked python -c 'from src.prefit.complexity import CANDIDATES; print(", ".join(map(str, CANDIDATES)))')
printf '01_prefit: selecting Gaussian counts (K=%s)\n' "$gaussian_counts"
bash scripts/03_models/01_prefit.sh > output/logs/01_prefit.log 2>&1

for name in 01_ae_2feat 02_ae_gmm; do
    for mode in ls_group_1pb ls_no_group; do
        mkdir -p "output/logs/$mode"
        printf 'Starting %s/%s\n' "$mode" "$name"
        (
            bash scripts/03_models/02_train.sh "model_$name" --campaign dcs_rr_muon --years 2024 2025 2026 --ls-mode "$mode"
            bash scripts/03_models/03_predict.sh "output/03_models/02_train/$mode/$name" output/01_data \
                "output/03_models/03_predict/$mode/$name" --years 2024 2025 2026 --prompt-reco --reuse
            if [[ "$name" == 02_ae_gmm ]]; then
                bash scripts/03_models/04_evaluate.sh --input "output/03_models/03_predict/$mode/$name"
                bash scripts/plotting/components.sh --input "output/03_models/03_predict/$mode/$name"
            else
                bash scripts/plotting/scores.sh --input "output/03_models/03_predict/$mode/$name"
            fi
            bash scripts/plotting/good_runs.sh --input "output/03_models/03_predict/$mode/$name"
            if [[ "$name" == 02_ae_gmm ]]; then
                bash scripts/plotting/good_runs.sh --input "output/03_models/03_predict/$mode/00_ref_score"
                bash scripts/plotting/coverage.sh --input "output/02_dataset/$mode"
            fi
        ) > "output/logs/$mode/$name.log" 2>&1
        printf 'Completed %s/%s\n' "$mode" "$name"
    done
done

bash scripts/03_models/flow_matching.sh
printf 'Full pipeline completed\n'
