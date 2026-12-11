#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Main 02_ae_gmm (+ 00_ref_score) workflow for both LS modes.
bash scripts/02_dataset/build.sh
bash scripts/03_models/01_prefit.sh
name=02_ae_gmm
for mode in ls_group_1pb ls_no_group; do
    bash scripts/03_models/02_train.sh "model_$name" --campaign dcs_rr_muon --years 2024 2025 2026 --ls-mode "$mode"
    bash scripts/03_models/03_predict.sh "output/03_models/02_train/$mode/$name" output/01_data \
        "output/03_models/03_predict/$mode/$name" --years 2024 2025 2026 --prompt-reco --reuse
    bash scripts/03_models/04_evaluate.sh --input "output/03_models/03_predict/$mode/$name"
    bash scripts/plotting/components.sh --input "output/03_models/03_predict/$mode/$name"
    bash scripts/plotting/good_runs.sh --input "output/03_models/03_predict/$mode/$name"
    bash scripts/plotting/good_runs.sh --input "output/03_models/03_predict/$mode/00_ref_score"
    bash scripts/plotting/coverage.sh --input "output/02_dataset/$mode"
done
