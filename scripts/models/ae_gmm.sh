#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Main 02_ae_gmm (+ 00_ref_score) workflow (train -> predict -> evaluate -> plots + coverage).
# Usage: bash scripts/models/ae_gmm.sh [--ls-mode MODE ...] [--skip-dataset] [--skip-prefit]
modes=()
skip_dataset=0
skip_prefit=0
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
        --skip-prefit)
            skip_prefit=1
            shift
            ;;
        -h|--help)
            printf 'Usage: bash scripts/models/ae_gmm.sh [--ls-mode ls_group_1pb|ls_no_group ...] [--skip-dataset] [--skip-prefit]\n'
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
((skip_prefit)) || bash scripts/models/prefit.sh

name=02_ae_gmm
for mode in "${modes[@]}"; do
    uv run --locked python -u -m src.models.train --model "model_$name" \
        --campaign dcs_rr_muon --years 2024 2025 2026 --ls-mode "$mode"
    uv run --locked python -u -m src.models.predict \
        --checkpoint "output/03_models/02_train/$mode/$name" \
        --data output/01_data \
        --output "output/03_models/03_predict/$mode/$name" \
        --years 2024 2025 2026 --prompt-reco --reuse
    uv run --locked python -u -m src.models.evaluate_gmm \
        --input "output/03_models/03_predict/$mode/$name"
    uv run --locked python -m src.plotting.models.study_cases \
        --input "output/03_models/03_predict/$mode/$name"
    uv run --locked python -m src.plotting.models.good_runs \
        --input "output/03_models/03_predict/$mode/$name"
    uv run --locked python -m src.plotting.models.good_runs \
        --input "output/03_models/03_predict/$mode/00_ref_score"
    uv run --locked python -m src.plotting.dataset.coverage \
        --input "output/02_dataset/$mode"
done
