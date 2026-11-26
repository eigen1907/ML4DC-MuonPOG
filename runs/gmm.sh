#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Main deviance model only, for one quality condition and both LS modes.
campaign=${1:-01_rr_muon}
case "$campaign" in 01_rr_muon|02_json_dcs_rr_muon|03_json_golden_rr_all) ;;
    *) printf 'Unknown campaign: %s\n' "$campaign" >&2; exit 2 ;; esac
uv run --locked python -u -m scripts.select_complexity --campaign "$campaign"
name=03_ae_gmm_deviance
for mode in ls_group_1pb ls_no_group; do
    relative="$campaign/$mode/$name"
    bash runs/train.sh "model_$name" --campaign "$campaign" --years 2024 2025 2026 --ls-mode "$mode"
    bash runs/predict.sh "output/model/$relative" data/dials "output/predict/$relative" --years 2024 2025 2026 --prompt-reco --reuse
    uv run --locked python -m scripts.evaluate_gmm --input "output/predict/$relative"
    bash runs/plotting/components.sh --input "output/predict/$relative"
    bash runs/plotting/good_runs.sh --input "output/predict/$relative"
done
