#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Re-generate model diagnostic plots from saved predictions without retraining.
# Usage: bash scripts/plots/replot_model.sh <scores|study_cases|good_runs|all> --input <predict_dir> [OPTIONS]
if [[ $# -lt 1 ]]; then
    printf 'Usage: bash scripts/plots/replot_model.sh <scores|study_cases|good_runs|all> [OPTIONS]\n' >&2
    exit 2
fi

target=$1
shift

case "$target" in
    scores)
        exec uv run --locked python -m src.plotting.models.scores "$@"
        ;;
    study_cases)
        exec uv run --locked python -m src.plotting.models.study_cases "$@"
        ;;
    good_runs)
        exec uv run --locked python -m src.plotting.models.good_runs "$@"
        ;;
    all)
        uv run --locked python -m src.plotting.models.scores "$@"
        uv run --locked python -m src.plotting.models.good_runs "$@"
        # study_cases only applies to 02_ae_gmm (default when --input is omitted).
        input_dir=""
        expect_input=0
        for arg in "$@"; do
            if ((expect_input)); then
                input_dir="$arg"
                break
            fi
            if [[ "$arg" == "--input" ]]; then
                expect_input=1
            fi
        done
        if [[ -z "$input_dir" || "$(basename "$input_dir")" == "02_ae_gmm" ]]; then
            uv run --locked python -m src.plotting.models.study_cases "$@"
        fi
        ;;
    *)
        printf 'Unknown target: %s (expected: scores | study_cases | good_runs | all)\n' "$target" >&2
        exit 2
        ;;
esac
