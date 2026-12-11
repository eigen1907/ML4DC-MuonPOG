#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

# Build filtered, split, and grouped datasets under output/02_dataset/.
# Pass --plots to also generate dataset luminosity (and coverage, if 02_ae_gmm exists) plots.
with_plots=0
build_args=()
for arg in "$@"; do
    if [[ "$arg" == "--plots" ]]; then
        with_plots=1
    else
        build_args+=("$arg")
    fi
done

if ((${#build_args[@]} > 0)); then
    uv run --locked python -u -m src.dataset.build "${build_args[@]}"
else
    uv run --locked python -u -m src.dataset.build
fi

if ((with_plots)); then
    uv run --locked python -m src.plotting.dataset.luminosity
    for mode in ls_group_1pb ls_no_group; do
        if [[ -f "output/03_models/02_train/$mode/02_ae_gmm/model.pt" && -f "output/02_dataset/$mode/ls_splits.parquet" ]]; then
            uv run --locked python -m src.plotting.dataset.coverage --input "output/02_dataset/$mode"
        fi
    done
fi
