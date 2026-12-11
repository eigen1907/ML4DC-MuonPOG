#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
trap 'pipeline_status=$?; if ((pipeline_status)); then printf "Pipeline failed (exit %d)\n" "$pipeline_status" >&2; fi' EXIT

mkdir -p output/logs
printf '02_dataset: building filtered, split, and grouped datasets\n'
bash scripts/dataset.sh --plots > output/logs/02_dataset.log 2>&1

gaussian_counts=$(uv run --locked python -c 'from src.prefit.complexity import CANDIDATES; print(", ".join(map(str, CANDIDATES)))')
printf '01_prefit: selecting Gaussian counts (K=%s)\n' "$gaussian_counts"
bash scripts/models/prefit.sh > output/logs/01_prefit.log 2>&1

for mode in ls_group_1pb ls_no_group; do
    mkdir -p "output/logs/$mode"

    printf 'Starting %s/01_ae_2feat\n' "$mode"
    bash scripts/models/ae_2feat.sh --ls-mode "$mode" --skip-dataset --skip-prefit \
        > "output/logs/$mode/01_ae_2feat.log" 2>&1
    printf 'Completed %s/01_ae_2feat\n' "$mode"

    printf 'Starting %s/02_ae_gmm (+ 00_ref_score)\n' "$mode"
    bash scripts/models/ae_gmm.sh --ls-mode "$mode" --skip-dataset --skip-prefit \
        > "output/logs/$mode/02_ae_gmm.log" 2>&1
    printf 'Completed %s/02_ae_gmm\n' "$mode"

    printf 'Starting %s/03_flow_matching\n' "$mode"
    bash scripts/models/flow_matching.sh --ls-mode "$mode" --skip-dataset \
        > "output/logs/$mode/03_flow_matching.log" 2>&1
    printf 'Completed %s/03_flow_matching\n' "$mode"
done

printf 'Rendering run reports (ls_group_1pb/02_ae_gmm)\n'
bash scripts/plots/run_reports.sh > output/logs/run_reports.log 2>&1
printf 'Full pipeline completed\n'
