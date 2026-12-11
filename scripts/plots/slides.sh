#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

# Generate presentation figures (slides) and/or individual ME heatmaps (mes).
# Usage: bash scripts/plots/slides.sh [slides|mes|all] [OPTIONS]
target="slides"
if (($# > 0)) && [[ "$1" != --* ]]; then
    target=$1
    shift
fi

case "$target" in
    slides)
        exec uv run --locked python -m src.plotting.slides.slides "$@"
        ;;
    mes)
        exec uv run --locked python -m src.plotting.slides.mes "$@"
        ;;
    all)
        uv run --locked python -m src.plotting.slides.slides
        uv run --locked python -m src.plotting.slides.mes
        ;;
    *)
        printf 'Unknown target: %s (expected: slides | mes | all)\n' "$target" >&2
        exit 2
        ;;
esac
