#!/usr/bin/env bash
# Rerun only the pure EML trees after the straight-through snapping fix, and add the positive-input
# variant (EML-pos). src/analyze.py merges each "<tag>_emlfix" block into "<tag>".
set -u
cd "$(dirname "$0")/.."
L=outputs/logs
mkdir -p "$L"
run() { tag=$1; shift; python -u -m src.run --threads 2 --tag "${tag}_emlfix" "$@" > "$L/${tag}_emlfix.log" 2>&1; echo "$tag exit=$?"; }
run forecast_h1               --setting forecast --horizon 1  --models EML-pure EML-pos &
run forecast_h6               --setting forecast --horizon 6  --models EML-pure EML-pos &
run forecast_h24              --setting forecast --horizon 24 --models EML-pure EML-pos &
run forecast_h1_allcov        --setting forecast --horizon 1  --covariates all --models EML-pure EML-pos &
run forecast_h1_allcov_noclip --setting forecast --horizon 1  --covariates all --no-clip --models EML-pure &
run nowcast_h1                --setting nowcast  --horizon 1  --models EML-pure EML-pos &
run forecast_h1_cv            --setting forecast --horizon 1  --cv --seeds 0 --models EML-pure EML-pos &
run forecast_h1_depth         --setting forecast --horizon 1  --eml-depths 2 4 --models EML-pure &
wait
echo ALL_DONE
