#!/usr/bin/env bash
# Reproduce every experiment block used in the paper (CPU only; about 2-3 h wall time on 16 logical cores).
set -u
cd "$(dirname "$0")/.."
L=outputs/logs
mkdir -p "$L"
run() { tag=$1; shift; python -u -m src.run --threads 2 --tag "$tag" "$@" > "$L/$tag.log" 2>&1; echo "$tag exit=$?"; }
run forecast_h1               --setting forecast --horizon 1  &
run forecast_h6               --setting forecast --horizon 6  &
run forecast_h24              --setting forecast --horizon 24 &
run forecast_h1_allcov        --setting forecast --horizon 1  --covariates all &
run forecast_h1_allcov_noclip --setting forecast --horizon 1  --covariates all --no-clip &
run nowcast_h1                --setting nowcast  --horizon 1  &
run forecast_h1_cv            --setting forecast --horizon 1  --cv --seeds 0 &
run forecast_h1_depth         --setting forecast --horizon 1  --eml-depths 2 4 &
wait
echo ALL_DONE
