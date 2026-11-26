#!/usr/bin/env bash
# Control models for the EML-hybrid attribution question (added after peer review).
set -u
cd "$(dirname "$0")/.."
L=outputs/logs
run() { tag=$1; shift; python -u -m src.run --threads 3 --tag "${tag}_ctrl" "$@" > "$L/${tag}_ctrl.log" 2>&1; echo "$tag exit=$?"; }
for h in 1 6 24; do
  run "forecast_h$h" --setting forecast --horizon $h --models "Linear (Adam)" "MLP-hybrid" &
done
wait
echo ALL_DONE
