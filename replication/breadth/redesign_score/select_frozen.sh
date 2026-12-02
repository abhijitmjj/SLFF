#!/bin/sh
set -eu
study_root=$(cd "$(dirname "$0")/.." && pwd)
cd "$study_root"
"${PYTHON:-python3}" redesign_score/compare_architectures.py --root . select \
  --freeze-input redesign_pool/protocol.md \
  --freeze-input redesign_pool/pooled_forecaster.py \
  --freeze-input 'redesign_pool/frozen/*' \
  --freeze-input 'redesign_pool/results/choices.csv' \
  --freeze-input 'redesign_pool/results/attenuation.csv' \
  --freeze-input redesign_online/POLICY.md \
  --freeze-input redesign_online/online_forecast.py \
  --freeze-input redesign_online/history/choices.json \
  --freeze-input redesign_score/calendar_bench.py \
  --freeze-input bench/benchmark_forecasts.py \
  --freeze-input data_external/manifest.json \
  --freeze-input stats/score_expansion.py
