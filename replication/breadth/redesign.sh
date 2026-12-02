#!/bin/sh
# Rebuild the architecture comparison with an explicit separation of selection and testing.
set -eu
cd "$(dirname "$0")"
core=$(cd .. && pwd)
PYTHON=${PYTHON:-python3}
JOBS=${JOBS:-4}
export PYTHON OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
MPLCONFIGDIR=${MPLCONFIGDIR:-"${TMPDIR:-/tmp}/commodity_forecasting_mpl"}
export MPLCONFIGDIR
mkdir -p "$MPLCONFIGDIR"
lock_hash=df3df1499bfcbf573810b97738984753eeaf8e3b434dacbab95a4cfd383a9e4f

calendar() {
    "$PYTHON" redesign_score/calendar_bench.py --prices data_external/prices.csv --bench-code bench \
        --calendars redesign_score/results --out redesign_score/benchmarks
}
history() {
    calendar
    "$PYTHON" redesign_pool/pooled_forecaster.py --mode historical --data data_external --calendar model/results --out redesign_pool/results
    "$PYTHON" redesign_pool/pooled_forecaster.py --mode lock --data data_external --calendar redesign_score/results \
        --state redesign_pool/frozen/state.joblib --out redesign_pool/frozen
    "$PYTHON" redesign_online/online_forecast.py --prices data_external/prices.csv \
        --calendar 'bench/results/forecasts_*.csv.gz' --stage history --out redesign_online/history
    sh redesign_score/select_frozen.sh
    "$PYTHON" redesign_online/verify_online.py --prices data_external/prices.csv --history redesign_online/history --out redesign_online/history/audit.json
}
incumbent() {
    "$PYTHON" redesign_incumbent/incumbent_later.py --root "$core" --compact-dir model \
        --prices data_external/prices.csv --out redesign_incumbent/results --jobs "$JOBS"
}
protected() {
    # Recheck the historical decision and immutable held-out candidates before issuance and scoring.
    sh redesign_score/select_frozen.sh
    "$PYTHON" redesign_pool/pooled_forecaster.py --mode issue --data data_external --calendar redesign_score/results \
        --state redesign_pool/frozen/state.joblib --out redesign_pool/protected
    "$PYTHON" redesign_online/online_forecast.py --prices data_external/prices.csv \
        --calendar 'redesign_score/benchmarks/forecasts_*.csv.gz' --stage protected \
        --frozen-decision redesign_online/history/choices.json --out redesign_online/protected
    score
}
score() {
    "$PYTHON" redesign_score/compare_architectures.py --root . protected --lock-hash "$lock_hash"
    "$PYTHON" qa/verify_protected.py --root . --out qa/results
}
curve() {
    "$PYTHON" redesign_curve/get_data.py
    "$PYTHON" redesign_curve/curve_fit.py
    "$PYTHON" redesign_curve/curve_score.py
    "$PYTHON" redesign_curve/roll_diagnostic.py
    "$PYTHON" redesign_curve/roll_controls.py
    "$PYTHON" qa/verify_curve.py --curve redesign_curve --out qa/results
    "$PYTHON" "$core/analyses/roll_replication/contract_audit.py" --study redesign_curve --out redesign_curve/results
}
figures() {
    "$PYTHON" redesign_graphs/protected_plot.py --scores redesign_score/protected_results --out "$core/generated_assets"
    "$PYTHON" redesign_graphs/curve_plot.py --scores redesign_curve/results --out "$core/generated_assets"
}
case "${1:-score}" in
    history) history ;;
    incumbent) incumbent ;;
    protected) protected ;;
    score) score ;;
    curve) curve ;;
    figures) figures ;;
    *) echo 'Usage: sh reproduce.sh redesign [history|incumbent|protected|score|curve|figures]' >&2; exit 2 ;;
esac
