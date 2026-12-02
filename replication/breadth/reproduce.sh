#!/bin/sh
# Recompute matched benchmark comparisons on the additional 12 markets.
set -eu
cd "$(dirname "$0")"
core=$(cd .. && pwd)
PYTHON=${PYTHON:-python3}
JOBS=${JOBS:-4}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
MPLCONFIGDIR=${MPLCONFIGDIR:-"${TMPDIR:-/tmp}/commodity_forecasting_mpl"}
export MPLCONFIGDIR
mkdir -p "$MPLCONFIGDIR"
mode=${1:-rescore}

data() {
    "$PYTHON" data_external/build_panel.py --data-dir data_external
    "$PYTHON" model/breadth_fit.py --root "$core" --prices data_external/prices.csv --out model/results --stage calendar --jobs "$JOBS"
}
fit_compact() {
    "$PYTHON" model/breadth_fit.py --root "$core" --prices data_external/prices.csv --out model/results --stage fit --jobs "$JOBS"
}
fit_wide() {
    "$PYTHON" wide/breadth_wide.py --root "$core" --prices data_external/prices.csv --compact-dir model --out wide/results --jobs "$JOBS"
}
baselines() {
    "$PYTHON" bench/benchmark_forecasts.py --prices data_external/prices.csv --model-results model/results --out bench/results
    "$PYTHON" combine/validation_blends.py --neural model/results --benchmarks bench/results --out combine/results
}
score() {
    # Expand the input files within Python; preserve the fixed full source universe even if a file is missing.
    forecasts=$1
    dest=$2
    shift 2
    "$PYTHON" stats/score_expansion.py --forecasts "$forecasts" --benchmarks 'bench/results/forecasts_*.csv.gz' --out "$dest" \
        --universe silver gasoline live_cattle brent cocoa coffee natural_gas heating_oil wheat corn soybeans sugar "$@"
}
compact_scores() {
    score 'model/results/forecasts_*.csv.gz' stats/results
    score 'combine/results/forecasts_*.csv.gz' stats/blend_results --focal blend_slff blend_direct blend_aux1 --matched-direct blend_direct
}
wide_scores() {
    score 'wide/results/forecasts.csv.gz' stats/wide_results --focal slff direct --years 2021 2023 2025 --allow-neural-subset
}
decomposition() {
    "$PYTHON" decomposition/correction_decomposition.py --model-dir model/results --benchmark-dir bench/results --out decomposition/results
}
figures() {
    "$PYTHON" stats/transfer_assets.py --compact stats/results --blend stats/blend_results --wide stats/wide_results --out "$core/generated_assets"
}
audit() {
    "$PYTHON" qa/wide_scale_sensitivity.py --wide wide/results --bench bench/results --out qa/results
    "$PYTHON" qa/verify_wide.py --prices data_external/prices.csv --wide wide/results --bench bench/results --stats stats/wide_results --out qa/results
    "$PYTHON" qa/verify_inference.py --model model/results --bench bench/results --blend combine/results --stats stats/results --out qa/results
    "$PYTHON" qa/independent_audit.py --prices data_external/prices.csv --model model/results --bench bench/results --stats stats/results --out qa/results
}
refit_checks() {
    "$PYTHON" qa/wide_refit.py --core "$core" --prices data_external/prices.csv --wide wide/results --out qa/results
    "$PYTHON" qa/refit_check.py --core "$core" --prices data_external/prices.csv --model model/results --out qa/results
    "$PYTHON" model/breadth_fit.py --root "$core" --prices data_external/prices.csv --out model/wti_control --stage fit --assets wti --years 2019 --seeds 11 --jobs 1
    "$PYTHON" model/check_anchor.py --root "$core" --check-dir model/wti_control
    "$PYTHON" wide/breadth_wide.py --root "$core" --prices data_external/prices.csv --compact-dir model --out wide/wti_control --assets wti --years 2021 --seeds 11 --jobs 1
    "$PYTHON" wide/verify_wide.py --root "$core" --control wide/wti_control --wide wide/results --compact model/results --out wide/results/verification.json
}
case "$mode" in
    data) data ;;
    fit-compact) fit_compact ;;
    fit-wide) fit_wide ;;
    benchmarks) baselines ;;
    compact-scores) compact_scores ;;
    wide-scores) wide_scores ;;
    audit) audit ;;
    refit-checks) refit_checks ;;
    figures) figures ;;
    decomposition) decomposition ;;
    rescore) data; baselines; compact_scores; wide_scores; decomposition; audit; figures ;;
    full) data; fit_compact; fit_wide; baselines; compact_scores; wide_scores; decomposition; audit; figures; refit_checks ;;
    *) echo 'Usage: sh breadth/reproduce.sh [rescore|full|data|fit-compact|fit-wide|benchmarks|compact-scores|wide-scores|audit|refit-checks|figures|decomposition]' >&2; exit 2 ;;
esac
