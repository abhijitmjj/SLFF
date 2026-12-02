#!/bin/sh
# Build the observed-data forecast experiments and manuscript assets.
set -eu
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
JOBS=${JOBS:-3}
export PYTHON JOBS OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
MPLCONFIGDIR=${MPLCONFIGDIR:-"${TMPDIR:-/tmp}/slff_matplotlib"}; export MPLCONFIGDIR
mkdir -p "$MPLCONFIGDIR"
mode=${1:-all}

diagnostics() {
    "$PYTHON" extensions/width_panel.py --root . --out diagnostics/width
    "$PYTHON" extensions/scope_extension.py --replication-root . --out diagnostics
    "$PYTHON" extensions/factors_perturb.py --study-root . --out diagnostics
    "$PYTHON" extensions/calendar_response.py --study-root . --out diagnostics
}

studies() {
    stage=$1
    if [ "$stage" = fit ]; then
        "$PYTHON" analyses/aux/aux_fit.py --root . --out studies/aux --jobs "$JOBS"
        "$PYTHON" analyses/code/code_ablation.py --root . --out studies/code
    else
        "$PYTHON" analyses/aux/aux_score.py --root . --out studies/aux
        "$PYTHON" analyses/code/code_ablation.py --root . --out studies/code --score-only
    fi
    if [ "$stage" = fit ]; then
        "$PYTHON" analyses/wide/wide_experiment.py --root . --out studies/wide --jobs "$JOBS"
    else
        "$PYTHON" analyses/wide/wide_experiment.py --root . --out studies/wide --summary-only
    fi
    "$PYTHON" analyses/wide/wide_epochzero.py --root . --wide-results studies/wide --out studies/wide/epochzero
    "$PYTHON" analyses/inference/inference_audit.py --root . --out studies/inference
    "$PYTHON" analyses/inference/inference_gold_exact.py --root . --out studies/inference
    "$PYTHON" analyses/drift/drift_check.py --root . --short-dir diagnostics/width --out studies/drift
}

assets() {
    mkdir -p generated_assets
    "$PYTHON" extensions/forecast_assets.py . --out generated_assets
    "$PYTHON" extensions/factors_figure.py --study-root . --out generated_assets/factors_inventory.pdf
    "$PYTHON" analyses/aux/aux_table.py --results studies/aux --out generated_assets/aux_table.tex
    "$PYTHON" analyses/overview/paper_overview.py --root . --out generated_assets
    "$PYTHON" analyses/overview/inference_plot.py --root . --out generated_assets
    "$PYTHON" analyses/figures/make_figures.py --root . --out generated_assets
    "$PYTHON" analyses/figures/teacher_paths.py --out generated_assets/teacher_paths.pdf
    "$PYTHON" analyses/figures/factor_identity_plot.py --root . --out generated_assets
    "$PYTHON" analyses/drift/drift_compare_budgets.py --drift-dir studies/drift --wide-forecasts studies/wide/all_forecasts.csv.gz --out generated_assets
    cp generated_assets/drift_budget_gold_components.csv studies/drift/drift_budget_gold_components.csv
    rm generated_assets/drift_budget_gold_components.csv
    "$PYTHON" - <<'PY'
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path('analyses/wide').resolve()))
from wide_summarize import curves_plot
curves_plot(pd.read_csv('studies/wide/all_curves.csv'),Path('generated_assets'))
PY
    cp studies/code/code_table.tex studies/wide/wide_table.tex studies/wide/epochzero/epochzero_table.tex generated_assets/
    "$PYTHON" analyses/packaging/primary_tables.py --root . --out generated_assets
}

paper() {
    target=${1:-both}
    case "$target" in
        teacher|roll) papers="$target" ;;
        both) papers="teacher roll" ;;
        *) echo 'Expected paper name: teacher, roll or both' >&2; return 2 ;;
    esac
    for name in $papers; do
        (cd "papers/$name" && pdflatex -halt-on-error -interaction=nonstopmode main.tex &&
            pdflatex -halt-on-error -interaction=nonstopmode main.tex)
    done
}

publish_assets() {
    for generated in generated_assets/*.pdf generated_assets/*.tex; do
        test -f "$generated" || continue
        name=${generated##*/}
        for paper_dir in papers/teacher papers/roll; do
            if [ -f "$paper_dir/$name" ]; then cp "$generated" "$paper_dir/$name"; fi
        done
    done
}

review_figures() {
    "$PYTHON" analyses/figures/forecast_size.py --package . --out studies/forecast_size
    cp studies/forecast_size/wide_forecast_size.pdf generated_assets/
    "$PYTHON" analyses/recurrent_calibration/calibration_figure.py --results studies/recurrent_calibration --out generated_assets
    "$PYTHON" analyses/roll_replication/roll_figures.py --study breadth/redesign_curve --out generated_assets
    publish_assets
}

all_figures() {
    assets
    sh breadth/reproduce.sh figures
    sh breadth/redesign.sh figures
    review_figures
}

recurrent() {
    calib=studies/recurrent_calibration
    case "${1:-score}" in
        score) "$PYTHON" analyses/recurrent_calibration/score_control.py --root . --stored "$calib" --out "$calib" ;;
        fit)
            parts=$(mktemp -d "${TMPDIR:-/tmp}/recurrent-validation.XXXXXXXX")
            trap 'rm -rf "$parts"' EXIT
            "$PYTHON" analyses/recurrent_calibration/replay_validation.py --root . --parts "$parts" --jobs "$JOBS"
            "$PYTHON" analyses/recurrent_calibration/score_control.py --root . --parts "$parts" --out "$calib"
            rm -rf "$parts"
            trap - EXIT ;;
        check) "$PYTHON" verification/check_recurrent_calibration.py --study "$calib" --out verification/recurrent_calibration.json ;;
        *) echo 'Expected recurrent action: score, fit, or check' >&2; return 2 ;;
    esac
}

foundation() {
    bolt=studies/foundation
    case "${1:-score}" in
        forecast)
            test -n "${BOLT_WEIGHTS:-}" || { echo 'Set BOLT_WEIGHTS to the directory containing the checkpoint and config described in studies/foundation/README.md.' >&2; return 2; }
            "$PYTHON" "$bolt/forecast_bolt.py" --prices breadth/data_external/prices.csv \
                --benchmarks breadth/redesign_score/benchmarks --weights "$BOLT_WEIGHTS" --out "$bolt/forecasts.csv.gz"
            ;;
        score) ;;
        *) echo 'Expected foundation action: forecast or score' >&2; return 2 ;;
    esac
    "$PYTHON" "$bolt/score_bolt.py" --forecasts "$bolt/forecasts.csv.gz" \
        --incumbent breadth/redesign_incumbent/results --pooled breadth/redesign_pool/protected --out "$bolt"
}

case "$mode" in
    recurrent) recurrent "${2:-score}" ;;
    foundation) foundation "${2:-score}" ;;
    redesign) sh breadth/redesign.sh "${2:-score}" ;;
    breadth) sh breadth/reproduce.sh "${2:-rescore}" ;;
    inputs|fit|score) sh core_reproduce.sh "$mode" ;;
    paper) paper "${2:-both}" ;;
    diagnostics) diagnostics ;;
    studies) studies fit ;;
    rescore) studies score; sh breadth/reproduce.sh rescore; sh breadth/redesign.sh score; recurrent score; foundation score ;;
    figures) all_figures ;;
    all) sh core_reproduce.sh all; diagnostics; studies fit; assets; sh breadth/reproduce.sh full; sh breadth/redesign.sh history; sh breadth/redesign.sh incumbent; sh breadth/redesign.sh protected; sh breadth/redesign.sh curve; sh breadth/redesign.sh figures; recurrent fit; foundation score; review_figures; paper ;;
    *) echo 'Usage: sh reproduce.sh [all|inputs|fit|score|diagnostics|studies|rescore|figures|paper [teacher|roll]|recurrent [score|fit|check]|foundation [score|forecast]|breadth [rescore|full]|redesign [history|incumbent|protected|score|curve|figures]]' >&2; exit 2 ;;
esac
