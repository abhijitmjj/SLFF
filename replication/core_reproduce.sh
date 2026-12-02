#!/bin/sh
# SLFF: run on public observations in the root of an unpacked replication archive.
set -eu
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3}
JOBS=${JOBS:-3}
export PYTHON JOBS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg
mode=${1:-all}
case "$mode" in
    all|fit|score|inputs|paper) ;;
    *) echo 'Usage: sh core_reproduce.sh [inputs|fit|score|all|paper]' >&2; exit 2 ;;
esac

expand_snapshot() {
    # Work with archives that package individual dated CSVs as .csv.gz.
    "$PYTHON" - <<'PY'
import gzip
import shutil
from pathlib import Path
for base in ['data','output','output_2026','contract_check','results']:
    for fp in Path(base).rglob('*.csv.gz'):
        dest=fp.with_suffix('')
        if dest.exists() or dest.parent.name=='lstm_panel': continue
        is_input = base=='data' or (
            dest.name in {'predictions.csv','latents.csv','ci_patch_predictions.csv',
                          'prices.csv','COPPER.csv','CRUDE_W.csv','GOLD.csv'})
        if is_input:
            with gzip.open(fp,'rb') as reader, dest.open('wb') as writer:
                shutil.copyfileobj(reader,writer)
PY
}

inputs() {
    mkdir -p data contract_check results
    if [ ! -f data/zeri_Rame.csv ] && [ -f data/prices.csv ] &&
       [ -f data/prices_to_2026_10.csv ] && [ -f data/external_volatility.csv ]; then
        echo 'Using frozen processed market-price and volatility panels.'
    else
        "$PYTHON" src/zeri_prices.py
    fi
    if [ -f data/aux_DGS2.csv ] && [ -f data/aux_DGS10.csv ] && [ -f data/aux_DEXUSEU.csv ]; then
        "$PYTHON" src/public_covariates.py
    elif [ ! -f data/aux_asof.csv ]; then
        "$PYTHON" src/public_covariates.py --refresh
    fi
    "$PYTHON" src/fomc_calendar.py
    if [ ! -f data/eia_inventory.csv ]; then "$PYTHON" src/eia_inventory_data.py; fi
    if [ -f contract_check/COPPER.csv ] && [ -f contract_check/GOLD.csv ] &&
       [ -f contract_check/CRUDE_W.csv ]; then
        "$PYTHON" src/contract_probe.py
    else
        "$PYTHON" src/contract_probe.py --fetch
    fi
    "$PYTHON" src/check_cutoffs.py
}

fit() {
    "$PYTHON" src/run_all.py --prices data/prices.csv --features data/aux_asof.csv --out output --seeds 11 29 47 --jobs "$JOBS"
    "$PYTHON" src/run_all.py --prices data/prices_to_2026_10.csv --features data/aux_asof.csv --out output_2026 --years 2026 --test-start 2026-02-17 --test-end 2026-10-23 --seeds 11 29 47 --jobs "$JOBS"
    "$PYTHON" src/run_all.py --prices contract_check/prices.csv --features data/aux_asof.csv --out contract_check/output --years 2013 2015 2017 2019 2021 2023 --models slff direct_sparse persistence --seeds 11 --jobs "$JOBS"
    "$PYTHON" src/ci_patch.py --prices data/prices.csv --out results
    "$PYTHON" src/ci_patch.py --prices data/prices_to_2026_10.csv --out results/forward2026_ci --years 2026
    "$PYTHON" src/ci_patch.py --prices contract_check/prices.csv --out contract_check/ci
    "$PYTHON" src/lstm_check.py --prices data/prices.csv --features data/aux_asof.csv --year 2025 --output results
    "$PYTHON" src/lstm_panel.py --jobs "$JOBS"
    "$PYTHON" src/lstm_check.py --prices contract_check/prices.csv --features data/aux_asof.csv --year 2023 --output contract_check/lstm
    "$PYTHON" src/short_recurrent.py --asset copper --out short_recurrent
    "$PYTHON" src/short_recurrent.py --asset wti --out short_recurrent
    "$PYTHON" src/alignment_sensitivity.py --prices data/prices.csv --features data/aux_asof.csv --out results/mu_sweep.csv
}

score() {
    "$PYTHON" src/evaluate.py --predictions output/predictions.csv --latents output/latents.csv --calendar data/prices.csv --events data/holdout_events.csv --external-vol data/external_volatility.csv --additional-predictions results/ci_patch_predictions.csv --out results --focal slff --direct direct_sparse --bootstrap 4999 --additional-block-windows 10 20 40
    "$PYTHON" src/evaluate.py --predictions output_2026/predictions.csv --latents output_2026/latents.csv --calendar data/prices_to_2026_10.csv --events data/holdout_events.csv --external-vol data/external_volatility.csv --additional-predictions results/forward2026_ci/ci_patch_predictions.csv --out results/later_2026 --origin-from 2026-02-17 --target-through 2026-10-23 --focal slff --direct direct_sparse --bootstrap 4999 --additional-block-windows 10 20 40
    "$PYTHON" src/evaluate.py --predictions output/predictions.csv --calendar data/prices.csv --additional-predictions results/ci_patch_predictions.csv --out results/two_market_subset --focal slff --direct direct_sparse --bootstrap 4999 --assets copper wti --folds 2013 2015 2017 2019 2021 2023
    "$PYTHON" src/evaluate.py --predictions contract_check/output/predictions.csv --latents contract_check/output/latents.csv --calendar contract_check/prices.csv --events data/holdout_events.csv --additional-predictions contract_check/ci/ci_patch_predictions.csv --out results/contract_validation --focal slff --direct direct_sparse --bootstrap 4999
    "$PYTHON" src/contract_probe.py --score
    "$PYTHON" src/log_rescore.py --predictions output/predictions.csv --out results/log_price_scores.csv
    "$PYTHON" src/log_rescore.py --predictions output_2026/predictions.csv --out results/log_price_scores_2026.csv
    "$PYTHON" src/inventory_check.py --inventory data/eia_inventory.csv --latents output/latents.csv --asset wti --out results
    if [ -f results/lstm_panel/predictions.csv.gz ]; then "$PYTHON" src/lstm_panel.py --inference-only; fi
}

case "$mode" in
    all) expand_snapshot; inputs; fit; score ;;
    inputs) expand_snapshot; inputs ;;
    fit) expand_snapshot; fit ;;
    score) expand_snapshot; score ;;
    paper) sh reproduce.sh paper ;;
esac
