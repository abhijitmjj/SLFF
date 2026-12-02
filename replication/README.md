# Commodity futures forecasting replication package

This distribution supports two papers. **Neural forecasting** compares a target-informed teacher with matched direct training, forecasts without the issued latent code, validation-calibrated recurrent networks, simple time-series benchmarks, and a frozen Chronos-Bolt-Tiny checkpoint. Its development markets are copper, WTI and gold, and the transfer panel adds twelve markets. **Contract rolls** follows seventeen commodity markets using delivery-month identifiers and timestamped curve quotes. It compares the displayed active quote with the price of the contract held at the forecast origin.

| Paper | Source | Main data and comparisons |
|---|---|---|
| Hindsight Supervision in Two Neural Models for Commodity Futures Forecasting | [papers/teacher/main.tex](papers/teacher/main.tex) | Core forecasts in `output/` and `output_2026/`, recurrent fits in `studies/wide/`, validation-calibration records in `studies/recurrent_calibration/`, and new-market forecasts and benchmarks in `breadth/`. |
| Contract Rolls Change the Persistence Benchmark for Commodity Futures Forecasts | [papers/roll/main.tex](papers/roll/main.tex) | Frozen dated contract marks in `breadth/redesign_curve/data/`, forecast comparisons, common-support scores and mechanical roll controls in `breadth/redesign_curve/results/`. |

The same underlying public market records, contract definitions and validation cutoffs are used throughout each matched comparison. Earlier exploratory experiments, archive hashes, and the full redesign using the selected time-series benchmarks are retained as supplementary analyses. Each paper identifies its own target and operating protocol.

## Compact teacher and its losses

The implementation of the refinement loop and the direct and substitution losses is in `src/model_run.py`. The auxiliary loss is in `analyses/aux/aux_fit.py`. The compact solver audit uses `diagnostics/scope_extension_observations.csv.gz` and its summary. The matched issued-forecast comparisons are in `results/paired_comparisons.csv`.

To regenerate just the two figures explaining the teacher, run the following commands from the package root. Both also run as part of `sh reproduce.sh figures`.

```sh
python analyses/figures/teacher_paths.py --out papers/teacher/teacher_paths.pdf
python analyses/figures/make_figures.py --root . --out papers/teacher --only hindsight
```

## Twelve additional markets

The `breadth/` directory contains the internally locked protocol, twelve further daily futures histories, all seed-level forecasts, and validation-only choices for benchmark and blend selection. The external-market comparison uses 2013, 2015, 2017, 2019, 2021, 2023 and 2025. Run `sh reproduce.sh breadth rescore` to rebuild benchmark and blend decisions and score the supplied predictions. Run `sh reproduce.sh breadth full` to retrain the networks and repeat the comparisons. The [additional-market instructions](breadth/README.md) give the individual stages, file layout, and checks.

## Recurrent calibration and a public pretrained benchmark

The longer-trained recurrent pair is replayed through each archived validation-selected checkpoint to recover dated validation predictions. Coefficients fitted separately by market, fold and horizon are shared across the three seeds. One control clips each method’s validation least-squares weight to [0, 1]. A second scales direct forecasts to at most the teacher’s validation root-mean-square forecast size. The dated validation and test forecasts, weights, scores and descriptive intervals are in `studies/recurrent_calibration/`. The [analysis protocol](analyses/recurrent_calibration/PLAN.md) defines the units and evaluation. To regenerate coefficients and intervals from those forecasts, run `sh reproduce.sh recurrent score`. To refit all 270 networks and score them, run `sh reproduce.sh recurrent fit`. To independently verify the coefficients, calendar separation, seed balance, point estimates, and interval endpoints, run `sh reproduce.sh recurrent check`. Forecast-size summaries and the wide-model amplitude figure are in `studies/forecast_size/`.

The separate [Chronos-Bolt-Tiny diagnostic](studies/foundation/README.md) supplies 5,472 dated forecasts for the same 152 shared 2026 origins used by the redesign. Run `sh reproduce.sh foundation score` with the base dependencies to regenerate the 144 market/horizon/reference comparisons and 16 aggregate/horizon comparisons. To generate forecasts again, install the additional inference dependencies and download the pinned public checkpoint as described in the diagnostic README. Set `BOLT_WEIGHTS` to the checkpoint directory and run `sh reproduce.sh foundation forecast`.

## Architecture redesign and contract-identified study

The protected comparison uses the twelve additional markets in 2026. The original candidate selection and immutable historical tuning files can be inspected in `breadth/redesign_selection/`. Use `sh reproduce.sh redesign history` for historical fitting and selection, `sh reproduce.sh redesign protected` to issue and score the frozen candidates, or `sh reproduce.sh redesign score` to score the distributed predictions directly. For the separate fixed-contract and active-quote study, run `sh reproduce.sh redesign curve`. `sh reproduce.sh figures` rebuilds the figures for all of these studies. The detailed file map and commands are in [breadth/README.md](breadth/README.md).

## Reproduce the study

Extract into a writable directory. Work in a separate copy to preserve the distributed forecasts. The experiments used CPython 3.13.5 and CPU PyTorch on macOS arm64. The Python dependencies have exact versions in `requirements.txt`. A TeX installation with pdfLaTeX is needed for the manuscript build.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHON="$(command -v python)"
sh reproduce.sh all
```

The complete runner prepares the inputs, fits and scores the public models, runs the factor, auxiliary, code-ablation, inference and drift experiments, generates tables and graphics, replays the recurrent validation control, scores the frozen pretrained predictions, and compiles both papers. To compile their frozen sources directly, use `sh reproduce.sh paper`, or choose `sh reproduce.sh paper teacher` or `sh reproduce.sh paper roll`. The configurable `JOBS` value sets the number of independent asset fits in the applicable stages. Three is the default. Numeric kernels use one thread per worker. All market inputs needed for these experiments are included for an offline run once dependencies are installed.

| Mode | Action |
|---|---|
| `inputs` | Rebuild the public prices, dated macro inputs, FOMC calendar and contract-identified panel, and check split boundaries. |
| `fit` / `score` | Refit the base panels, or recompute scores from their recorded predictions. The base scoring records the initial 4,999-draw reference experiment. The higher-resolution inference stage below supplies the main paper tables. |
| `diagnostics` | Refit the short-budget wide recurrent panel, compact hindsight solver/path and coordinate-perturbation experiments. Recompute FOMC-matched errors. |
| `studies` | Fit the five auxiliary conditions, run the code ablation and the longer-trained, three-seed recurrent model, then recompute the inference audit and drift tests. |
| `rescore` | Recompute the study tests from delivered predictions without refitting the auxiliary or recurrent networks. |
| `recurrent score` / `fit` / `check` | Recalculate the recurrent shrinkage control from dated records, replay the networks from their stored checkpoint selections, or check the results independently. |
| `foundation score` / `forecast` | Rescore the public checkpoint forecasts or issue them again with the optional inference environment. |
| `figures` | Regenerate reported and supplementary figures and numerical tables in `generated_assets/`, and refresh matching assets used by either paper. |
| `paper` | Compile both papers twice using pdfLaTeX; add `teacher` or `roll` to compile one. |

## Directory map

| Directory | Contents |
|---|---|
| `data/` | Frozen raw inputs and panels, per-day source timestamps and source manifests. |
| `output/`, `output_2026/` | Historical and later dated core predictions and latent codes. Models are aligned by market, origin date, realization date, horizon, fold and seed. |
| `results/`, `results/later_2026/` | Core model scores, loss comparisons, latent diagnostics, external-factor outcomes, and secondary recurrent and channel-independent benchmarks. |
| `results/two_market_subset/`, `contract_check/` | Shorter copper/WTI scope and explicit-contract market checks, including winter WTI. |
| `diagnostics/`, `short_recurrent/` | Solver convergence, code perturbation and scheduled-event checks, plus the short-budget recurrent fits. |
| `studies/aux/` | Five teacher-matching conditions, their dated predictions, paired and HAC tests, and zero-weight reproduction checks. |
| `studies/code/` | Forecasts with and without each additive model branch, seed-level fold summaries and dependence-aware paired tests. |
| `studies/inference/` | The initial bootstrap replay, higher-resolution fixed-block and HAC analyses at three block lengths, and a conditional resampling-tail evaluation for five-session gold. |
| `studies/wide/` | Fixed training protocol, all forecasts, validation curves, selected epochs, dispersion, and per-fold and pooled scores for the 128-unit matched recurrent pair. The nested `epochzero/` section checks validation selection when the untrained checkpoint is eligible. |
| `studies/drift/` | Training-only drift coefficients, dated benchmarks, fold scores and constant-versus-time-varying forecast contributions. |
| `src/`, `extensions/`, `analyses/` | Runnable preprocessing, fitting, evaluation and figure-generation code. |
| `verification/` | Reproduction records. Hashes of compressed CSVs in numerical validation records refer to decompressed bytes. |
| `papers/teacher/`, `papers/roll/` | Independently compilable LaTeX sources and vector graphics. |

Each date contributes one squared loss after averaging seed-specific losses in its model. A gain in forecast RMSE is a percentage reduction relative to the named reference. Each test table specifies its multiplicity family and pointwise interval. Code ablation diagnostics distinguish the removed-branch forecast from the full forecast, and the wide-model drift decomposition uses the stated log target. Use the column names and definitions of the corresponding tables directly; effect signs are defined there.

## Public inputs and immutable market blobs

For each Git blob below, the full link retrieves the original object's metadata and base64-encoded contents. The loaders verify Git object hashes. For the primary futures and volatility index extracts, `data/prices_manifest.json` also records raw SHA-256 hashes. Vendor tickers refer to series archived in [Tommaso Zeri's repository](https://github.com/tommasozeri/Time-Series-Foundation-Models-for-Commodity-Futures). Identified-contract extracts derive from the [pysystemtrade multiple-price data](https://github.com/pst-group/pysystemtrade).

| Input | Identifier and frozen source | Role |
|---|---|---|
| Copper futures close | HG=F, [immutable Rame.csv](https://api.github.com/repos/tommasozeri/Time-Series-Foundation-Models-for-Commodity-Futures/git/blobs/e64b11283d7b5daa4e3e4ef9885cbd8a7ca9990c) | Primary outcome, own-market history and strictly lagged peer-market inputs |
| WTI futures close | CL=F, [immutable WTI.csv](https://api.github.com/repos/tommasozeri/Time-Series-Foundation-Models-for-Commodity-Futures/git/blobs/6def5e20ffe002de789dad56faa8f6c8b814c119) | Same |
| Gold futures close | GC=F, [immutable Oro.csv](https://api.github.com/repos/tommasozeri/Time-Series-Foundation-Models-for-Commodity-Futures/git/blobs/50650f8b1ff13d24bedc1dd7424d754940b292a2) | Same |
| Oil and gold implied-volatility indices | ^OVX, [immutable OVX.csv](https://api.github.com/repos/tommasozeri/Time-Series-Foundation-Models-for-Commodity-Futures/git/blobs/faeccdc7c820679cfd3f224146e39c4cc8c66c19), and ^GVZ, [immutable GVZ.csv](https://api.github.com/repos/tommasozeri/Time-Series-Foundation-Models-for-Commodity-Futures/git/blobs/5d695780638fc392bd1751fbfff76f4289f4c985) | External factor interpretation checks using lagged index changes |
| Contract-identified copper, gold and winter WTI | [COPPER](https://api.github.com/repos/pst-group/pysystemtrade/git/blobs/24484800f72cae1639fa7d0dad46ee5359c5e66a), [GOLD](https://api.github.com/repos/pst-group/pysystemtrade/git/blobs/8659a644c3214dcd76475642060b56f9489da298), [CRUDE_W](https://api.github.com/repos/pst-group/pysystemtrade/git/blobs/c75a13ef8c456f35d2d75b3fa0532ba58842413c) | Price and identified delivery month, including a check on windows without a contract switch |
| U.S. Treasury constant-maturity yields | [DGS2](https://fred.stlouisfed.org/series/DGS2) and [DGS10](https://fred.stlouisfed.org/series/DGS10), Federal Reserve H.15 | Seven-calendar-day changes and ten-minus-two-year slope, based on delayed observation dates |
| U.S. dollars per euro | [DEXUSEU](https://fred.stlouisfed.org/series/DEXUSEU), Federal Reserve H.10 | Delayed seven-calendar-day exchange-rate change |
| Scheduled FOMC statements | [Board meeting calendars](https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm) and [historical meeting materials](https://www.federalreserve.gov/monetarypolicy/fomc_historical.htm) | External event classification. Per-date links are in `data/fomc_calendar_extract.csv`; archived coverage ends in 2025. |
| U.S. crude oil inventories excluding the Strategic Petroleum Reserve | [EIA WCESTUS1](https://www.eia.gov/dnav/pet/hist/LeafHandler.ashx?f=W&n=PET&s=WCESTUS1) | Weekly held-out inventory-change outcome |

The futures data freeze ends on 23 October 2026. The exposure-time rules for macro observations and source hashes are in `data/aux_manifest.json`; all source observation dates can be inspected in `data/aux_asof_origins.csv`. The FRED extract was frozen in November 2026 and uses current historical vintages, conservative publication lags and one additional calendar-day shift. Preserve these files when reproducing the recorded forecasts. To acquire missing immutable price blobs from upstream, run `python src/zeri_prices.py --fetch` or `python src/contract_probe.py --fetch`. For an explicitly refreshed run in a separate directory, `python src/public_covariates.py --refresh` retrieves FRED historical observations and `python src/eia_inventory_data.py` retrieves the EIA table. The optional `python src/fomc_calendar.py --verify-url` checks each frozen date's original public document link.


## Numerical checks

`verification/core_checks.json` records an independent rebuild of the frozen public core forecasts and numerical diagnostics. `studies/aux/aux_validation.json` records the exact second execution of all 360 auxiliary fits. `studies/wide/wide_verification.json` records a separately repeated asset/seed/period check of the longer-trained network. `verification/complete_recurrent_refit.json` checks all 54 longer-trained recurrent fits in a second execution, including all 81 per-pair dated forecast, fit and curve files. `verification/portable_core_rerun.json` checks 41 portable core-stage outputs. `verification/package_check.json` checks the standalone study rescoring and figure entry points. PDF timestamps, gzip headers, timing diagnostics and floating-point kernels can vary across machines.

The additional-market release checks in `verification/additional_market_package.json` and `verification/redesign_package.json` identify independently regenerated files by SHA-256. The protected architecture ledger, three new vector figures and the additional-market summary table were also reproduced from a separate working copy of this package on the tested platform.

The new clean-directory checks in `verification/split_checks.json` replay the full contract-panel fit and controls from frozen raw marks, the later protected architecture scores, both pretrained scoring tables, and the forecast-size diagnostics and figures. `verification/recurrent_calibration.json` is generated independently from the dated neural validation/test forecasts using direct circular-block index resampling and seed-averaged squared losses. `studies/foundation/validation.json` records the repeated pretrained inference and shared-calendar checks.
