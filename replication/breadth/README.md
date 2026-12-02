# Additional-market evaluation

This directory contains the retrospective test of forecast accuracy on all twelve remaining futures in the frozen fifteen-market archive, after removing copper, WTI and gold. The primary compact study covers seven odd-numbered test years from 2013 through 2025, three seeds, and horizons of one, five and 22 recorded sessions. It fits each market separately. The wider recurrent experiment uses the 2021, 2023 and 2025 test years. The neural forecast, its simple competitors and its validation-selected blend are compared using identical outcomes and dates within each comparison.

The design lock is recorded in [PROTOCOL.md](PROTOCOL.md). Its SHA-256 digest is `7e273b5a18d6ff2a8d89645c413bc33ed7e1d4379108e47a3bcf33e1cd038315`. This local record fixes the procedure for this retrospective evaluation. The source observations had already occurred when the study was designed. The analysis of why forecast corrections help or hurt was added after inspecting primary results and is identified as descriptive in [decomposition/README.md](decomposition/README.md).

## Run

Activate the environment in the top-level README and use its Python, NumPy, pandas and PyTorch versions. Run from the top-level replication directory in a writable copy. Original observations, neural callables and analysis inputs are distributed locally. The frozen study can run offline after dependencies are installed.

```sh
export PYTHON="$(command -v python)"
export JOBS=4
sh reproduce.sh breadth rescore
```

This verifies the raw price files, rebuilds the twelve observed close histories and all eligible dates, fits the simple models using training and validation data, chooses the validation blend weights, and scores the distributed target-dated neural forecasts. It recomputes the primary and secondary basket statistics, all block-length intervals, the post hoc error decomposition, audit calculations and the corresponding main-paper figure and table.

```sh
sh reproduce.sh breadth full
```

The full run also refits the 756 compact and 216 wide neural networks, storing the new forecasts, fit diagnostics and learning curves. Official fitting seeds are 11, 29 and 47. A job runs one CPU thread. Smaller values of `JOBS` reduce concurrent memory use. Floating-point libraries and hardware can affect fitted weights. A secondary model can have a numerically close early-stopping decision even when the data are identical.

For staged runs, `sh reproduce.sh breadth data` rebuilds the inputs and calendars. The remaining stages are `fit-compact`, `fit-wide`, `benchmarks`, `compact-scores`, `wide-scores`, `decomposition`, `figures`, `audit` and `refit-checks`. The complete run checks that applying the new compact and recurrent runners to WTI reproduces the corresponding original study forecasts.

## Files and units

| Path within this directory | Records |
|---|---|
| `data_external/` | Original upstream OHLCV files, a market/symbol and quote-unit manifest, checksums, and the unfilled date-indexed close panel. The [data description](data_external/README.md) identifies the pinned repository and source dates. |
| `model/results/eligible_*.csv.gz` | Origin date, actual realization date, horizon, native prices and price change for each train, validation and test split. Each market's horizons are counted on its own observed weekdays. |
| `model/results/{forecasts,validation}_*.csv.gz` | One row per market, fold, forecast origin, horizon and seed. `actual` is the observed native price change. `slff`, `direct` and `aux1` predict that change. Add `origin_price` to convert a change forecast to a level forecast. `persistence` predicts zero change. |
| `model/results/fit_*.csv` and JSON audits | Selected epochs, validation losses, parameter counts, train/validation/test support, usable input channels, and fingerprints of the data and training code. |
| `bench/results/` | Dated test and validation forecasts for the unchanged price, two drift estimates and the validation-selected direct ridge autoregression; candidate scores and the selected method in each market/year/horizon. |
| `combine/results/` | Blended test forecasts, validation objective for each neural weight, chosen weights, and frequency of selection. Weights are frozen before scoring the test year. |
| `wide/results/` | Merged, keyed test forecasts including the issued log change and its native-price conversion, full learning curves, fit choices and input manifest. A full run regenerates the per-pair intermediate files. |
| `stats/{results,blend_results,wide_results}/` | Cell-level errors, union-date support, equal-weight estimates, bootstrap intervals by market/year/horizon and across the basket, and leave-one-market/year-out sensitivity. The design decision applies to the primary unblended compact substitution forecast. |
| `decomposition/results/` | Error changes partitioned into squared forecast corrections and their covariance with benchmark errors, in native and normalized units. |
| `qa/results/` | Independent reconstruction of market calendars, autoregressions, validation blend choices, paired tests and an external-market neural refit. The WTI parity checks are also in `model/wti_control/` and `wide/`. |

For each date, scoring first averages the squared errors of the three seeds. For each market, year and horizon it forms the RMSE ratio to the comparison forecast, then gives each of these ratios equal weight on the log scale. A positive reported percentage means lower RMSE for the neural method. Resampling uses shared calendar dates across markets, with circular blocks sampled separately inside each test year. The primary comparison uses 22 sessions, with 44- and 66-session sensitivities. [The locked protocol](PROTOCOL.md) specifies the direction and success rule for all three primary baseline comparisons.

The portable release was also exercised from a separate directory. The recorded checksums in [verification/additional_market_package.json](../verification/additional_market_package.json) compare the decompressed bytes of regenerated numeric records. The earlier three-market verification records are separate.

## Architecture redesign and protected test

The follow-up compares two redesigned policies using the twelve-market historical development forecasts. The [architecture selection policy](redesign_selection/POLICY.md) specifies the candidate models, comparison metric and protected period. The [frozen historical decision](redesign_selection/results/champion.json) records the winner and the hash of every candidate, policy, dated development forecast and tuning artifact used in selecting it. Its SHA-256 digest is `df3df1499bfcbf573810b97738984753eeaf8e3b434dacbab95a4cfd383a9e4f`. Markets in this study were new to the contemporaneous twelve-market comparison in 2026, although all quoted historical prices existed when the protocol was written.

From the replication package root, issue the stages in order:

```sh
sh reproduce.sh redesign history
sh reproduce.sh redesign incumbent
sh reproduce.sh redesign protected
sh reproduce.sh redesign curve
sh reproduce.sh redesign figures
```

- `history` rebuilds each candidate from observations ending in 2025, freezes the 2026 tuning decisions, reproduces the candidate comparison on all seven cross-validation years and verifies the original historical winner. All 2026 benchmark-choice scores use validation in 2025. The command checks the pooled forecast against the delay-aware online policy. Both candidate-specific protocols, dated forecasts, hyperparameter trajectories and issued forecast sizes are included.
- `incumbent` refits the three original compact models for the protected dates. Training uses 2019–2024, validation uses 2025, and the test begins on 17 February 2026. Horizon targets must arrive by 23 October 2026. These predictions are saved as native price changes on their respective market calendars.
- `protected` checks the original decision, issues both frozen candidate policies and scores them on the common dates against persistence, training drift, the validation-selected simple model and the original teacher. `sh reproduce.sh redesign score` repeats the protected scoring and independent check directly from the dated predictions already distributed. Different local numerical outputs invalidate the original byte-level selection lock. A fresh replication may retain its own record, but constitutes a distinct run.
- `curve` reproduces the separate term-structure study on identified contracts. It verifies upstream price-curve bytes, constructs the contracts and features, refits the forecasts, compares active-quote and fixed-contract targets, and rebuilds the roll attribution and post hoc roll controls. The study [protocol](redesign_curve/PROTOCOL.md) and [roll-aware control](redesign_curve/ROLL_CONTROL_PROTOCOL.md) specify the eligible instruments, differing targets and their respective baselines.
- `figures` regenerates the protected-study and term-structure figures in the top-level generated_assets directory. `sh reproduce.sh figures` also regenerates the twelve-market benchmark figure and numerical table.

| Path | Records |
|---|---|
| `redesign_pool/` | Pooled OHLCV forecaster, historical choices and attenuation, locked estimator and checksum, and the predictions issued for the protected study. |
| `redesign_online/` | Delay-aware cross-market ridge forecaster, historical candidate choices and independent direct-solve verification, and protected date-level forecasts. |
| `redesign_incumbent/` | Frozen compact incumbent rules, audit manifests and matched 2025 validation and 2026 test forecasts. |
| `redesign_selection/` | Historical comparison policy, SHA-256 selection ledger, and paired coverage and error per market/year/horizon. |
| `redesign_score/` | Independent purged calendar and simple-benchmark fits, frozen selection and protected scoring code, basket and cell-level comparisons, leave-market-out and forecast-size diagnostics. |
| `redesign_curve/` | Frozen contract-identified raw data, source manifest, all identified-contract forecasts, fold and benchmark selections, bootstrap and roll-attribution checks. |
| `redesign_graphs/` | Standalone figure generators drawing directly from the protected-period comparisons and curve diagnostics. |

The historical and protected numerical data permit independent checks without reusing the scoring implementation. `qa/verify_protected.py` separately reconstructs the protected dates, verifies the benchmark rules and incumbent scores, and reproduces point estimates and bootstrap intervals. `qa/verify_wide.py` checks the merged wide predictions, log-price inversions, validation decisions and aggregate results. The frozen dates and shared market history restrict statistical interpretation to these instruments and periods.
