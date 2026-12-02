# Contract-identified three-point curve study

The experiment uses priced, carry, and forward contract quotes with delivery-month identifiers from the public [pysystemtrade multiple-price archive](https://github.com/pst-group/pysystemtrade/tree/bbf5cf823e16be1cca27493a94099eb8cf33f6e7/data/futures/multiple_prices_csv). Each origin is the last timestamp of the weekday with an observed priced contract and price. Auxiliary legs come from that same row. The primary realized change follows the **same contract** identified at the origin, wherever that identifier appears among the three quotes on the target date. The active-quote outcome can instead change contracts. Contract identifiers in the code are delivery-month strings encoded as YYYYMMDD, with the first six digits used for maturity spacing. Each reported origin/horizon is counted once per target; date-horizon observations are serially dependent.

The initial analysis plan, saved before this archive was modeled, is in `PROTOCOL.md`. The initial experiment is retrospective. It has neither an external registration nor a prospective forecast log. The subsequent roll-aware tests are explicitly post hoc; the rules fixed before scoring them are in `ROLL_CONTROL_PROTOCOL.md`.

From this directory, with the package Python environment active:

```sh
python get_data.py
python curve_fit.py
python curve_score.py
python roll_controls.py
python roll_diagnostic.py
```

The first command checks the bytes of each losslessly gzipped upstream CSV against its Git hash and byte size. Use `--fetch` to download recordings by pinned URL. No network is needed for the included raw copies. All remaining commands are offline. The script uses a fixed pseudorandom seed for 4,999 paired circular block draws within each test year. Runs may differ at floating-point roundoff across systems.

- `curve_features.py` marks price changes at the same maturity when available, forms strictly trailing volatility and lagged increments, records contract switches, and computes maturity-normalized slope features.
- `curve_fit.py` fits simple, slope, and ex-ante roll-jump features. The full active-quote rule estimates the product of the current forward spread and training-only switch probability. The fixed-contract rule excludes this jump term. The market-balanced ridge predicts residuals of the validation-selected simple forecast with separate positive and negative slope loadings. Neither model uses target-informed teachers.
- `curve_score.py` reports equal-market, equal-year, equal-horizon geometric RMSE gains and paired 22- or 44-session calendar-block intervals. The 24 markets are named in advance. The 17 meeting the complete-case support rule are listed in `results/dated.csv.gz`. Seven miss prespecified sample minima; `results/coverage.csv` identifies exactly which splits, targets and horizons fail.
- `roll_controls.py` compares with a unit loading on the expected contract-switch price gap; this loading needs no fitting, while the switching probability is estimated from past market data. It also fits jump-only and slope-only alternatives, and selects a roll-aware control from five simple alternatives using 2020 outcomes. All point estimates and intervals remain available in `results/roll_control_scores.csv`.
- `roll_diagnostic.py` estimates dated switch and unchanged-window contributions using each full cell's reference MSE denominator. It reproduces fixed-contract and active-quote intervals on 34,300 shared keys, and computes a separate audit of the pre-2020 training-only switching rates and expected jump in every market–horizon. The switch label is used for retrospective decomposition only. The model inputs use the previously estimable probability and the observed forward spread.

The archive contains 35,579 active-quote origins/horizons and 34,300 same-contract marks on the held-out dates. Missing same-contract marks are confined to 1,279 switch windows. Full outcome histories and reported gains are in the paired forecast file; EOD quotes and contract identifiers cannot establish execution prices or tradable profits. All raw curve files are stored once in `data/raw`, with repository coordinates and blob digests in `data/manifest.json`.

## Paired target comparison and contract identities

The follow-up `results/target_gain_contrast.csv` compares the active-quote and fixed-contract RMSE gains on identical dated windows. Both outcomes use the same sampled calendar blocks within year. `results/contract_id_audit.csv` reports observed switches, missing endpoint marks, forward-contract matches and multi-roll horizons by market and horizon. The supplemental analyses use the archived predictions and raw contract identifiers. The root command `sh reproduce.sh redesign curve` runs them after the frozen primary analysis.
