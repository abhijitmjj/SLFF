# How the teacher forecast changes error relative to a simple benchmark

This diagnostic is a retrospective explanation of issued forecasts. Use the same dated model outputs and references as the locked additional-market score.

For an observed price change y, benchmark b and teacher forecast f, write r = y − b and c = f − b. Then (y − f)² = r² + c² − 2rc. A positive cross term indicates that the correction tracks some of the benchmark residual. It reduces error only when it offsets the squared size of the correction. The c² term includes both a constant offset and variation over time.

Within each market, year and horizon, average each squared error and cross-product over the three seeds at each origin, then average the dates. Divide the resulting moments by the benchmark’s mean squared error in that cell before averaging cells. Positive excess MSE denotes worse forecasts than the benchmark. This arithmetic normalized MSE measure has a different weighting interpretation from the primary geometric mean of RMSE ratios.

Files beginning with `market_horizon` pool seven years per market and horizon; `market` pools all three horizons and years; `horizon` pools markets and years. The basket averages 252 market-year-horizon cells. Descriptive frequencies count cells and cannot be interpreted as the probability of improvement on independent markets. The cell-level file contains raw moments in squared native price units and normalized percentages. Five files are produced from a single command, run with the appropriate model and benchmark forecast directories:

```sh
python correction_decomposition.py --model-dir path/to/model/forecasts --benchmark-dir path/to/benchmark/forecasts --out results
```
