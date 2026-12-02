# Recurrent forecasts on additional markets

The external recurrent study uses the same historical copper and gold inputs and the same forecast-origin calendar as the expanded compact study. The instrument's own price is the prediction target. The original wide training function supplies the matched direct and substitution models, with two 128-unit LSTM layers per branch, a nonzero Xavier-initialized residual forecast head and 421,075 model parameters. Each market, year and seed has a separate pair of fits. The train and validation windows end before their own 22-session target cutoff. Validation selects the checkpoint for each model from completed epochs. The original protocol excludes the untrained checkpoint from this primary checkpoint choice.

For origin price P and issued log change l, the released native-price-change forecast is P times expm1(l). Thus the two fitted models face their original log-scale training objective and are compared on the same native-price forecast error as the simple rules. The procedure applies no test-period retransformation correction. Dated outputs preserve both units. Folds use the original years 2021, 2023, and 2025. Seeds are 11, 29, and 47. Only observations for which origin and all three future target prices are positive are eligible for the recurrent fit.

Run the portable low-level commands from the replication package root, with paths adjusted only if your archive uses a different directory structure:

```sh
python breadth/wide/breadth_wide.py --root . --prices breadth/data_external/prices.csv --compact-dir breadth/model --out breadth/wide/results --jobs 6
python breadth/wide/breadth_wide.py --root . --prices breadth/data_external/prices.csv --compact-dir breadth/model --out breadth/wide/wti_control --assets wti --years 2021 --seeds 11 --jobs 1
python breadth/wide/verify_wide.py --root . --control breadth/wide/wti_control --wide breadth/wide/results --compact breadth/model/results --out breadth/wide/results/verification.json
```

The aggregate forecast file contains `asset, fold, date, target_date, horizon, origin_price, actual, actual_price, seed, persistence, direct, slff` and auxiliary log-scale columns. All unqualified forecast and outcome columns use additive changes in each market's source quote units, except the two explicit price-level columns. Each method–seed pair is scored separately before date-level averaging of squared losses. The scoring script can work directly from the aggregate dated forecasts. The curves and diagnostics make selection strength and effective optimization inspectable.
