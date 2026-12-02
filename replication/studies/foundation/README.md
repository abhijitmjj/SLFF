# Matched public pretrained comparator

The frozen comparator is Amazon Chronos-Bolt-Tiny, repository revision `f6ff2d2ba9168d498c015bc8dd07e3b395b31b3f`, dated November 28, 2024. The published checkpoint contains 8,652,672 parameters. The inference package returns the learned median as its default central forecast. The official model card and immutable files are available at https://huggingface.co/amazon/chronos-bolt-tiny/tree/f6ff2d2ba9168d498c015bc8dd07e3b395b31b3f and the original code is documented at https://github.com/amazon-science/chronos-forecasting.

The issuing rule in `protocol.md` uses 512 observed local closes and the raw price median at 1, 5 and 22 trading sessions. The model’s predicted price change equals this median minus the observed issue-date close, so all comparisons have identical outcomes and price units. The 2026 outcomes postdate the checkpoint. Its historical pretraining corpus has not been screened for commodity-series overlap. The comparison was added after the original analyses and uses a different context and training objective from the fitted models.

## Recompute scores

From the project root, with the package's ordinary scoring dependencies installed:

```sh
sh reproduce.sh foundation score
```

`studies/foundation/score_bolt.py` accepts `--forecasts` (the supplied `forecasts.csv.gz`), `--incumbent` (the directory of per-seed test archives), `--pooled` (the pooled test archive directory), and `--out`. It computes calendar-paired percentile intervals conditional on the issued predictions and selected sample. `summary.csv` reports the pooled and horizon-specific RMSE gains relative to each comparison model. `cells.csv` gives RMSEs in native units and gains for each market/horizon. Positive gains favor Chronos-Bolt-Tiny.

## Reissue forecasts

Install optional inference dependencies in an isolated Python environment. This analysis used CPython 3.13.5, CPU float32, two PyTorch threads and batch size 32. Floating-point results on other devices or BLAS libraries can vary in the final digits.

```sh
python -m pip install -r studies/foundation/requirements.txt
mkdir -p chronos-bolt-tiny
base=https://huggingface.co/amazon/chronos-bolt-tiny/resolve/f6ff2d2ba9168d498c015bc8dd07e3b395b31b3f
curl --fail --location "$base/config.json" --output chronos-bolt-tiny/config.json
curl --fail --location "$base/model.safetensors?download=true" --output chronos-bolt-tiny/model.safetensors
BOLT_WEIGHTS="$PWD/chronos-bolt-tiny" sh reproduce.sh foundation forecast
```

`studies/foundation/forecast_bolt.py` verifies the downloaded files by SHA-256, checks every target and issue price against the public input data, and verifies that the target is exactly the stated number of observations after the issue date for that market. It accepts `--prices` (wide daily closing-price CSV indexed by date), `--benchmarks` (directory containing the twelve market-specific test archives), `--weights` and `--out`. It runs entirely offline once the two checkpoint files and Python environment are present.

| File | SHA-256 |
|---|---|
| config.json | 278f0086733031635fb1c861cb01c1bad6477420c7fcb19381a2993e335785e0 |
| model.safetensors | 75068728d376d2bec670379eeef4bfb4d24c0cfe24d957451f8d19b447030a32 |
