"""Check extension code against the published WTI 2019 forecast for each training rule."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--check-dir", type=Path, required=True)
    args = parser.parse_args()
    def read(path):
        return pd.read_csv(path, float_precision="round_trip")
    new = read(args.check_dir / "forecasts_wti.csv.gz")
    assert set(new.fold) == {2019} and set(new.seed) == {11}
    original = read(args.root / "output/predictions.csv").query("asset == 'wti' and fold == 2019 and seed == 11")
    aux = read(args.root / "studies/aux/aux_predictions_wti.csv.gz").query("period == 'history' and fold == 2019 and seed == 11")
    keys = ["date", "target_date", "horizon"]
    checked = {}
    for method, source, original_name in [("slff", original, "slff"), ("direct", original, "direct_sparse"), ("aux1", aux, "aux1")]:
        left = new.set_index(keys).sort_index()
        right = source.loc[source.model == original_name].set_index(keys).sort_index()
        assert left.index.equals(right.index) and left.index.is_unique
        np.testing.assert_equal(left.actual.to_numpy(), right.actual.to_numpy())
        difference = (left[method] - right.prediction).abs()
        np.testing.assert_allclose(left[method], right.prediction, rtol=0, atol=1.e-12)
        checked[method] = {"horizon_forecasts": len(left), "max_abs_change_forecast_discrepancy": float(difference.max())}
    (args.check_dir / "archived_equivalence.json").write_text(json.dumps(checked, indent=2) + "\n")
    print(checked)


if __name__ == "__main__":
    main()
