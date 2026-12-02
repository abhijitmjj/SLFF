"""Estimate validation-only shrinkage for the two recurrent forecast panels."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from replay_validation import source_path, YEARS, HORIZONS, GZIP

KEYS = ["asset", "fold", "seed", "horizon", "date", "target_date"]
CELLS = ["asset", "fold", "horizon"]
METHODS = [
    "persistence",
    "direct",
    "teacher",
    "scaled_direct",
    "scaled_teacher",
    "amplitude_direct",
]
PAIRS = [
    ("teacher", "direct"),
    ("teacher", "persistence"),
    ("direct", "persistence"),
    ("scaled_direct", "direct"),
    ("scaled_teacher", "teacher"),
    ("scaled_teacher", "scaled_direct"),
    ("teacher", "scaled_direct"),
    ("scaled_direct", "persistence"),
    ("scaled_teacher", "persistence"),
    ("teacher", "amplitude_direct"),
    ("amplitude_direct", "direct"),
    ("amplitude_direct", "persistence"),
]


def load_panel(root, args, panel, only=None):
    if args.parts:
        files = sorted(args.parts.glob(f"{panel}_{only or '*'}_*.csv.gz"))
        d = pd.concat((pd.read_csv(p) for p in files), ignore_index=True)
        scale = "log" if panel == "development" else "native"
        d = d[
            KEYS
            + [
                "split",
                "origin_price",
                "actual_" + scale,
                "direct_" + scale,
                "teacher_" + scale,
            ]
        ].rename(columns={k + "_" + scale: k for k in ("actual", "direct", "teacher")})
    else:
        d = pd.read_csv(args.stored / (panel + "_predictions.csv.gz"))
        if only is not None:
            d = d[d.asset == only].copy()
    d = d.sort_values(KEYS).reset_index(drop=True)
    if d.duplicated(KEYS + ["split"]).any():
        raise ValueError("Duplicated forecasts")
    counts = d.groupby(["asset", "fold", "split", "date", "horizon"]).seed.agg(
        ["min", "max", "count"]
    )
    if not (
        (counts["count"] == 3) & (counts["min"] == 11) & (counts["max"] == 47)
    ).all():
        raise ValueError("Unbalanced seeds")
    for (a, y), g in d.groupby(["asset", "fold"]):
        if (
            g[g.split == "validation"].target_date.max()
            >= g[g.split == "test"].date.min()
        ):
            raise ValueError((a, y))
    reference = pd.read_csv(source_path(root, panel, "forecasts")).rename(
        columns={"year": "fold", "slff": "teacher"}
    )
    if only is not None:
        reference = reference.loc[reference.asset == only]
    data = d.loc[d.split == "test", KEYS + ["direct", "teacher", "actual"]].merge(
        reference[KEYS + ["direct", "teacher", "actual"]],
        on=KEYS,
        how="outer",
        validate="one_to_one",
        suffixes=("", "_archived"),
        indicator=True,
    )
    if not data._merge.eq("both").all():
        raise ValueError("Mismatched archive keys")
    checks = {}
    for col in ("direct", "teacher", "actual"):
        v = data[col]
        ref = data[col + "_archived"]
        np.testing.assert_allclose(v, ref, atol=2e-9, rtol=1e-9)
        checks[col + "_max_difference"] = float(np.max(np.abs(v - ref)))
    return d, dict(
        panel=panel,
        unit="log change" if panel == "development" else "native quoted price change",
        seed_horizon_test_rows=int(len(data)),
        seed_horizon_validation_rows=int((d.split == "validation").sum()),
        **checks,
    )


def calibrate(d):
    records = []
    for (a, y, q), g in d[d.split == "validation"].groupby(CELLS):
        record = dict(asset=a, fold=y, horizon=q, validation_n=g.date.nunique())
        for mode in ("teacher", "direct"):
            f = g[mode].to_numpy()
            E = np.mean(f * f)
            slope = np.mean(g.actual * f) / E if E > 0 else 0.0
            record[mode + "_unconstrained"] = slope
            record[mode + "_weight"] = np.clip(slope, 0.0, 1.0)
            record[mode + "_rms"] = np.sqrt(E)
        record["amplitude_weight"] = (
            min(1.0, record["teacher_rms"] / record["direct_rms"])
            if record["direct_rms"]
            else 0.0
        )
        records.append(record)
    weights = pd.DataFrame(records)
    g = d[d.split == "test"].merge(weights, on=CELLS, validate="many_to_one")
    g["persistence"] = 0.0
    g["scaled_direct"] = g.direct_weight * g.direct
    g["scaled_teacher"] = g.teacher_weight * g.teacher
    g["amplitude_direct"] = g.amplitude_weight * g.direct
    return g, weights


def summarize(root, g, panel):
    from score_expansion import fold_matrix, resampled_log_errors

    rows = []
    for (a, y, q), s in g.groupby(CELLS):
        rec = dict(
            panel=panel,
            asset=a,
            fold=y,
            horizon=q,
            dates=s.date.nunique(),
            direct_teacher_r=np.corrcoef(s.direct, s.teacher)[0, 1],
        )
        size = np.sqrt(np.mean(s.actual**2))
        for m in METHODS:
            rec[m + "_rmse"] = np.sqrt(np.mean((s[m] - s.actual) ** 2))
            rec[m + "_rms_relative_y"] = np.sqrt(np.mean(s[m] ** 2)) / size
        rows.append(rec)
    summary = pd.DataFrame(rows)
    sq = g[CELLS + ["date", "target_date"]].copy()
    for m in METHODS:
        sq[m] = (g[m] - g.actual) ** 2
    daily = sq.groupby(CELLS + ["date", "target_date"], as_index=False)[METHODS].mean()
    report = []
    # Issued legacy per-market estimates pool loss across dates. The transfer
    # basket gives every market/horizon/year log RMSE the same weight.
    panels = [None] if panel == "transfer" else sorted(g.asset.unique())
    for a in panels:
        assets = sorted(g.asset.unique()) if a is None else [a]
        rng = np.random.default_rng(612721)
        sims = []
        estimates = []
        n = []
        for year in YEARS:
            values, mask = fold_matrix(daily, year, assets, METHODS)
            counts = mask.sum(axis=0)
            estimates.append(0.5 * np.log(values.sum(axis=0) / counts[..., None]))
            sims.append(resampled_log_errors(values, mask, 22, 9999, rng))
            n.append(counts)
        estimates = np.stack(estimates)
        sims = np.stack(sims, axis=1)
        if a is None:
            score = estimates.mean(axis=(0, 1, 2), keepdims=False)[None, :]
            bootstrap = sims.mean(axis=(1, 2, 3))[:, None, :]
            scopes = ["all"]
        else:
            counts = np.stack(n)[:, 0, :]
            weights = counts / counts.sum(axis=0)[None, :]
            score = 0.5 * np.log(
                np.sum(np.exp(2 * estimates[:, 0]) * weights[:, :, None], axis=0)
            )
            bootstrap = 0.5 * np.log(
                np.sum(np.exp(2 * sims[:, :, 0]) * weights[None, :, :, None], axis=1)
            )
            scopes = list(HORIZONS)
        for k, q in enumerate(scopes):
            for first, second in PAIRS:
                i = METHODS.index(first)
                j = METHODS.index(second)
                gain = -100 * np.expm1(score[k, i] - score[k, j])
                boot = -100 * np.expm1(bootstrap[:, k, i] - bootstrap[:, k, j])
                lo, hi = np.quantile(boot, [0.025, 0.975])
                report.append(
                    dict(
                        panel=panel,
                        asset=a or "all",
                        horizon=q,
                        focal=first,
                        reference=second,
                        gain_pct=gain,
                        ci_low_pct=lo,
                        ci_high_pct=hi,
                    )
                )
    return summary, pd.DataFrame(report)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--parts", type=Path)
    group.add_argument("--stored", type=Path)
    ap.add_argument("--wti-only", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    root = args.root.resolve()
    sys.path.insert(0, str(root / "breadth/stats"))
    audit = []
    weights = []
    scores = []
    cells = []
    for panel in ["development"] if args.wti_only else ["development", "transfer"]:
        d, c = load_panel(root, args, panel, "wti" if args.wti_only else None)
        audit.append(c)
        if args.parts:
            d.to_csv(
                args.out / (panel + "_predictions.csv.gz"),
                index=False,
                compression=GZIP,
            )
        g, w = calibrate(d)
        summary, s = summarize(root, g, panel)
        weights.append(w.assign(panel=panel))
        cells.append(summary)
        scores.append(s)
    pd.concat(weights).to_csv(args.out / "validation_weights.csv", index=False)
    pd.concat(cells).to_csv(args.out / "cell_summary.csv", index=False)
    pd.concat(scores).to_csv(args.out / "paired_gains.csv", index=False)
    (args.out / "archive_checks.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
