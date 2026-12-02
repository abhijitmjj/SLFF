"""Build the forecast tables and fold figure from the replication package's results.

Usage: python forecast_assets.py /path/to/extracted/replication/package
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd


ASSETS = {"copper": "Copper", "wti": "WTI", "gold": "Gold"}
HORIZONS = (1, 5, 22)


def price(value, asset):
    return f"{value:.4f}" if asset == "copper" else f"{value:.2f}"


def make_table(results, destination, period):
    metrics = pd.read_csv(results / "metrics.csv").set_index(["model", "asset", "horizon"])
    pairs = pd.read_csv(results / "paired_comparisons.csv").set_index(["comparator", "asset", "horizon"])
    if period == "historic":
        title = "Forecast errors in the seven historical test years"
        footer = r"One observation per market date after averaging squared errors across seeds. Dates run from 2 January 2013 to 28 November 2025 across seven disjoint test years."
    else:
        title = "Forecast errors in the 2026 test period"
        footer = r"Each row covers the same 152 origins from 17 February to 23 September 2026. The last 22-session target is observed on 23 October."
    lines = [
        r"\begin{table}[tbp]\centering",
        r"\caption{" + title + r".}\label{tab:forecast-" + period + "}",
        r"\begingroup\small\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llrrrrrr}\toprule",
        r" & & \multicolumn{3}{c}{RMSE in native units} & \multicolumn{3}{c}{SLFF versus matched direct} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
        r"Market & $q$ & Persist. & Direct & SLFF & Gain (\%) & 95\% interval & $p_{\rm Holm}$ \\",
        r"\midrule",
    ]
    for i, (asset, label) in enumerate(ASSETS.items()):
        if i:
            lines.append(r"\addlinespace[2pt]")
        for horizon in HORIZONS:
            row = pairs.loc[("direct_sparse", asset, horizon)]
            rmses = [price(metrics.loc[(model, asset, horizon), "rmse"], asset)
                     for model in ("persistence", "direct_sparse", "slff")]
            values = [label if horizon == 1 else "", str(horizon), *rmses,
                      f"{row.rmse_gain_pct:+.2f}",
                      f"[{row.gain_ci_lower:.2f}, {row.gain_ci_upper:.2f}]",
                      f"{row.p_holm:.4f}"]
            lines.append(" & ".join(values) + r" \\")
    lines.extend([
        r"\bottomrule\end{tabular}\endgroup\par\smallskip",
        r"\begin{minipage}{.97\linewidth}\footnotesize " + footer +
        r" Prices are in USD per pound of copper, barrel of WTI or troy ounce of gold. "
        r"Positive gain favors SLFF. Intervals are pointwise; Holm correction covers nine tests.\end{minipage}",
        r"\end{table}",
    ])
    destination.write_text("\n".join(lines) + "\n")


def benchmark_table(results, destination):
    primary = pd.read_csv(results / "paired_comparisons.csv")
    alternate = pd.read_csv(results / "supplementary_comparisons.csv")
    reference_names = {
        "persistence": "Persistence", "ridge": "Ridge", "boosting": "Boosting",
        "patch_attention": "Joint-channel patch attention", "ci_patch": "Channel-independent patches",
        "direct_sparse": "Matched direct",
    }
    lines = [
        r"\begin{table}[tbp]\centering\small",
        r"\caption{Dependence of the historical result on the comparison model.}",
        r"\label{tab:forecast-references}",
        r"\begin{tabular}{lrrrr}\toprule",
        r"Reference & Gain range (\%) & Wins / 9 & Adj. wins & Adj. losses \\",
        r"\midrule",
    ]
    all_pairs = pd.concat([primary, alternate], ignore_index=True)
    for key, name in reference_names.items():
        subset = all_pairs[all_pairs.comparator.eq(key)]
        gain = subset.rmse_gain_pct
        significant = subset.p_holm < .05
        values = [name, f"[{gain.min():+.2f}, {gain.max():+.2f}]",
                  str((gain > 0).sum()), str(((gain > 0) & significant).sum()),
                  str(((gain < 0) & significant).sum())]
        lines.append(" & ".join(values) + r" \\")
    lines.extend([r"\bottomrule\end{tabular}\par\smallskip",
                  r"\begin{minipage}{.94\linewidth}\footnotesize A win is lower pooled RMSE for SLFF. "
                  r"Adjusted counts use Holm $p<0.05$ across the nine tests for that reference. "
                  r"The gain range is the observed minimum and maximum over markets and horizons.\end{minipage}",
                  r"\end{table}"])
    destination.write_text("\n".join(lines) + "\n")


def fold_figure(results, destination):
    rows = pd.read_csv(results / "fold_metrics.csv")
    errors = rows.pivot(index=["asset", "horizon"], columns=["fold", "model"], values="rmse")
    dates = sorted(rows.fold.unique())
    keys = [(asset, horizon) for asset in ASSETS for horizon in HORIZONS]
    values = np.stack([(100 * (1 - errors[(fold, "slff")] / errors[(fold, "direct_sparse")]))
                       .reindex(keys).to_numpy() for fold in dates], axis=1)
    norm = TwoSlopeNorm(vmin=-7, vcenter=0, vmax=7)
    cmap = LinearSegmentedColormap.from_list("direct_slff", ["#795098", "#fbfaf6", "#087e77"])
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.75, 4.0))
    fig.subplots_adjust(left=.21, right=.99, bottom=.20, top=.91)
    ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    for (y, x), val in np.ndenumerate(values):
        ax.text(x, y, f"{val:.2f}", ha="center", va="center", fontsize=8.1,
                color="white" if abs(val) > 4.1 else "#18272a")
    ax.set_yticks(np.arange(len(keys)), [f"{ASSETS[a]}   {h}" if h == 1 else str(h) for a, h in keys])
    ax.set_xticks(np.arange(len(dates)), [str(year) for year in dates])
    ax.tick_params(length=0, pad=4); ax.xaxis.tick_top()
    for y in (2.5, 5.5):
        ax.axhline(y, color="#475355", linewidth=.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    cax = fig.add_axes([.34, .081, .50, .033])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap),
                       cax=cax, orientation="horizontal", ticks=[-6,-3,0,3,6])
    bar.set_label("SLFF gain in RMSE versus direct training (%)", fontsize=8.4, labelpad=2)
    bar.ax.tick_params(labelsize=7.5, length=2)
    bar.outline.set_linewidth(.4)
    fig.savefig(destination, dpi=240, bbox_inches="tight", pad_inches=.055,
                metadata={"Title": "SLFF effects by market, horizon and test year"})
    plt.close(fig)


def absolute_errors(results, output):
    full = pd.read_csv(results / "metrics.csv").set_index(["asset", "horizon", "model"])
    ci = pd.read_csv(results / "ci_patch_metrics.csv").set_index(["asset", "horizon"])
    lines = [
        r"\begin{table}[htbp]\centering\small",
        r"\caption{Historical RMSE in USD per pound for copper, per barrel for WTI and per troy ounce for gold. Joint and CI are the joint-channel and channel-independent patch models. Each row uses identical forecast origins.}",
        r"\label{tab:all-errors}\begin{tabular}{lrrrrrrrr}\toprule",
        r"Market & $q$ & Persist. & Ridge & Boost & Joint & CI & Direct & SLFF \\ \midrule"
    ]
    for asset in ("copper", "wti", "gold"):
        for horizon in (1, 5, 22):
            names = ("persistence", "ridge", "boosting", "patch_attention", "direct_sparse", "slff")
            values = [full.loc[(asset, horizon, name), "rmse"] for name in names]
            values.insert(4, ci.loc[(asset, horizon), "rmse"])
            precision = 4 if asset == "copper" else 2
            label = ("WTI" if asset == "wti" else asset.title()) if horizon == 1 else ""
            row = [label, str(horizon), *[f"{value:.{precision}f}" for value in values]]
            lines.append(" & ".join(row) + r" \\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    output.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replication_root", type=Path)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = args.replication_root / "results"
    make_table(results, args.out / "forecast_historical.tex", "historic")
    make_table(results / "later_2026", args.out / "forecast_later.tex", "later")
    benchmark_table(results, args.out / "forecast_benchmarks.tex")
    absolute_errors(results, args.out / "all_errors.tex")
    fold_figure(results, args.out / "forecast_years.pdf")


if __name__ == "__main__":
    main()
