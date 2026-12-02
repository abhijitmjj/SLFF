"""Generate the hindsight and ablation figures from published market forecasts.

    python make_figures.py --root . --out manuscript

The optional input overrides can be used when experiment files are kept
outside the replication tree.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd


ASSETS = ("copper", "wti", "gold")
MARKET = {"copper": "Copper", "wti": "WTI", "gold": "Gold"}
HORIZONS = (1, 5, 22)
CELLS = [(asset, horizon) for asset in ASSETS for horizon in HORIZONS]
DISPLAY_POSITIONS = np.array([10, 9, 8, 6, 5, 4, 2, 1, 0])
TEAL = "#007782"
ORANGE = "#B25413"
DARK = "#263442"
GRID = "#D9DFE3"
PALE = "#D9EBEB"


def require_file(root, filename, candidates, override=None):
    if override is not None:
        if not override.is_file():
            raise FileNotFoundError(override)
        return override
    for candidate in candidates:
        path = root / candidate / filename
        if path.is_file():
            return path
    matches = sorted(root.rglob(filename))
    if len(matches) == 1:
        return matches[0]
    raise FileNotFoundError(f"Could not uniquely locate {filename} under {root}: {matches}")


def indexed_cells(frame):
    sorted_frame = frame.set_index(["asset", "horizon"])
    if not sorted_frame.index.is_unique or set(sorted_frame.index) != set(CELLS):
        raise ValueError("Expected one observation for each of the nine market/horizon cells")
    return sorted_frame.loc[CELLS]


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "font.weight": "normal",
        "axes.titlesize": 9.2,
        "axes.labelsize": 8.1,
        "axes.titleweight": "semibold",
        "axes.labelcolor": DARK,
        "axes.edgecolor": GRID,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "text.color": DARK,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 7.7,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white"
    })


def rows(ax, show_labels=True):
    labels = [f"{MARKET[a]}   {h}" if h == 1 else str(h) for a, h in CELLS]
    ax.set_yticks(DISPLAY_POSITIONS, labels if show_labels else [""] * len(labels))
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_ylim(-.55, 10.65)
    for y in (3, 7):
        ax.axhline(y, color=GRID, linewidth=.6, zorder=0)
    ax.axvline(0, color="#56636A", linewidth=.75, zorder=1)
    ax.tick_params(axis="x", length=2.5, pad=3)


def save_pdf(fig, destination, title):
    fig.savefig(destination, format="pdf", metadata={
        "Title": title, "Creator": "Matplotlib", "CreationDate": None, "ModDate": None
    })
    plt.close(fig)


def oracle_and_forecasts(root, out):
    oracle_file = require_file(root, "scope_extension_summary.csv", ["diagnostics"])
    oracle = pd.read_csv(oracle_file).set_index(["asset", "step"])
    historical = pd.read_csv(root / "results" / "paired_comparisons.csv")
    matched = indexed_cells(historical.query("focal == 'slff' and comparator == 'direct_sparse'"))
    persistent = indexed_cells(historical.query("focal == 'slff' and comparator == 'persistence'"))
    if not np.array_equal(matched["days"], persistent["days"]):
        raise ValueError("Comparison model panels have different numbers of forecast origins")
    steps = np.array([0, 1, 5, 10, 25, 100])
    positions = np.log1p(steps)
    curves = []
    for asset, horizon in CELLS:
        if oracle.loc[(asset, 0), "dates"] != matched.loc[(asset, horizon), "days"]:
            raise ValueError(f"Oracle/date sample discrepancy for {asset}")
        values = oracle.loc[asset, f"rmse_{horizon}"].loc[steps].to_numpy()
        curves.append(100 * (1 - values / values[0]))
    curves = np.stack(curves)
    median = np.median(curves, axis=0)
    minimum = curves.min(axis=0)
    maximum = curves.max(axis=0)
    fig = plt.figure(figsize=(7.08, 3.02))
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.04, 1]})
    fig.subplots_adjust(left=.078, right=.98, top=.83, bottom=.2, wspace=.5)

    left, right = axes
    left.set_title("A   Supplying realized prices", loc="left", pad=9)
    left.fill_between(positions, minimum, maximum, color=PALE, label="Nine-cell range", zorder=1)
    left.plot(positions, median, color=TEAL, linewidth=2, marker="o", markersize=3,
              label="Median", zorder=3)
    left.axvline(positions[3], color=DARK, alpha=.55, linestyle=(0, (2, 2)), linewidth=.8, zorder=0)
    left.annotate("10-step teacher", (positions[3], minimum[3]), xytext=(5, -15),
                  textcoords="offset points", fontsize=7.5, ha="left")
    left.set_xticks(positions, [str(s) for s in steps])
    left.set_xlabel("Refinement steps  (log-spaced axis)", labelpad=5)
    left.set_ylabel("Reduction in reconstruction RMSE (%)", labelpad=5)
    left.set_ylim(-3, 82)
    left.yaxis.set_major_locator(FixedLocator([0, 20, 40, 60, 80]))
    left.grid(axis="y", color=GRID, linewidth=.5, zorder=0)
    left.tick_params(length=2.5)
    left.legend(frameon=False, loc="lower right", fontsize=7.1, handlelength=1.6, borderaxespad=.2)

    right.set_title("B   Forecasting from history", loc="left", pad=9)
    rows(right)
    direct = matched.rmse_gain_pct.to_numpy()
    persist = persistent.rmse_gain_pct.to_numpy()
    right.hlines(DISPLAY_POSITIONS, np.minimum(direct, persist), np.maximum(direct, persist),
                 color="#ABB8BE", linewidth=.8)
    right.scatter(persist, DISPLAY_POSITIONS, marker="s", s=20, facecolor="white",
                  edgecolor=ORANGE, linewidth=1.1, label="vs. persistence", zorder=3)
    right.scatter(direct, DISPLAY_POSITIONS, marker="o", s=21, color=TEAL,
                  edgecolor="white", linewidth=.3, label="vs. direct training", zorder=4)
    right.set_xlim(-12, 2)
    right.set_xticks([-10, -5, 0])
    right.set_xlabel("Gain in forecast RMSE (%)", labelpad=5)
    right.set_ylabel("Market and horizon (sessions)", labelpad=4)
    right.legend(loc="lower left", frameon=False, ncols=1, fontsize=7.1, handlelength=.9,
                 borderaxespad=.15)
    # Place the legend above the data rows without obscuring the observations.
    right.get_legend().remove()
    fig.legend(*right.get_legend_handles_labels(), loc="upper right", frameon=False,
               ncols=2, fontsize=7, handlelength=1, columnspacing=1.1, bbox_to_anchor=(.995,.994))
    save_pdf(fig, out / "hindsight_and_forecast.pdf", "Hindsight reconstruction and issued forecasts")


def matched_ablation_panels(root, out, aux_file=None, code_file=None):
    aux_path = require_file(root, "aux_comparisons.csv", ["studies/aux", "studies/aux/results"],
                            aux_file)
    code_path = require_file(root, "code_comparisons.csv", ["studies/code", "studies/code/results"],
                             code_file)
    aux, code = pd.read_csv(aux_path), pd.read_csv(code_path)
    aux = indexed_cells(aux.query("period == 'history' and focal == 'aux1' and comparator == 'direct_sparse'"))
    code = code.query("period == 'historical' and model == 'slff'")
    zero = indexed_cells(code.query("reference == 'zero'"))
    refit = indexed_cells(code.query("reference == 'retrained_h'"))
    panels = [(aux, "rmse_gain_pct", "A   Auxiliary matching", "Reference: direct training", TEAL),
              (zero, "gain_pct", "B   Keep the fitted code", "Reference: set code to zero", ORANGE),
              (refit, "gain_pct", "C   Fit with the code", "Reference: refit history only", DARK)]

    fig, axes = plt.subplots(1, 3, figsize=(7.08, 3.04))
    fig.subplots_adjust(left=.124, right=.973, top=.785, bottom=.195, wspace=.23)
    for i, (ax, (tab, key, title, reference, color)) in enumerate(zip(axes, panels)):
        rows(ax, show_labels=(i == 0))
        if i == 0:
            ax.set_ylabel("Market and horizon (sessions)", labelpad=5)
        point = tab[key].to_numpy()
        low = tab["gain_ci_lower"].to_numpy()
        high = tab["gain_ci_upper"].to_numpy()
        if not (np.isfinite([point, low, high]).all() and np.all(low <= high)):
            raise ValueError(f"Malformed interval in {title}")
        ax.hlines(DISPLAY_POSITIONS, low, high, color=color, linewidth=1.2, zorder=3)
        ax.scatter(point, DISPLAY_POSITIONS, s=20, color=color, edgecolor="white", linewidth=.4,
                   zorder=4)
        limit = 1.11 * np.abs(np.r_[point, low, high]).max()
        ax.set_xlim(-limit, limit)
        ax.xaxis.set_major_locator(plt.MaxNLocator(nbins=4, symmetric=True, steps=[1, 2, 2.5, 5, 10]))
        ax.text(0, 1.185, title, transform=ax.transAxes, fontsize=8.65, fontweight="semibold")
        ax.text(0, 1.065, reference, transform=ax.transAxes, fontsize=7.45)
    fig.supxlabel("RMSE reduction relative to the named reference (%)", y=.026, fontsize=8.4)
    save_pdf(fig, out / "code_and_supervision.pdf", "Matched training and code ablations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only", choices=["all", "hindsight", "ablations"], default="all")
    parser.add_argument("--aux-file", type=Path)
    parser.add_argument("--code-file", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    style()
    if args.only in ("all", "hindsight"):
        oracle_and_forecasts(args.root, args.out)
    if args.only in ("all", "ablations"):
        matched_ablation_panels(args.root, args.out, args.aux_file, args.code_file)


if __name__ == "__main__":
    main()
