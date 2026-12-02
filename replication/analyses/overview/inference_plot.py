"""Plot sensitivity to block length and test statistic for five-session gold."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.root / "studies/inference/inference_audit.csv")
    gold = data.loc[(data.asset == "gold") & (data.horizon == 5)]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.9), sharey=True, layout="constrained")
    series = [
        ("p_boot_holm", "Squared-loss bootstrap", "#285276", "o", -0.7),
        ("p_hac_mse_holm", "Squared-loss HAC", "#bf652a", "s", 0),
        ("p_hac_gain_holm", "RMSE-gain HAC", "#008673", "^", 0.7),
    ]
    panels = [("later", "A   2026 compact model"), ("recurrent", "B   Historical 16-unit recurrent model")]
    plotted = gold.loc[gold.panel.isin([panel for panel, _ in panels]), [line[0] for line in series]]
    lower = min(0.000008, plotted.min().min() / 1.4)
    upper = max(0.24, plotted.max().max() * 1.4)
    for ax, (panel, title) in zip(axes, panels):
        values = gold.loc[gold.panel == panel].sort_values("window")
        for name, label, color, marker, offset in series:
            ax.plot(values.window + offset, values[name], marker=marker, color=color,
                    label=label, lw=1.15, ms=5, alpha=0.92)
        ax.set_title(title, fontsize=9.2, loc="left", weight="bold")
        ax.set_yscale("log")
        ax.set_ylim(lower, upper)
        ax.set_xlim(7.5, 43)
        ax.set_xticks([10, 20, 40])
        ax.set_xlabel("Block length / HAC bandwidth (sessions)", fontsize=8.1)
        ax.axhline(0.05, ls="--", lw=0.85, color="#626c72")
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.4, alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    ticks = ["0.00001", "0.0001", "0.001", "0.01", "0.05", "0.10"]
    axes[0].yaxis.set_major_locator(FixedLocator([float(tick) for tick in ticks]))
    axes[0].yaxis.set_major_formatter(FixedFormatter(ticks))
    axes[0].set_ylabel("Holm-adjusted p (log scale)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "inference_sensitivity.pdf", bbox_inches="tight", pad_inches=0.04,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
