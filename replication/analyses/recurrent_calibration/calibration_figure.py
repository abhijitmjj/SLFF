"""Show how amplitude controls change the recurrent teacher/direct RMSE comparison."""

from pathlib import Path
import argparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.results / "paired_gains.csv", dtype={"horizon": str})
    pairs = [
        ("teacher", "direct", "Raw forecasts"),
        ("teacher", "amplitude_direct", "Direct matched to teacher RMS"),
        ("teacher", "scaled_direct", "Direct weight fitted"),
        ("scaled_teacher", "scaled_direct", "Both weights fitted"),
    ]
    panels = [
        ("development", "wti", "22", "A   WTI, 22 sessions"),
        ("transfer", "all", "all", "B   Twelve-market aggregate"),
    ]
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8.6, "pdf.fonttype": 42}
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 2.6), constrained_layout=True)
    for i, (ax, (panel, asset, horizon, title)) in enumerate(zip(axes, panels)):
        local = data.loc[
            (data.panel == panel) & (data.asset == asset) & (data.horizon == horizon)
        ].set_index(["focal", "reference"])
        for pos, (left, right, label) in enumerate(pairs):
            row = local.loc[(left, right)]
            color = "#007768" if pos == 3 else "#24516D"
            ax.hlines(3 - pos, row.ci_low_pct, row.ci_high_pct, color=color, lw=1.8)
            ax.scatter(row.gain_pct, 3 - pos, s=25, zorder=3, color=color)
        ax.set_yticks([3, 2, 1, 0], [p[2] if i == 0 else "" for p in pairs])
        ax.set_ylim(-0.4, 3.6)
        ax.axvline(0, ls="--", lw=0.8, color="#465764", zorder=0)
        ax.set_title(title, loc="left", fontsize=9.5, weight="bold")
        ax.set_xlabel("Teacher gain over direct (%)")
        ax.grid(axis="x", lw=0.4, alpha=0.3)
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        args.out / "recurrent_shrinkage.pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
