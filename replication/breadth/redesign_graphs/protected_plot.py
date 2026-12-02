"""Draw protected-period comparisons assembled after architecture selection."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def points(ax, rows, labels, color):
    y = list(reversed(range(len(labels))))
    for pos, row in zip(y, rows):
        ax.hlines(pos, row.ci_low_pct, row.ci_high_pct, linewidth=2, color=color)
        ax.scatter(row.gain_pct, pos, color=color, s=28, zorder=3)
    ax.set_yticks(y, labels)
    ax.set_ylim(-0.55, max(y) + 0.55)
    ax.axvline(0, color="#586875", linewidth=0.85, linestyle="--", zorder=0)
    ax.grid(axis="x", linewidth=.45, alpha=.28)
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("RMSE gain (%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    choice = json.loads((args.scores / "protected_decision.json").read_text())["champion"]
    scores = pd.read_csv(args.scores / "protected_comparisons.csv", dtype={"level": str})
    scores = scores.loc[(scores.L == 22) & (scores.focal == choice)]
    lookup = scores.set_index(["scope", "level", "comparator"])
    refs = ["persistence", "drift_train", "simple_selected"]
    horizon_scope = next(x for x in scores.scope.unique() if x in ["horizon", "q"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.45), layout="constrained")
    points(axes[0], [lookup.loc[("all", "all", b)] for b in refs],
           ["No change", "Training drift", "Validation-selected"], "#007d71")
    points(axes[1], [lookup.loc[(horizon_scope, str(q), "slff")] for q in [1,5,22]],
           ["1 session", "5 sessions", "22 sessions"], "#315a75")
    axes[0].set_title("A  Redesign vs. simple forecasts", loc="left", fontsize=10, weight="bold")
    axes[1].set_title("B  Redesign vs. original teacher", loc="left", fontsize=10, weight="bold")
    args.out.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out / "architecture_results.pdf", bbox_inches="tight",
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    main()
