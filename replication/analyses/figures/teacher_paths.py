"""Render the compact teacher's input and gradient paths as a vector PDF."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle


def draw(target):
    ink = "#182A36"
    muted = "#465761"
    border = "#AEBAC0"
    accent = "#86552E"
    warm = "#F8F0E8"
    cold = "#EEF4F5"
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(6.45, 2.18))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, 6.45), ylim=(0, 2.18))
    ax.axis("off")

    # Coordinates are inches, so the same point sizes work in the paper.
    cells = [(0.03, 1.82), (2.17, 1.93), (4.45, 1.97)]

    def band(label, y):
        ax.text(0.03, y, label, fontsize=9.4, fontweight="bold",
                color=ink, va="center")

    def cell(index, bottom, title, lines, *, fill="white", edge=border):
        x, width = cells[index]
        height = 0.70
        ax.add_patch(Rectangle((x, bottom), width, height,
                               facecolor=fill, edgecolor=edge, linewidth=0.7))
        cx = x + width / 2
        count = len(lines)
        title_y = bottom + (0.51 if count == 2 else 0.47)
        ax.text(cx, title_y, title, fontsize=8.4, color=ink,
                ha="center", va="center", fontweight="semibold")
        for j, line in enumerate(lines):
            first_y = bottom + (0.30 if count == 2 else 0.24)
            ax.text(cx, first_y - j * 0.19, line, fontsize=8.2, color=muted,
                    ha="center", va="center")

    def arrows(bottom):
        y = bottom + 0.35
        for (x, width), (right, _) in zip(cells, cells[1:]):
            ax.add_patch(FancyArrowPatch((x + width + 0.025, y), (right - 0.025, y),
                                        arrowstyle="-|>", mutation_scale=9,
                                        linewidth=0.9, color=muted))

    band("A   Fitting the teacher-substitution model", 2.015)
    cell(0, 1.15, "Encode the history", [
        r"$h_t = B(X_t),\; e_t = g(X_t)$", r"Start at $z_0=e_t$"])
    cell(1, 1.15, r"Refine with outcome $Y_t$", [
        "Ten proximal steps", r"Hold $h_t,W,e_t$ fixed"], fill=warm, edge=accent)
    cell(2, 1.15, r"Detach $T_t=z_{10}$", [
        r"Prediction loss updates $B,W$", r"Matching and sparsity update $g$"])
    arrows(1.15)

    band("B   Issuing a forecast", 0.93)
    cell(0, 0.065, "Read the history", [r"Inputs through date $t$"])
    cell(1, 0.065, "Use the fitted encoders", [
        r"$h_t = B(X_t),\; e_t = g(X_t)$", "One forward pass"])
    cell(2, 0.065, "Issue the forecast", [
        r"$\widehat{Y}_t=h_t+We_t$", "Zero refinement steps"], fill=cold)
    arrows(0.065)
    fig.savefig(target, metadata={"Title": "Training and issuing the compact hindsight forecast",
                                 "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("teacher_paths.pdf"),
                        help="Destination PDF (default: beside this script).")
    draw(parser.parse_args().out)
