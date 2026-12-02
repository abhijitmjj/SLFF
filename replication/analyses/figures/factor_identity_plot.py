"""Plot historical test-code occupancy and signed cross-refit coordinate correlations."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd


MARKETS = ("copper", "wti", "gold")
NAMES = ("Copper", "WTI", "Gold")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = args.root / "output" / "latents.csv"
    if not source.is_file():
        source = source.with_suffix(".csv.gz")
    keys = ["asset", "fold", "date", "seed"]
    observations = pd.read_csv(source, usecols=keys + ["coordinate", "split", "encoded"])
    observations = observations.loc[observations.split == "test"]
    assert not observations.duplicated(keys + ["coordinate"]).any()
    assert set(observations.coordinate) == set(range(16))
    assert np.isfinite(observations.encoded).all()
    daily = (
        observations.assign(active=observations.encoded.abs().gt(.001))
        .groupby(keys)["active"].agg(["size", "sum"])
    )
    assert daily["size"].eq(16).all()
    counts = daily["sum"].clip(lower=9).rename("active").reset_index()
    density = 100 * pd.crosstab(counts["asset"], counts["active"], normalize="index")
    density = density.reindex(index=MARKETS, columns=range(9, 17), fill_value=0)
    assert np.allclose(density.sum(axis=1), 100)

    correlations = pd.read_csv(args.root / "results" / "latent_stability.csv")
    validation_key = "validation_r_abs"
    test_key = "test_r_with_validation_sign"
    assert correlations.groupby("asset").size().eq(336).all()
    assert not correlations.duplicated(["asset", "fold", "seed_reference", "seed_other", "reference_coordinate"]).any()
    assert correlations[validation_key].between(0, 1).all()
    assert correlations[test_key].between(-1, 1).all()

    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.3,
                         "axes.labelsize":8,"xtick.labelsize":7.8,"ytick.labelsize":8.1,
                         "text.color":"#253441","axes.labelcolor":"#253441","pdf.fonttype":42})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.08, 2.32),
                                       gridspec_kw={"width_ratios":[1.14, 1]})
    fig.subplots_adjust(left=.071, right=.973, bottom=.218, top=.75, wspace=.255)
    cmap = LinearSegmentedColormap.from_list("observed_density", ["#F1F7F5", "#007880"])
    left.imshow(density.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=25, interpolation="nearest")
    for i in range(3):
        for j in range(8):
            value = density.iloc[i, j]
            left.text(j, i, f"{value:.0f}", ha="center", va="center", fontsize=7.7,
                      color="white" if value > 15 else "#22343C")
    left.set_xticks(range(8), ["≤9"] + list(map(str,range(10,17))))
    left.set_yticks(range(3), NAMES)
    left.set_xticks(np.arange(-.5, 8, 1), minor=True)
    left.set_yticks(np.arange(-.5, 3, 1), minor=True)
    left.grid(which="minor", color="white", linewidth=1.3)
    left.tick_params(which="both", length=0)
    left.set_xlabel("Active encoder coordinates out of 16", labelpad=5)
    left.set_title("A   Code use at the forecast origin", loc="left", fontsize=8.8, fontweight="bold", pad=20)
    left.text(0,1.05,"Percentage of date–seed observations", transform=left.transAxes, fontsize=7.7)

    val_color, test_color = "#8A7556", "#007781"
    right.set_title("B   Coordinate agreement across refits", loc="left", fontsize=8.8, fontweight="bold", pad=20)
    for x, color, text in ((0,val_color,"Validation"),(.52,test_color,"Held-out test")):
        right.plot([x,x+.062],[1.083,1.083],transform=right.transAxes,clip_on=False,lw=2.5,color=color)
        right.text(x+.082,1.085,text,transform=right.transAxes, fontsize=7.5,va="center")
    for i, asset in enumerate(MARKETS):
        data = correlations[correlations.asset == asset]
        for offset, field, color in ((.13,validation_key,val_color),(-.13,test_key,test_color)):
            q10,q25,q50,q75,q90 = np.quantile(data[field], [.1,.25,.5,.75,.9])
            y = 2-i+offset
            right.plot([q10,q90],[y,y],color=color,lw=.85,zorder=2)
            right.plot([q25,q75],[y,y],color=color,lw=3.6,solid_capstyle="butt",zorder=3)
            right.scatter(q50,y,s=17,marker="o",color=color,edgecolor="white",linewidth=.6,zorder=4)
    right.axvline(0,color="#727D81",ls=(0,(2,2)),lw=.7,zorder=0)
    right.set_yticks([2,1,0],NAMES)
    right.set_xlim(-.08,.58)
    right.set_xticks([0,.2,.4])
    right.set_ylim(-.5,2.5)
    right.tick_params(axis="y",length=0, pad=3)
    right.tick_params(axis="x",length=2,color="#849096")
    right.set_xlabel("Correlation of the matched coordinates", labelpad=5)
    for axis in (left,right):
        for where, spine in axis.spines.items():
            spine.set_visible(axis is right and where=="bottom")
            spine.set_color("#C3CCD0")
    file = args.out / "factor_identity.pdf"
    fig.savefig(file, metadata={"Title":"Code occupancy and reproducibility of matched coordinates",
                                "CreationDate":None, "ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    main()
