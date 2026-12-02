"""Produce the transfer-study figure and comparison table from the paired scores."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator


def label_market(value):
    return value.replace("_", " ").capitalize()


def draw(ax, rows, labels, highlighted):
    for k, (_, r) in enumerate(rows.iterrows()):
        y = len(rows) - k - 1
        color = "#087867" if highlighted[k] else "#284762"
        ax.plot([r.ci_low_pct, r.ci_high_pct], [y, y], color=color, lw=1.5, solid_capstyle="round")
        ax.scatter(r.gain_pct, y, s=28 if highlighted[k] else 18, color=color,
                   marker="D" if highlighted[k] else "o", zorder=3)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(labels[::-1])
    ax.set_ylim(-.8, len(rows)-.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", color="#d7dfe3", linewidth=.6)
    ax.set_axisbelow(True)
    ax.axvline(0, color="#53636c", lw=1.0, linestyle="--")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlim(-12, 2)
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.set_xlabel("RMSE gain (%)")


def make_figure(compact, out):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.5, "pdf.fonttype":42})
    fig, (left,right) = plt.subplots(1,2,figsize=(7.4,3.8), layout="constrained",
                                     gridspec_kw={"width_ratios":[1,1.12]})
    keys = ["simple_selected","persistence","drift_train","drift_252","ar_ridge","direct"]
    left_rows = compact.query('scope=="all" and focal=="slff"').set_index("comparator").loc[keys]
    draw(left,left_rows,["Validation-selected","No change","Full training drift","252-session drift","Ridge AR","Direct neural model"],
         [True,False,False,False,False,False])
    left.set_title("A   Pooled across 12 markets",loc="left",fontsize=9.1,weight="bold")
    markets = compact.query('scope=="asset" and focal=="slff" and comparator=="simple_selected"').sort_values("gain_pct",ascending=False)
    draw(right,markets,[label_market(x) for x in markets.level], [False]*len(markets))
    right.set_title("B   Against validation-selected baseline",loc="left",fontsize=9.1,weight="bold")
    fig.savefig(out/"external_benchmarks.pdf", bbox_inches="tight", pad_inches=.04,
                metadata={"CreationDate":None,"ModDate":None, "Title":"Hindsight supervision on twelve additional futures markets"})
    plt.close(fig)


def read_table(folder):
    data = pd.read_csv(folder/"aggregate_results.csv", dtype={"level":str})
    return data.loc[data.L == 22].copy()


def numeric(x):
    return f"{x:+.3f}" if 0 < abs(x) < .005 else f"{x:+.2f}"


def table_rows(data, models, direct):
    data = data[data.scope=="all"].set_index(["focal","comparator"])
    rows = []
    for label, key in models:
        selected=data.loc[(key,"simple_selected")]
        persist=data.loc[(key,"persistence")]
        matched=numeric(data.loc[(key,direct),"gain_pct"]) if direct != key else r"\textemdash"
        interval=f"[{selected.ci_low_pct:.2f}, {selected.ci_high_pct:.2f}]"
        rows.append(" & ".join([label, numeric(selected.gain_pct),interval,numeric(persist.gain_pct),matched])+r" \\")
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact",type=Path,required=True)
    parser.add_argument("--blend",type=Path)
    parser.add_argument("--wide",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    compact=read_table(args.compact)
    make_figure(compact,args.out)
    lines = [
        r"\begin{table}[htbp]\centering\small",
        r"\caption{Forecasts on twelve additional markets. Entries are equal-weight geometric RMSE gains (\%) against the named comparator. The pointwise 95\% interval is for the validation-selected baseline comparison. Direct neural comparisons match architecture and, for the blends, the validation weighting procedure.}",
        r"\label{tab:expanded-forecasts}\begin{tabular}{lrrrr}\toprule",
        r"Training rule & vs. selected & 95\% interval & vs. no change & vs. direct \\ \midrule",
        r"\multicolumn{5}{l}{\emph{Compact model, seven test years}}\\",
    ]
    lines.extend(table_rows(compact,[("Substitution","slff"),("Direct","direct"),("Auxiliary matching","aux1")],"direct"))
    if args.blend:
        lines.extend([r"\addlinespace",r"\multicolumn{5}{l}{\emph{Validation-weighted combination with the selected baseline, seven test years}}\\"])
        lines.extend(table_rows(read_table(args.blend),[("Substitution","blend_slff"),("Direct","blend_direct"),("Auxiliary matching","blend_aux1")],"blend_direct"))
    if args.wide:
        lines.extend([r"\addlinespace",r"\multicolumn{5}{l}{\emph{Wide recurrent model, three test years}}\\"])
        lines.extend(table_rows(read_table(args.wide),[("Substitution","slff"),("Direct","direct")],"direct"))
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    (args.out/"external_benchmarks_table.tex").write_text("\n".join(lines)+"\n")
    print("Wrote",args.out/"external_benchmarks.pdf","and",args.out/"external_benchmarks_table.tex")


if __name__ == "__main__":
    main()
