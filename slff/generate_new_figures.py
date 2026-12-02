"""Generate publication-grade vector PDF figures for the econometrics, Ridge, and SNR analyses.

Outputs (matching typography and color palette of replication/analyses/figures/make_figures.py):
- paper/figures/snr_transition.pdf
- paper/figures/ridge_penalty_audit.pdf
- paper/figures/econometric_inference_summary.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TEAL = "#007782"
ORANGE = "#B25413"
DARK = "#263442"
MUTED = "#56636A"
GRID = "#D9DFE3"
PALE_TEAL = "#D9EBEB"
PALE_ORANGE = "#F4E3D7"
SLATE = "#4C6A85"

MARKET = {"copper": "Copper", "wti": "WTI", "gold": "Gold"}
CELLS = [(a, h) for a in ("copper", "wti", "gold") for h in (1, 5, 22)]


def apply_style() -> None:
    """Apply clean journal typography matching the archive figures."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "font.weight": "normal",
            "axes.titlesize": 8.9,
            "axes.labelsize": 8.0,
            "axes.titleweight": "semibold",
            "axes.labelcolor": DARK,
            "axes.edgecolor": GRID,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "text.color": DARK,
            "xtick.color": DARK,
            "ytick.color": DARK,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.3,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
        }
    )


def save_pdf(fig: plt.Figure, destination: Path, title: str) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        destination,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.06,
        metadata={"Title": title, "Creator": "Matplotlib", "CreationDate": None, "ModDate": None},
    )
    plt.close(fig)


def plot_snr_transition(data_dir: Path, out_path: Path) -> None:
    """3-panel SNR transition figure: (A) Teacher vs direct & code gain, (B) Alignment & factor recovery, (C) Shrinkage & oracle mirage."""
    apply_style()
    df = pd.read_csv(data_dir / "snr_transition_summary.csv")
    fb = df[df["architecture"] == "full_bypass"].sort_values("r2_true")
    pb = df[df["architecture"] == "pure_bottleneck"].sort_values("r2_true")

    x_ticks = pb["r2_true"].to_numpy()
    x_pos = np.arange(len(x_ticks))
    x_labels = [f"{v:g}" for v in x_ticks]

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.55))
    fig.subplots_adjust(left=0.07, right=0.985, top=0.83, bottom=0.22, wspace=0.36)

    # Panel A: Teacher vs Direct gain (%) across SNR
    ax = axes[0]
    ax.set_title("A   Teacher vs. direct RMSE gain", loc="left", pad=7)
    ax.axvspan(-0.35, 1.35, color="#F3F5F7", zorder=0)
    ax.axhline(0.0, color=MUTED, linewidth=0.75, linestyle="--", zorder=1)
    for sub, color, label, marker in [
        (pb, TEAL, "Pure bottleneck ($h=0$)", "o"),
        (fb, ORANGE, "With bypass ($h + We$)", "s"),
    ]:
        y = sub["teacher_vs_direct_gain_pct_mean"].to_numpy()
        se = sub["teacher_vs_direct_gain_pct_std"].to_numpy() / np.sqrt(5.0)
        ax.fill_between(x_pos, y - se, y + se, color=color, alpha=0.16, linewidth=0)
        ax.plot(x_pos, y, color=color, marker=marker, markersize=3.8, linewidth=1.5, label=label)
    ax.text(0.5, 0.40, "Commodity\nSNR", ha="center", va="top", fontsize=6.6, color=MUTED)
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel(r"True predictability $R^2_{\mathrm{true}}$")
    ax.set_ylabel("RMSE gain over direct (%)")
    ax.set_ylim(-0.72, 0.46)
    ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
    ax.legend(frameon=False, loc="lower right", handlelength=1.4)

    # Panel B: Encoder-teacher alignment R^2 and factor recovery
    ax = axes[1]
    ax.set_title("B   Alignment & factor recovery", loc="left", pad=7)
    ax.axvspan(-0.35, 1.35, color="#F3F5F7", zorder=0)
    ax.axhline(0.0, color=MUTED, linewidth=0.75, linestyle="--", zorder=1)
    # Random init floor
    floor = float(pb["factor_recovery_init_floor_mean"].mean())
    ax.axhline(floor, color=MUTED, linewidth=0.8, linestyle=":", zorder=1, label=f"Init floor ({floor:.2f})")
    ax.plot(
        x_pos,
        pb["r2_encoder_teacher_align_mean"],
        color=TEAL,
        marker="o",
        markersize=3.8,
        linewidth=1.5,
        label=r"Align $R^2$ (bottleneck)",
    )
    ax.plot(
        x_pos,
        pb["factor_recovery_teacher_mean"],
        color=SLATE,
        marker="^",
        markersize=3.8,
        linewidth=1.4,
        linestyle="-",
        label=r"Factor $|r|$ (bottleneck)",
    )
    ax.plot(
        x_pos,
        fb["r2_encoder_teacher_align_mean"],
        color=ORANGE,
        marker="s",
        markersize=3.4,
        linewidth=1.3,
        linestyle="--",
        label=r"Align $R^2$ (bypass)",
    )
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel(r"True predictability $R^2_{\mathrm{true}}$")
    ax.set_ylabel(r"Test $R^2$ / matched $|r|$")
    ax.set_ylim(-0.05, 0.96)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
    ax.legend(frameon=False, loc="upper left", handlelength=1.4, fontsize=6.5, labelspacing=0.30)

    # Panel C: Validation shrinkage weight vs persistent oracle reconstruction gain
    ax = axes[2]
    ax.set_title("C   Shrinkage vs. oracle mirage", loc="left", pad=7)
    ax.axvspan(-0.35, 1.35, color="#F3F5F7", zorder=0)
    ax.plot(
        x_pos,
        pb["val_shrink_weight_teacher_mean"],
        color=TEAL,
        marker="o",
        markersize=3.8,
        linewidth=1.5,
        label="Val. shrinkage (bottleneck)",
    )
    ax.plot(
        x_pos,
        fb["val_shrink_weight_teacher_mean"],
        color=ORANGE,
        marker="s",
        markersize=3.5,
        linewidth=1.4,
        label="Val. shrinkage (bypass)",
    )
    ax.plot(
        x_pos,
        fb["hindsight_recon_gain_pct_mean"] / 100.0,
        color=DARK,
        marker="D",
        markersize=3.2,
        linewidth=1.2,
        linestyle=":",
        label="Oracle recon. drop / 100",
    )
    ax.set_xticks(x_pos, x_labels)
    ax.set_xlabel(r"True predictability $R^2_{\mathrm{true}}$")
    ax.set_ylabel("Weight / fractional RMSE drop")
    ax.set_ylim(-0.04, 1.08)
    ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
    ax.legend(
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
        loc="lower right",
        bbox_to_anchor=(1.01, 0.01),
        handlelength=1.3,
        fontsize=6.3,
        labelspacing=0.28,
    )

    save_pdf(fig, out_path, "Synthetic SNR transition for hindsight supervision")


def plot_ridge_penalty_audit(data_dir: Path, out_path: Path) -> None:
    """2-panel Ridge & AR-Ridge audit figure: (A) Core 3-market gain & SLFF comparison, (B) Selected penalty shift."""
    apply_style()
    metrics = pd.read_csv(data_dir / "ridge_audit_core_metrics.csv").set_index(["asset", "horizon"]).loc[CELLS].reset_index()
    fits = pd.read_csv(data_dir / "ridge_audit_core_fits.csv")
    ext_sel = pd.read_csv(data_dir / "ridge_audit_external_selections.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.25, 3.05), gridspec_kw={"width_ratios": [1.24, 1.0]})
    fig.subplots_adjust(left=0.11, right=0.985, top=0.78, bottom=0.18, wspace=0.34)

    # Panel A: Core 3-market RMSE relative to persistence (%) for Orig Ridge, Expanded Ridge, and SLFF
    ax = axes[0]
    ax.set_title("A   Core markets: RMSE gain vs. persistence (%)", loc="left", pad=22)
    y_pos = np.array([10, 9, 8, 6, 5, 4, 2, 1, 0], dtype=float)
    labels = [f"{MARKET[a]}  {h}" if h == 1 else str(h) for a, h in CELLS]
    ax.axvline(0.0, color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
    for sep in (3.0, 7.0):
        ax.axhline(sep, color=GRID, linewidth=0.6, zorder=0)

    # Connect original ridge to expanded ridge with arrows/segments showing error reduction
    x_orig = metrics["ridge_orig_vs_persist_pct"].to_numpy()
    x_exp = metrics["ridge_expanded_vs_persist_pct"].to_numpy()
    x_slff = 100.0 * (1.0 - metrics["rmse_slff"].to_numpy() / metrics["rmse_persistence"].to_numpy())

    for yi, xo, xe in zip(y_pos, x_orig, x_exp):
        ax.plot([xo, xe], [yi, yi], color=TEAL, linewidth=1.4, alpha=0.7, zorder=2)
    ax.scatter(x_orig, y_pos, color=SLATE, marker="o", s=24, facecolors="white", linewidths=1.3, zorder=3, label=r"Ridge ($\lambda_{\mathrm{ridge}}\leq 1$)")
    ax.scatter(x_exp, y_pos, color=TEAL, marker="o", s=26, zorder=4, label=r"Ridge ($\lambda_{\mathrm{ridge}}\leq 10^4$)")
    ax.scatter(x_slff, y_pos, color=ORANGE, marker="D", s=20, zorder=3, label="Compact SLFF")

    ax.set_yticks(y_pos, labels)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.65, 10.75)
    ax.set_xlim(-11.8, 0.8)
    ax.set_xlabel("RMSE gain vs. persistence (%)  [0 = persistence]")
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.7)
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.06, 1.00),
        ncol=3,
        columnspacing=0.65,
        handletextpad=0.2,
        fontsize=6.6,
    )

    # Panel B: Selected penalty distribution under expanded grid (Core 21 folds vs External 252 cells)
    ax = axes[1]
    ax.set_title(r"B   Selected $\lambda_{\mathrm{ridge}}$ under expanded grid", loc="left", pad=22)
    grid_vals = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]
    grid_labels = ["0.01", "0.1", "1", "10", "$10^2$", "$10^3$", "$10^4$"]
    core_share = [100.0 * (fits["alpha_expanded"] == g).mean() for g in grid_vals]
    ext_share = [100.0 * (ext_sel["ar_alpha_expanded"] == g).mean() for g in grid_vals]

    idx = np.arange(len(grid_vals))
    w = 0.36
    ax.axvspan(-0.5, 2.5, color="#F3F5F7", zorder=0)
    ax.axvline(2.5, color=MUTED, linewidth=0.8, linestyle=":", zorder=1)
    ax.bar(idx - w / 2, core_share, width=w, color=TEAL, label="Core Ridge (21)", zorder=3)
    ax.bar(idx + w / 2, ext_share, width=w, color=ORANGE, alpha=0.85, label="Ext. AR-Ridge (252)", zorder=3)
    ax.text(1.0, 56.5, "Original\ngrid cap", ha="center", va="top", fontsize=6.7, color=MUTED)
    ax.set_xticks(idx, grid_labels)
    ax.set_xlabel(r"Validation-selected ridge penalty $\lambda_{\mathrm{ridge}}$")
    ax.set_ylabel("Share of folds / cells (%)")
    ax.set_ylim(0, 62)
    ax.grid(axis="y", color=GRID, linewidth=0.5, alpha=0.7)
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.00),
        ncol=2,
        columnspacing=0.9,
        handletextpad=0.35,
        fontsize=6.9,
    )

    save_pdf(fig, out_path, "Expanded Ridge and AR-Ridge penalty grid audit")


def plot_econometric_summary(data_dir: Path, out_path: Path) -> None:
    """3-panel econometric summary: (A) Core MCS inclusion, (B) Protected 2026 MCS p-values, (C) Single-seed vs ensemble gain."""
    apply_style()
    mcs_core = pd.read_csv(data_dir / "econometrics_mcs_core.csv")
    mcs_prot = pd.read_csv(data_dir / "econometrics_mcs_protected_2026.csv")
    ens = pd.read_csv(data_dir / "econometrics_seed_ensemble.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.45, 2.95), gridspec_kw={"width_ratios": [1.0, 1.0, 1.05]})
    fig.subplots_adjust(left=0.11, right=0.985, top=0.78, bottom=0.19, wspace=0.58)

    # Panel A: Core Historical MCS inclusion counts (out of 9 cells)
    ax = axes[0]
    ax.set_title("A   Core historical MCS (/9)", loc="left", pad=20)
    hist = mcs_core[mcs_core["panel"] == "core_historical"]
    order = ["persistence", "boosting", "lstm_direct", "lstm_teacher", "ci_patch", "ridge", "direct_sparse", "slff", "patch_attention"]
    pretty = {
        "persistence": "Persistence",
        "boosting": "HistGBM",
        "lstm_direct": "LSTM direct",
        "lstm_teacher": "LSTM teacher",
        "ci_patch": "CI Patch",
        "ridge": "Ridge (orig.)",
        "direct_sparse": "Direct sparse",
        "slff": "Compact SLFF",
        "patch_attention": "Joint Patch",
    }
    c95 = [int(hist[hist["model"] == m]["in_mcs_95"].sum()) for m in order]
    c90 = [int(hist[hist["model"] == m]["in_mcs_90"].sum()) for m in order]
    y = np.arange(len(order))
    ax.barh(y, c95, height=0.62, color=PALE_TEAL, edgecolor=TEAL, linewidth=0.7, label=r"$\widehat{\mathcal{M}}_{95\%}$")
    ax.barh(y, c90, height=0.40, color=TEAL, label=r"$\widehat{\mathcal{M}}_{90\%}$")
    ax.set_yticks(y, [pretty[m] for m in order])
    ax.invert_yaxis()
    ax.set_xlim(0, 9.8)
    ax.set_xticks([0, 3, 6, 9])
    ax.set_xlabel("Cells retained (of 9)")
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.7)
    ax.legend(frameon=False, loc="lower right", fontsize=6.8)

    # Panel B: 2026 Protected 12-Market MCS p-values (horizon == all)
    ax = axes[1]
    ax.set_title("B   2026 protected MCS $p$", loc="left", pad=20)
    prot = mcs_prot[mcs_prot["horizon"] == "all"].sort_values("mcs_p_value", ascending=False)
    p_labels = {
        "drift_train": "Train drift",
        "persistence": "Persistence",
        "pooled": "Pooled OHLCV",
        "simple_selected": "Simple rule",
        "bolt": "Chronos-Bolt",
        "slff": "Compact SLFF",
        "direct": "Compact direct",
    }
    yp = np.arange(len(prot))
    pvals = prot["mcs_p_value"].to_numpy()
    colors = [TEAL if p >= 0.10 else ORANGE for p in pvals]
    ax.barh(yp, np.maximum(pvals, 0.012), height=0.58, color=colors, alpha=0.9)
    for y_i, pv in zip(yp, pvals):
        if pv < 0.01:
            ax.text(0.13, y_i, f"$p={pv:.4f}$", va="center", ha="left", fontsize=6.4, color=ORANGE)
    ax.axvline(0.10, color=MUTED, linewidth=0.85, linestyle="--", label=r"$\alpha=0.10$")
    ax.axvline(0.05, color=DARK, linewidth=0.75, linestyle=":", label=r"$\alpha=0.05$")
    ax.set_yticks(yp, [p_labels.get(m, m) for m in prot["model"]])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(r"Hansen MCS $p$-value")
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.7)
    ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1.02, 0.42), fontsize=6.6)

    # Panel C: Seed-ensemble vs single-seed gain vs persistence (SLFF)
    ax = axes[2]
    ax.set_title("C   Single-seed vs. 3-seed ens.", loc="left", pad=20)
    e_rows = [
        ("Core Cu 1d", ens.query("panel=='core_historical' and model=='slff' and asset=='copper' and horizon==1").iloc[0]),
        ("Core Cu 22d", ens.query("panel=='core_historical' and model=='slff' and asset=='copper' and horizon==22").iloc[0]),
        ("Core WTI 22d", ens.query("panel=='core_historical' and model=='slff' and asset=='wti' and horizon==22").iloc[0]),
        ("Core Au 22d", ens.query("panel=='core_historical' and model=='slff' and asset=='gold' and horizon==22").iloc[0]),
        ("12-mkt compact", ens.query("panel=='transfer_compact_12markets' and model=='slff'").iloc[0]),
        ("12-mkt wide", ens.query("panel=='transfer_wide_12markets' and model=='slff'").iloc[0]),
    ]
    ye = np.arange(len(e_rows))
    ss = np.array([r["single_seed_gain_vs_persist_pct"] for _, r in e_rows])
    en = np.array([r["ensemble_gain_vs_persist_pct"] for _, r in e_rows])
    ax.axvline(0.0, color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
    for yi, s_val, e_val in zip(ye, ss, en):
        ax.plot([s_val, e_val], [yi, yi], color=TEAL, linewidth=1.5, zorder=2)
    ax.scatter(ss, ye, color=ORANGE, marker="o", s=24, facecolors="white", linewidths=1.3, zorder=3, label="Single-seed")
    ax.scatter(en, ye, color=TEAL, marker="o", s=25, zorder=4, label="3-seed ens.")
    ax.set_yticks(ye, [lbl for lbl, _ in e_rows])
    ax.invert_yaxis()
    ax.set_ylim(5.6, -0.6)
    ax.set_xlim(-11.8, 0.8)
    ax.set_xlabel("SLFF gain vs. persistence (%)")
    ax.tick_params(axis="y", length=0, pad=3)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.5, alpha=0.7)
    ax.legend(
        frameon=False,
        loc="lower left",
        bbox_to_anchor=(-0.05, 1.00),
        ncol=2,
        columnspacing=0.7,
        handletextpad=0.25,
        fontsize=6.7,
    )

    save_pdf(fig, out_path, "Econometric inference, MCS, and seed-ensemble decomposition")


def generate_all(data_dir: Path, fig_dir: Path) -> list[Path]:
    outputs = [
        fig_dir / "snr_transition.pdf",
        fig_dir / "ridge_penalty_audit.pdf",
        fig_dir / "econometric_inference_summary.pdf",
    ]
    plot_snr_transition(data_dir, outputs[0])
    plot_ridge_penalty_audit(data_dir, outputs[1])
    plot_econometric_summary(data_dir, outputs[2])
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("replication/studies/audit_upgrades"))
    parser.add_argument("--out-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    outputs = generate_all(args.data_dir.resolve(), args.out_dir.resolve())
    for p in outputs:
        print(f"Wrote {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
