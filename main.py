"""Command-line entry point for the SLFF econometrics, Ridge audit, SNR, and figure suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from slff.econometrics import run_all_econometrics
from slff.generate_new_figures import generate_all
from slff.ridge_audit import run_ridge_audit
from slff.snr_experiment import run_snr_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=["all", "econometrics", "ridge", "snr", "figures"],
        default="all",
        nargs="?",
        help="Which analysis stage to execute (default: all).",
    )
    parser.add_argument("--root", type=Path, default=Path("replication"))
    parser.add_argument("--out", type=Path, default=Path("replication/studies/audit_upgrades"))
    parser.add_argument("--fig-dir", type=Path, default=Path("paper/figures"))
    parser.add_argument("--draws", type=int, default=4999)
    args = parser.parse_args()

    root = args.root.resolve()
    out = args.out.resolve()
    fig_dir = args.fig_dir.resolve()

    if args.stage in ("all", "econometrics"):
        run_all_econometrics(root, out, draws=args.draws)
    if args.stage in ("all", "ridge"):
        run_ridge_audit(root, out, draws=args.draws)
    if args.stage in ("all", "snr"):
        run_snr_experiment(out)
    if args.stage in ("all", "figures"):
        generate_all(out, fig_dir)


if __name__ == "__main__":
    main()
