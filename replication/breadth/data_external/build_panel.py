"""Verify frozen OHLCV bytes and reconstruct the weekday Close panel for 12 futures."""

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd


def git_blob_sha1(raw):
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def read_frozen_file(folder, entry, fetch):
    path = folder / entry["raw_path"]
    if fetch:
        with urllib.request.urlopen(entry["download_url"], timeout=60) as response:
            raw = response.read()
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != entry["sha256"] or git_blob_sha1(raw) != entry["git_blob_sha1"]:
        raise ValueError(f'Content check failed for {entry["raw_path"]}')
    if fetch:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(raw)
        os.replace(temp, path)
    data = pd.read_csv(path, parse_dates=["data"], float_precision="round_trip")
    if list(data.columns) != ["data", "Open", "High", "Low", "Close", "Volume"]:
        raise ValueError(f"Unexpected source columns in {path}")
    if data.data.isna().any() or not data.data.is_unique or not data.data.is_monotonic_increasing:
        raise ValueError(f"Invalid source dates in {path}")
    if not np.isfinite(data.Close).all():
        raise ValueError(f"Invalid source close in {path}")
    weekday = data.loc[data.data.dt.weekday < 5]
    if len(weekday) != entry["weekday_close_rows"] or len(data) != entry["raw_rows"]:
        raise ValueError(f"Unexpected row count in {path}")
    return weekday.set_index("data").Close


def build(folder, fetch=False):
    manifest = json.loads((folder / "manifest.json").read_text())
    series = {e["asset"]: read_frozen_file(folder, e, fetch) for e in manifest["instruments"]}
    panel = pd.DataFrame(series).sort_index().rename_axis("date")
    temp = folder / "prices.tmp"
    panel.to_csv(temp)
    if hashlib.sha256(temp.read_bytes()).hexdigest() != manifest["panel_sha256"]:
        raise ValueError("Derived panel hash mismatch. Check pandas version and platform.")
    os.replace(temp, folder / "prices.csv")
    print(f"Verified {len(series)} raw files and {panel.count().sum()} observed weekday closes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--fetch", action="store_true", help="Download and verify the pinned raw OHLCV files.")
    options = parser.parse_args()
    build(options.data_dir, options.fetch)
