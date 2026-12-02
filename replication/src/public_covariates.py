"""Fetch official, latest-vintage US financial series and construct lagged predictors.

Default reads archived input CSVs from data/. With --refresh, replace them with
current FRED observations in the same fixed observation-date interval. A refresh
may differ from the archived extract if the source incorporates corrections.
"""
import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen

SERIES = {"DGS2": 7, "DGS10": 7, "DEXUSEU": 10}
ROOT = Path(__file__).resolve().parents[1]
START = dt.date(2004, 1, 1)
END = dt.date(2026, 11, 20)
DAY = dt.timedelta(days=1)


def download(directory, series):
    url = ("https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + series
           + "&cosd=" + START.isoformat() + "&coed=" + END.isoformat())
    req = Request(url, headers={"User-Agent": "Public commodity research reproduction"})
    with urlopen(req, timeout=60) as reply:
        rows = csv.reader(io.StringIO(reply.read().decode("utf-8-sig")))
        next(rows)
        with (directory / f"aux_{series}.csv").open("w") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(["date", "value"])
            for date, value in rows:
                writer.writerow([date, "" if value in (".", "") else value])


def read_observations(path):
    with path.open() as handle:
        rows = list(csv.DictReader(handle))
    dates = [r["date"] for r in rows]
    if dates != sorted(set(dates)):
        raise ValueError(f"Dates are not unique and strictly increasing: {path}")
    return {dt.date.fromisoformat(r["date"]): float(r["value"]) for r in rows
            if r["value"] not in ("", ".")}


def build(directory):
    streams = {}
    metadata = {}
    for series in SERIES:
        path = directory / f"aux_{series}.csv"
        streams[series] = read_observations(path)
        metadata[series] = {
            "observations": len(streams[series]),
            "first_observation": min(streams[series]).isoformat(),
            "last_observation": max(streams[series]).isoformat(),
            "fixed_availability_lag_calendar_days": SERIES[series],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "origin": "https://fred.stlouisfed.org/data/" + series,
        }
    columns = ["DGS2_change_7d_pp", "DGS10_change_7d_pp",
               "USD_per_EUR_return_7d_log", "DGS10_minus_DGS2_pp"]
    known = {}
    published = {}
    history = {}
    fpath = directory / "aux_asof.csv"
    with fpath.open("w") as out, (directory / "aux_asof_origins.csv").open("w") as dates_out:
        writer = csv.writer(out, lineterminator="\n")
        origins = csv.writer(dates_out, lineterminator="\n")
        writer.writerow(["date", *columns])
        origins.writerow(["date", *SERIES])
        day = START
        while day <= END:
            for series, lag in SERIES.items():
                observation_date = day - lag * DAY
                if observation_date in streams[series]:
                    known[series] = streams[series][observation_date]
                    published[series] = observation_date
            if len(known) == len(SERIES):
                history[day] = dict(known)
                previous = history.get(day - 7 * DAY)
                if previous:
                    values = [known[s] - previous[s] for s in ("DGS2", "DGS10")]
                    values += [math.log(known["DEXUSEU"] / previous["DEXUSEU"]),
                               known["DGS10"] - known["DGS2"]]
                    writer.writerow([day.isoformat(), *[format(v, ".12g") for v in values]])
                    origins.writerow([day.isoformat(), *[published[s].isoformat() for s in SERIES]])
            day += DAY
    metadata["construction"] = {
        "extract_as_of": "2026-11-21",
        "vintage_warning": "Latest-vintage historical observations; a fixed lag controls scheduled publication but cannot remove subsequent corrections.",
        "H15_release": "https://www.federalreserve.gov/releases/h15/about.htm",
        "H10_release": "https://www.federalreserve.gov/releases/h10/",
        "H10_2006_2009_daily": "https://www.federalreserve.gov/releases/h10/20060522/",
        "calendar": "Daily including weekends, inclusive cutoff, never backward-fill. Each feature is conditional only on observation dates no later than the forecast date minus its stated lag.",
        "transforms": columns,
        "change_units": "Percentage points for rate changes, log USD per EUR for FX (a positive number means dollar depreciation), percentage points for yield curve slope.",
        "source_date_ledger": "aux_asof_origins.csv (columns record last eligible nonmissing observation date for current endpoint; subtract seven calendar days for earlier endpoints).",
        "asof_sha256": hashlib.sha256(fpath.read_bytes()).hexdigest(),
    }
    (directory / "aux_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    if args.refresh:
        for series in SERIES:
            download(args.data_dir, series)
    build(args.data_dir)
