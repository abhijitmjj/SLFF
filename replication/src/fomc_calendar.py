"""Build scheduled-statement dates from the frozen Federal Reserve calendar extract.

Run from anywhere: python src/fomc_calendar.py
Optional --verify-url checks the existence and printed release date of every regular
statement against its corresponding Fed press release. The calendar link on each
row documents the decision to retain the meeting as regularly scheduled.
"""
import argparse
import calendar
import collections
import csv
import datetime as dt
import html
from pathlib import Path
import re
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
MONTH = {s[:3].lower(): i for i, s in enumerate(calendar.month_name) if i}


def closing_date(year, interval):
    months = re.findall(r"[A-Za-z]+", interval)
    days = re.findall(r"\d+", interval)
    return dt.date(int(year), MONTH[months[-1][:3].lower()], int(days[-1]))


def verify_release(day):
    # Current and historical U.S. policy statements use dated monetary press URLs.
    # Check alternative letters on rare dates with multiple monetary releases.
    for suffix in "abcd":
        url = ("https://www.federalreserve.gov/newsevents/pressreleases/monetary"
               + day.strftime("%Y%m%d") + suffix + ".htm")
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                raw = response.read().decode("utf8", errors="replace")
        except OSError:
            continue
        page = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", " ", raw)))
        release_date = day.strftime("%B %d, %Y").replace(" 0", " ")
        if re.search(r"(?:FOMC statement|Federal Open Market Committee (?:decided|reaffirmed|seeks)|The Federal Open Market Committee)", page, re.I) and release_date in page.replace(" 0", " "):
            return url
    raise RuntimeError(f"Could not verify the scheduled statement on {day}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-url", action="store_true")
    options = parser.parse_args()
    datadir = ROOT / "data"
    entries = []
    with (datadir / "fomc_calendar_extract.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            day = closing_date(row["year"], row["meeting_dates"])
            entries.append((day, "Scheduled FOMC policy statement", row["source"]))
            if options.verify_url:
                print(day, verify_release(day))
    entries.sort()
    if not all(current[0] < later[0] for current, later in zip(entries, entries[1:])):
        raise ValueError("Duplicate meeting dates")
    counts = collections.Counter(d.year for d, _, _ in entries)
    if counts != {year: 7 if year == 2020 else 8 for year in range(2007, 2026)}:
        raise ValueError(f"Incomplete meeting coverage: {counts}")
    with (datadir / "holdout_events.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["date", "event", "source"])
        writer.writerows(entries)
    with (datadir / "fomc_counts.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["year", "scheduled_statements"])
        writer.writerows(sorted(counts.items()))
    print(f"{len(entries)} scheduled decisions, {entries[0][0]} through {entries[-1][0]}")


if __name__ == "__main__":
    main()
