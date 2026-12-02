# Twelve additional daily futures price histories

The source is Tommaso Zeri’s public archive of Yahoo Finance commodity futures histories. We include all members of the archive’s 15-futures universe other than the three markets already used for model development (copper, WTI and gold). This produces four additional energy markets, one precious metal, three grain and oilseed markets, three softs and one livestock market. Selection is conditional on the archive’s existing coverage. The source excluded three other metals after checking their OHLC quality. These twelve histories supply new securities but overlap calendar periods and some common economic exposures with the development data.

Each file in `raw/` is an unmodified upstream CSV, pinned to repository commit `1244cfde0d2b18ece8f7e7b8f08cb38508668b29` of October 29, 2026. For each raw file `manifest.json` records the upstream path and URL, Git blob SHA-1, SHA-256, Yahoo symbol, quote unit, start and end dates, and row counts. The upstream acquisition script used `yfinance` with `auto_adjust=False`. We use the native-unit `Close` column. These published futures series do not identify the deliverable contract on individual dates; a quoted price change can span a contract roll. Yahoo and exchange conventions apply. The archived files represent this historical data vintage.

The `prices.csv` table is indexed by the union of dates, with missing quotes left empty. Use a market’s own observed weekdays when counting its forecast horizons. No weekend rows, missing recorded closes, duplicate dates or nonmonotonic dates were present in these twelve frozen input files. They contain 59,601 closes through October 23, 2026, including 57,153 through December 31, 2025. Brent starts on July 30, 2007, and all other series start on January 2 or 3, 2007. Date availability does not imply those dates are used as test origins.

Rebuild the table offline with the pinned study environment:

```sh
python build_panel.py
```

Pass `--fetch` to download the same raw files by immutable commit URL. The loader compares both upstream Git hashes and SHA-256 digests, rebuilds the aligned table, and checks its SHA-256. The native contract units are descriptive; percentage reductions in forecast error are invariant to a common unit conversion within a market.

Upstream data documentation and acquisition code:

- https://github.com/tommasozeri/Time-Series-Foundation-Models-for-Commodity-Futures/blob/1244cfde0d2b18ece8f7e7b8f08cb38508668b29/README.md
- https://github.com/tommasozeri/Time-Series-Foundation-Models-for-Commodity-Futures/blob/1244cfde0d2b18ece8f7e7b8f08cb38508668b29/pilota/pilota.py
