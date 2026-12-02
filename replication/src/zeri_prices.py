"""Reconstruct the frozen 2007–2025 Yahoo Finance futures panel from public GitHub blobs.

Use --fetch if the five archived CSVs are not available. The as-downloaded OHLC
CSV bytes use CRLF; their Git blob identifiers cover all headers, rows and line ends.
Weekly/monthly targets should use each asset's own observed sessions. No market is
forward-filled and negative WTI is deliberately retained.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import urllib.request

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
REPO = 'tommasozeri/Time-Series-Foundation-Models-for-Commodity-Futures'
BLOBS = {
    'WTI': ('wti', 'CL=F', '6def5e20ffe002de789dad56faa8f6c8b814c119'),
    'Rame': ('copper', 'HG=F', 'e64b11283d7b5daa4e3e4ef9885cbd8a7ca9990c'),
    'Oro': ('gold', 'GC=F', '50650f8b1ff13d24bedc1dd7424d754940b292a2'),
    'OVX': ('oil_volatility', '^OVX', 'faeccdc7c820679cfd3f224146e39c4cc8c66c19'),
    'GVZ': ('gold_volatility', '^GVZ', '5d695780638fc392bd1751fbfff76f4289f4c985')
}

def git_sha(b):
    return hashlib.sha1(b'blob ' + str(len(b)).encode() + b'\x00' + b).hexdigest()

def build(fetch=False):
    prices = {}
    drivers = {}
    records = []
    for filename, (asset, ticker, sha) in BLOBS.items():
        file = DATA / f'zeri_{filename}.csv'
        url = f'https://api.github.com/repos/{REPO}/git/blobs/{sha}'
        if fetch or not file.exists():
            with urllib.request.urlopen(url, timeout=60) as response:
                raw = base64.b64decode(json.load(response)['content'])
            file.write_bytes(raw)
        raw = file.read_bytes()
        if git_sha(raw) != sha:
            # Preserve recovery from archive tools that normalize CRLF on copy.
            candidate = raw.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
            if git_sha(candidate) != sha:
                raise ValueError(f'Git blob verification failed for {filename}: {git_sha(raw)}')
            file.write_bytes(candidate)
            raw = candidate
        d = pd.read_csv(file,parse_dates=['data']).rename(columns={'data':'date'}).sort_values('date')
        if d.date.duplicated().any() or d.Close.isna().any():
            raise ValueError(f'Duplicate dates or missing recorded prices for {filename}')
        # Discard any vendor weekend sessions: day horizons count weekday price observations.
        weekend = d.date.dt.weekday.gt(4)
        d = d.loc[~weekend].set_index('date')
        if filename in ('WTI','Rame','Oro'):
            prices[asset]=d.Close
        else:
            drivers[asset]=d.Close
        records.append(dict(asset=asset, symbol=ticker, source=url,
            page=f'https://github.com/{REPO}/blob/main/pilota/dati/{filename}.csv',
            git_blob_sha1=sha,sha256=hashlib.sha256(raw).hexdigest(),raw_rows=len(d)+int(weekend.sum()),
            discarded_weekend_rows=int(weekend.sum()), eligible_2007_2025_rows=int((d.index<'2026-01-01').sum()),
            first=str(d.index.min().date()),last=str(d.index.max().date()),
            negative_prices=int(d.Close.lt(0).sum())))
    wide = pd.DataFrame(prices)[['copper','wti','gold']].sort_index()
    wide.loc[:'2025-12-31'].to_csv(DATA/'prices.csv')
    wide.to_csv(DATA/'prices_to_2026_10.csv')
    pd.DataFrame(drivers).sort_index().to_csv(DATA/'external_volatility.csv')
    (DATA/'prices_manifest.json').write_text(json.dumps({
        'upstream_source':'Yahoo Finance vendor continuous futures closing prices archived by Tommaso Zeri',
        'final_irregularity':'Excluded weekend session rows; asset-specific weekday-session time, no fill, inclusive cutoffs.',
        'contract_convention':'Vendor front-month proxy; no daily contract identifier or roll adjustment in this source. Can include roll transitions.',
        'instruments':records}, indent=2)+'\n')
    print(wide.loc[:'2025-12-31'].count().to_dict(), wide.min().to_dict())
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--fetch',action='store_true')
    build(parser.parse_args().fetch)
