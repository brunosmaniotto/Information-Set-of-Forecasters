"""Download real-time vintages (ALFRED) and unrevised daily series (FRED).

    python -m Code.Recursive_Evaluation.fetch_alfred

The API key is read from the environment variable FRED_API_KEY (or KEY) and
is never written to disk or printed. Files go to Input/Data/raw/monthly/alfred
(one row per observation and vintage period: date, realtime_start,
realtime_end, value), Input/Data/raw/monthly/fred_daily and
Input/Data/raw/monthly/fred_monthly (date, value).
"""

import argparse
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

VINTAGED = {
    "CPIUFDSL": "CPI food",
    "CUSR0000SAF11": "CPI food at home",
    "CPIENGSL": "CPI energy",
    "PCEPI": "PCE price index",
    "PCEPILFE": "PCE price index excluding food and energy",
    "AHETPI": "Average hourly earnings, production workers",
    "UNRATE": "Unemployment rate",
    "RSAFS": "Retail and food services sales",
}
DAILY = {
    "T5YIE": "5-year breakeven inflation",
    "T10YIE": "10-year breakeven inflation",
    "T5YIFR": "5-year, 5-year forward breakeven",
    "VIXCLS": "VIX",
    "NASDAQCOM": "Nasdaq composite",
    "DTWEXBGS": "Broad dollar index (2006 on)",
    "DTWEXB": "Broad dollar index (to 2019)",
    "BAA10Y": "Baa spread over 10-year Treasury",
}
MONTHLY = {
    "GS10": "10-year Treasury yield, monthly average (from 1953)",
    "TB3MS": "3-month Treasury bill, monthly average (from 1934)",
    "WTISPLC": "Spot price of West Texas crude oil, monthly (from 1946)",
}
API = "https://api.stlouisfed.org/fred/series/observations"


def _key() -> str:
    key = os.environ.get("FRED_API_KEY") or os.environ.get("KEY") or ""
    key = key.split("=")[-1].strip()
    if not key:
        raise SystemExit("Set FRED_API_KEY (or KEY) in the environment.")
    return key


def _get(params: dict, key: str) -> dict:
    query = urllib.parse.urlencode({**params, "api_key": key, "file_type": "json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"{API}?{query}", timeout=120) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(f"{params.get('series_id')}: HTTP {exc.code}") from None
        except urllib.error.URLError as exc:
            if attempt < 3:
                time.sleep(2 ** (attempt + 1))
                continue
            raise RuntimeError(f"{params.get('series_id')}: {type(exc.reason).__name__}") from None


def _observations(series: str, key: str, all_vintages: bool) -> pd.DataFrame:
    params = {"series_id": series, "limit": 100000}
    if all_vintages:
        params.update(realtime_start="1776-07-04", realtime_end="9999-12-31")
    rows, offset = [], 0
    while True:
        page = _get({**params, "offset": offset}, key)
        rows += page["observations"]
        offset += len(page["observations"])
        if offset >= page["count"] or not page["observations"]:
            break
    frame = pd.DataFrame(rows)
    frame["value"] = pd.to_numeric(frame["value"], errors="coerce")
    return frame.dropna(subset=["value"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="Input/Data")
    ap.add_argument("--only", nargs="*", help="series to download (default: all)")
    args = ap.parse_args()
    key = _key()
    base = Path(args.data_dir) / "raw" / "monthly"
    (base / "alfred").mkdir(parents=True, exist_ok=True)
    (base / "fred_daily").mkdir(parents=True, exist_ok=True)
    for series in VINTAGED:
        if args.only and series not in args.only:
            continue
        frame = _observations(series, key, True)[["date", "realtime_start", "realtime_end", "value"]]
        frame.to_csv(base / "alfred" / f"{series}.csv", index=False)
        print(f"{series:14s} {len(frame):7d} rows, vintages from {frame.realtime_start.min()}, "
              f"data {frame.date.min()} to {frame.date.max()}")
    wanted = set(args.only or [])
    (base / "fred_monthly").mkdir(parents=True, exist_ok=True)
    for series in MONTHLY:
        if wanted and series not in wanted:
            continue
        frame = _observations(series, key, False)[["date", "value"]]
        frame.to_csv(base / "fred_monthly" / f"{series}.csv", index=False)
        print(f"{series:14s} {len(frame):7d} months, {frame.date.min()} to {frame.date.max()}")
    for series in DAILY:
        if wanted and series not in wanted:
            continue
        frame = _observations(series, key, False)[["date", "value"]]
        frame.to_csv(base / "fred_daily" / f"{series}.csv", index=False)
        print(f"{series:14s} {len(frame):7d} days, {frame.date.min()} to {frame.date.max()}")


if __name__ == "__main__":
    main()
