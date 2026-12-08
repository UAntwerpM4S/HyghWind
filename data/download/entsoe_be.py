#!/usr/bin/env python3
"""Download Belgian offshore wind generation per production unit from ENTSO-E.

ENTSO-E Transparency Platform, "Actual Generation per Generation Unit", bidding zone BE,
production type B18 (wind offshore). The hourly values are averaged to 3-hourly means labelled
by the START of each window; data/power/aggregate_power.py shifts them to the end label used
everywhere else in this repo.

Writes data/power/observations/be/BE_offshore_per_unit_3H_meanMW_<first>_to_<last>.csv, the
file aggregate_power.py reads, plus the hourly values beside it for reference.

Needs a free ENTSO-E security token (https://transparency.entsoe.eu, "Web API Security Token")
in token.txt at the repo root (gitignored), and `pip install entsoe-py`.
    python data/download/entsoe_be.py
"""

import time
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import InvalidPSRTypeError, NoMatchingDataError

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "power" / "observations" / "be"
TOKEN = ROOT / "token.txt"

ZONE = "BE"
PSR_TYPE = "B18"                    # wind offshore
FIRST, LAST = "2020-01", "2025-07"  # the training (from 2020) to test (to 2025-07) period


def filter_psr(df):
    """Keep only the PSR_TYPE columns when the zone rejects psrType in the request."""
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    names = df.columns.names
    lvl = names.index("psr_type") if "psr_type" in names else names.index("psr") if "psr" in names else 1
    mask = df.columns.get_level_values(lvl) == PSR_TYPE
    return df.loc[:, mask] if mask.any() else df


def query_month(client, start, end):
    try:
        return client.query_generation_per_plant(ZONE, start=start, end=end, psr_type=PSR_TYPE)
    except InvalidPSRTypeError:
        return filter_psr(client.query_generation_per_plant(ZONE, start=start, end=end))


def main():
    client = EntsoePandasClient(api_key=TOKEN.read_text().strip())
    starts = pd.date_range(pd.Timestamp(f"{FIRST}-01", tz="UTC"), pd.Timestamp(f"{LAST}-01", tz="UTC"),
                           freq="MS")
    frames = []
    for s in starts:
        e = s + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23)
        for attempt in (1, 2):
            try:
                df = query_month(client, s, e)
                break
            except NoMatchingDataError:
                print(f"no data for {s:%Y-%m}, skipping")
                df = None
                break
            except Exception as exc:
                if attempt == 2:
                    raise
                print(f"error for {s:%Y-%m} ({exc}); retrying in 10 s")
                time.sleep(10)
        if df is None:
            continue
        df.index = df.index.tz_convert("UTC")
        df.index.name = "time"
        df = df.droplevel([1, 2], axis=1)        # keep the unit name, drop unit EIC and PSR type
        frames.append(df)
        print(f"{s:%Y-%m}: {df.shape[1]} units")

    hourly = pd.concat(frames).sort_index()
    hourly = hourly[~hourly.index.duplicated(keep="first")]
    three_hourly = hourly.resample("3h").mean()  # label = window start

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{FIRST.replace('-', '')}_to_{LAST.replace('-', '')}"
    hourly.to_csv(OUT_DIR / f"BE_offshore_per_unit_hourly_{tag}.csv")
    out = OUT_DIR / f"BE_offshore_per_unit_3H_meanMW_{tag}.csv"
    three_hourly.to_csv(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
