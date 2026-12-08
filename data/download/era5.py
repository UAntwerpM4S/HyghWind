#!/usr/bin/env python3
"""Download ERA5 from the Copernicus Climate Data Store as monthly GRIB files.

Writes into `raw_era5` (paths.yaml):
  era5_static.grib                       land-sea mask, surface geopotential (one time step)
  era5_pressure_YYYY_MM.grib             z, r, q, t, u, v on 9 pressure levels
  era5_single_YYYY_MM.grib               10 m and 100 m wind components, t2m, msl, sp, medium cloud cover

Three-hourly (00, 03, ..., 21 UTC), area 35-70 N, 25 W-25 E; data/zarr/make_era5_zarr.py crops it
further to the boundary region. Files that already exist are skipped, so an interrupted run can
simply be restarted.

Needs a CDS account and ~/.cdsapirc (https://cds.climate.copernicus.eu/how-to-api).
    python data/download/era5.py
"""

import calendar
import sys
import time
from pathlib import Path

import cdsapi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths  # noqa: E402

RAW_DIR = paths.load()["raw_era5"]

# 2015-01 .. 2025-07: the period the dataset recipes in data/Anemoidatasets/ cover
FIRST, LAST = (2015, 1), (2025, 7)
TIMES = ["00:00", "03:00", "06:00", "09:00", "12:00", "15:00", "18:00", "21:00"]
AREA = [70, -25, 35, 25]                       # CDS order: North, West, South, East
PRESSURE_LEVELS = ["500", "600", "700", "750", "800", "850", "900", "950", "1000"]
PRESSURE_VARS = ["geopotential", "relative_humidity", "specific_humidity", "temperature",
                 "u_component_of_wind", "v_component_of_wind"]
SINGLE_VARS = ["10m_u_component_of_wind", "10m_v_component_of_wind", "2m_temperature",
               "mean_sea_level_pressure", "surface_pressure", "medium_cloud_cover",
               "100m_u_component_of_wind", "100m_v_component_of_wind"]
STATIC_VARS = ["land_sea_mask", "geopotential"]
MAX_TRIES = 5


def months():
    y, m = FIRST
    while (y, m) <= LAST:
        yield y, f"{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def days_in_month(y, m):
    return [f"{d:02d}" for d in range(1, calendar.monthrange(y, int(m))[1] + 1)]


def retrieve(client, dataset, request, target):
    if target.exists() and target.stat().st_size > 0:
        print(f"exists: {target.name}")
        return
    for attempt in range(1, MAX_TRIES + 1):
        try:
            print(f"retrieving {dataset} -> {target.name}")
            client.retrieve(dataset, request, str(target))
            if not (target.exists() and target.stat().st_size > 0):
                raise RuntimeError(f"download did not create a non-empty file: {target}")
            return
        except Exception as e:
            if attempt == MAX_TRIES:
                raise
            wait = min(60 * attempt, 300)
            print(f"CDS error ({e}); retrying in {wait}s [{attempt}/{MAX_TRIES}]")
            time.sleep(wait)


def request(variables, y, m, days, times, **extra):
    return {
        "product_type": ["reanalysis"],
        "variable": variables,
        "year": [str(y)], "month": [m], "day": days, "time": times,
        "data_format": "grib",
        "download_format": "unarchived",
        "area": AREA,
        **extra,
    }


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    retrieve(client, "reanalysis-era5-single-levels",
             request(STATIC_VARS, 2018, "01", ["01"], ["00:00"]), RAW_DIR / "era5_static.grib")
    for y, m in months():
        days = days_in_month(y, m)
        retrieve(client, "reanalysis-era5-pressure-levels",
                 request(PRESSURE_VARS, y, m, days, TIMES, pressure_level=PRESSURE_LEVELS),
                 RAW_DIR / f"era5_pressure_{y}_{m}.grib")
        retrieve(client, "reanalysis-era5-single-levels",
                 request(SINGLE_VARS, y, m, days, TIMES),
                 RAW_DIR / f"era5_single_{y}_{m}.grib")
    print(f"done: {RAW_DIR}")


if __name__ == "__main__":
    main()
