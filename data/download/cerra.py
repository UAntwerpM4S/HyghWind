#!/usr/bin/env python3
"""Download CERRA from the Copernicus Climate Data Store as monthly GRIB files.

Writes into `raw_cerra` (paths.yaml):
  cerra_static.grib                      land-sea mask, orography (one time step)
  cerra_pressure_YYYY_MM.grib            z, r, t, u, v on 9 pressure levels
  cerra_single_YYYY_MM.grib              10 m wind speed and direction, t2m, msl, medium cloud cover
  cerra_height_YYYY_MM.grib              wind speed and direction at 50/100/150/200 m

Three-hourly analyses (00, 03, ..., 21 UTC), full CERRA domain: the CDS offers no area
selection for CERRA, so the crop happens in data/zarr/make_cerra_zarr.py. Files that already
exist are skipped, so an interrupted run can simply be restarted.

Needs a CDS account and ~/.cdsapirc (https://cds.climate.copernicus.eu/how-to-api).
    python data/download/cerra.py
"""

import calendar
import sys
import time
from pathlib import Path

import cdsapi

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import paths  # noqa: E402

RAW_DIR = paths.load()["raw_cerra"]

# 2015-01 .. 2025-07: the period the dataset recipes in data/Anemoidatasets/ cover
FIRST, LAST = (2015, 1), (2025, 7)
TIMES = ["00:00", "03:00", "06:00", "09:00", "12:00", "15:00", "18:00", "21:00"]
PRESSURE_LEVELS = ["500", "600", "700", "750", "800", "850", "900", "950", "1000"]
MAX_TRIES = 5


def months():
    y, m = FIRST
    while (y, m) <= LAST:
        yield f"{y:04d}", f"{m:02d}"
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def days_in_month(y, m):
    return [f"{d:02d}" for d in range(1, calendar.monthrange(int(y), int(m))[1] + 1)]


def retrieve(client, dataset, request, target):
    if target.exists() and target.stat().st_size > 0:
        print(f"exists: {target.name}")
        return
    for attempt in range(1, MAX_TRIES + 1):
        try:
            print(f"retrieving {dataset} -> {target.name}")
            client.retrieve(dataset, request, str(target))
            return
        except Exception as e:
            if attempt == MAX_TRIES:
                raise
            wait = min(60 * attempt, 300)
            print(f"CDS error ({e}); retrying in {wait}s [{attempt}/{MAX_TRIES}]")
            time.sleep(wait)


def static_request():
    return {
        "variable": ["land_sea_mask", "orography"],
        "level_type": "surface_or_atmosphere",
        "data_type": "reanalysis",
        "product_type": "analysis",
        "format": "grib",
        "year": "2020", "month": "01", "day": "01", "time": "00:00",
    }


def pressure_request(y, m):
    return {
        "variable": ["geopotential", "relative_humidity", "temperature",
                     "u_component_of_wind", "v_component_of_wind"],
        "pressure_level": PRESSURE_LEVELS,
        "data_type": "reanalysis",
        "product_type": "analysis",
        "format": "grib",
        "year": y, "month": m, "day": days_in_month(y, m), "time": TIMES,
    }


def single_request(y, m):
    return {
        "variable": ["10m_wind_speed", "10m_wind_direction", "2m_temperature",
                     "mean_sea_level_pressure", "medium_cloud_cover"],
        "level_type": "surface_or_atmosphere",
        "data_type": "reanalysis",
        "product_type": "analysis",
        "format": "grib",
        "year": y, "month": m, "day": days_in_month(y, m), "time": TIMES,
    }


def height_request(y, m):
    return {
        "variable": ["wind_speed", "wind_direction"],
        "height_level": ["50_m", "100_m", "150_m", "200_m"],
        "data_type": "reanalysis",
        "product_type": "analysis",
        "format": "grib",
        "year": y, "month": m, "day": days_in_month(y, m), "time": TIMES,
    }


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    retrieve(client, "reanalysis-cerra-single-levels", static_request(), RAW_DIR / "cerra_static.grib")
    for y, m in months():
        retrieve(client, "reanalysis-cerra-pressure-levels", pressure_request(y, m),
                 RAW_DIR / f"cerra_pressure_{y}_{m}.grib")
        retrieve(client, "reanalysis-cerra-single-levels", single_request(y, m),
                 RAW_DIR / f"cerra_single_{y}_{m}.grib")
        retrieve(client, "reanalysis-cerra-height-levels", height_request(y, m),
                 RAW_DIR / f"cerra_height_{y}_{m}.grib")
    print(f"done: {RAW_DIR}")


if __name__ == "__main__":
    main()
