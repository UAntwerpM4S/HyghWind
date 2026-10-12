# HyghWind

**Hy**brid **Gra**p**H** based **Wind** power forecasting.

A machine-learning limited-area weather model that predicts wind power as a trained output channel
alongside the atmospheric state, rather than converting a weather forecast into power afterwards.
The target is the Belgian Offshore Zone; farms in the United Kingdom supply auxiliary training
signal.

This repository builds three things from raw data: the gridded power target, the model, and the
verification. It trains two lineages — the hybrid power model and a weather-only control that is
identical in every other respect.

---

## The pipeline

```
  CERRA                      ERA5                      POWER
  ─────                      ────                      ─────                   in data/power/
  download/cerra.py          download/era5.py          ENTSO-E per unit        (Belgium)
        │ raw GRIB                 │ raw GRIB          Dryad doi:…w6m905qzk    (UK)
        ▼                          ▼                         │
  zarr/make_cerra_zarr.py    zarr/make_era5_zarr.py    aggregate_power.py
        │                          │                   3-hourly means, availability mask
        ▼                          ▼                         │
  cerra_weather.yaml         era5_weather.yaml               │
        │ anemoi-datasets create   │                   extract_turbines.py  ◄── OSM
        ▼                          ▼                   farm_metadata.py
    cerra_weather.zarr      era5_weather.zarr          build_power_obs.py
        │        ╲                ╱   │                      │ power_obs.csv
        │         ╲              ╱    │                      ▼
        │          ▼            ▼     │               build_power.py
        │        (grids are needed to place power)            │
        │                 ╲           │                      ▼
        │                  ╲          │            power_{cerra,era5}_src.zarr
        │                   ╲         │                      │
        │                    ╲        └──────► poweronly_*.yaml
        │                     ╲                               │
        └──────────────────► {cerra,era5}_power.yaml ◄─────────┘
                                      ▼
                  cerra_power.zarr + era5_power.zarr       ← training reads these
                                      │
                            graphs/graph.yaml ──► HyghWindgraph.pt
                                      │
        training/train.py {Wx25CF300,RegularWeather} {pretrain,finetune}
                                      │
        inference/forecast.py <checkpoint> {validation,test} ──► forecast_*.nc
                                      │
         verification/validate.py <runs>  ──► chosen epoch ──► test forecasts
```

Stages run in that order. The dataset recipes live in `data/Anemoidatasets/`. `download/` and
`zarr/` are only needed to build the weather datasets from scratch; see **Reusing existing weather
data** below.

---

## Quick start

```bash
mamba env create -p /path/to/env -f environment/anemoi_old.yml   # see environment/README.md
$EDITOR paths.yaml                                               # point at your data
```

Then follow the stage READMEs in pipeline order.

---

## Data sources

| what | source | licence |
|---|---|---|
| Inner-domain weather | CERRA, Copernicus CDS | Copernicus licence |
| Boundary weather | ERA5, Copernicus CDS | Copernicus licence |
| Belgian power | ENTSO-E Transparency Platform, `psr_type=B18` | ENTSO-E terms; needs a free security token |
| UK power | Nøst (2025), Dryad [doi:10.5061/dryad.w6m905qzk](https://doi.org/10.5061/dryad.w6m905qzk) | CC0 |
| UK turbine positions | OpenStreetMap, via Overpass | ODbL |
| Belgian turbine positions | supplied by a colleague, in `data/power/boz_coordinates/` | — |

The UK power data originates from Elexon BMRS *Actual Generation Output Per Generation Unit (B1610)*.
Its licence requires the attribution: **Contains BMRS data © Elexon Limited copyright and database
right.**

Credentials (`token.txt`, CDS keys) are never committed.

---

## Reusing existing weather data

The CERRA and ERA5 anemoi datasets are expensive to rebuild and are reused rather than regenerated.
`paths.yaml` keys `cerra_weather` and `era5_weather` point at them, and `download/` and
`zarr/` do not run.

Those datasets were produced by an **earlier revision** of `data/Anemoidatasets/cerra_weather.yaml`
and `era5_weather.yaml` and therefore contain four additional variables — `power`, `capacity`,
`turbinecount`, `turbinemask` — built from superseded farm metadata. The join discards them and the
model never sees them. **Do not read `power` from those files.** The recipes in `data/Anemoidatasets/` are the
corrected versions and are what a from-scratch rebuild should use.

---

## Conventions

**Power is labelled by the end of its averaging window.** The value at `t` is the mean power over
`[t-3h, t)`. Model valid time therefore equals observation label, and the stock anemoi forecaster is
correct — there is no window offset anywhere in training or scoring.

**`paths.yaml` holds only inputs that live outside the repo.** Every script writes beside itself,
so there is nothing to configure for outputs. Override an input per machine with a gitignored
`paths.local.yaml`.

**Generated CSVs are not tracked.** `farms.csv`, `turbines.csv`, `power_obs.csv` and the UK turbine
coordinates are build artifacts. The two CSV inputs that nothing generates — `data/power/turbine_specs.csv`
and `data/power/boz_coordinates/` — are tracked explicitly.

---

## Status

Under construction. Built so far: `environment/`, `data/power/`, `data/Anemoidatasets/`, `graphs/`,
`training/`, `inference/`, `verification/` (validate, scorecard), `powertransformer/`, `tests/`.
Still to come: test-year power verification.
