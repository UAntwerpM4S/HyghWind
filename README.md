# HyghWind

**Hy**brid **Gra**p**H** based **Wind** power forecasting.

A machine-learning limited-area weather model that predicts wind power as a trained output channel
alongside the atmospheric state, rather than converting a weather forecast into power afterwards.
The target is the Belgian Offshore Zone; farms in the United Kingdom supply auxiliary training
signal.

This repository builds three things from raw data: the gridded power target, the model, and the
verification. From one weather pre-training it fine-tunes RegularWeather (weather only), HyghWind
(weather and wind power, the capacity factor read out by the stock decoder like any other variable)
and HyghWindControl (HyghWind with the power weight set to 0).

---

## The pipeline

```
  CERRA                      ERA5                      POWER
  ─────                      ────                      ─────                   in data/power/
  download/cerra.py          download/era5.py          download/entsoe_be.py   (Belgium)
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
        training/train.py RegularWeather {pretrain,finetune}
        training/add_output_row.py + train.py {HyghWind,HyghWindControl} finetune
                                      │
        inference/forecast.py <final-epoch checkpoint> test ──► forecast_*.nc
                                      │
        powertransformer/  (TF-RW, TF-HW)      verification/  ──► the paper's tables and figures
```

Stages run in that order. The data steps (`download/`, `zarr/`, `power/` and the dataset recipes in
`Anemoidatasets/`) all live in `data/`. `data/download/` and `data/zarr/` are only needed to build the weather datasets from scratch; see **Reusing existing weather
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


The UK power data originates from Elexon BMRS *Actual Generation Output Per Generation Unit (B1610)*.
Its licence requires the attribution: **Contains BMRS data © Elexon Limited copyright and database
right.**

Credentials (`token.txt`, CDS keys) are never committed.

---

## Licence

The code in this repository is released under the MIT licence, see `LICENSE`.

The OpenStreetMap exports in `data/power/osm/` are not covered by it: they remain under the Open
Database License (ODbL), © OpenStreetMap contributors. The datasets listed above keep their own
licences and are not redistributed here.

---

## Reusing existing weather data

The CERRA and ERA5 anemoi datasets are expensive to rebuild and are reused rather than regenerated.
`paths.yaml` keys `cerra_weather` and `era5_weather` point at them, and `data/download/` and
`data/zarr/` do not run.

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

## Layout

| folder | |
|---|---|
| `environment/` | the conda environment the models were trained in |
| `data/download/` | CERRA and ERA5 from the Copernicus CDS, Belgian power from ENTSO-E |
| `data/zarr/` | the CERRA and ERA5 GRIB files as one zarr each, input to the weather recipes |
| `data/power/` | the power observations, turbine positions and farm metadata (Appendix A) |
| `data/Anemoidatasets/` | the anemoi dataset recipes |
| `graphs/` | the encoder–processor–decoder graph (Fig. 4) |
| `training/` | the configs and the few custom training modules |
| `inference/` | test-year forecasts |
| `powertransformer/` | the wind-to-power Transformer benchmark |
| `verification/` | every score and figure of the paper |
| `tests/` | checks of the custom training code and of the power time alignment |
