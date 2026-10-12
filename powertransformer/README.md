# powertransformer

A **learned power curve**: a transformer that converts wind to power, trained on CERRA *analysis*
wind against the observed capacity factor, then applied unchanged to any run's *forecast* wind.
It never sees a forecast in training, so it does not correct a model's errors -- it plays the role
of the measured IEC power curve, but per cell, with wind direction and the whole 36 h window as
context. Trained once, no retraining per run. HyghWind version of WindPowerTransformer's
`CERRA_mae_norated` (`CERRATransformerMAENoRated_*`).

| | |
|---|---|
| cells | the 15 Belgian farm cells, found as `build_power.py` found them |
| inputs (8) | ws100, ws10, wdir100_cos/sin, wdir10_cos/sin + capacity, turbinecount (no rated wind speed) |
| target | the cell capacity factor from `cerra_power.zarr`, end-labelled |
| model | `TemporalTransformer`: attention over the 12 leads of one cell's window, 64 dims, 4 heads, 2 layers, ~100k parameters, one model for all cells |
| loss | MAE over finite targets; AdamW 3e-4, batch 64, up to 40 epochs, early stop after 6 |
| splits | train: valid times 2020-01 … 2024-01; val: 2024-02 … 2024-07 (the LAM's own windows) |

## Running (server)

```bash
python powertransformer/build_cerra_cells.py      # -> powertransformer/cerra_cells_BE.nc
python powertransformer/train.py                  # -> powertransformer/checkpoints/cerra_mae_norated.pt
python powertransformer/apply.py RegularWeather   # -> powertransformer/output/RegularWeather-e019.nc
python powertransformer/apply.py /path/to/old/forecasts
```

`apply.py` prints the BE total MAE (% of capacity) over leads +3 … +33 h (the range the old
results were reported on) and +3 … +36 h, with RMSE, bias and the MAE per lead.

## Differences from the WindPowerTransformer version

- The training set is built from HyghWind's own `cerra_power.zarr`: the new farm set and
  **end-labelled** observations (value at t = mean over [t−3 h, t)). It is a retrained model,
  not a copy, so its scores differ somewhat from the old `CERRATransformerMAENoRated_RW20K_2020`.
- No dependence on the WindPowerTransformer repo or on `turbine_specs.csv`: the model code is
  copied unchanged in arithmetic (`model.py`), and the checkpoint carries the standardisation
  statistics and cell geometry.
- An init whose 36 h window crosses the train/val boundary is excluded from both splits.
