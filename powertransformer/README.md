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
python powertransformer/train.py                  # -> powertransformer/checkpoints/base.pt
python powertransformer/train.py narrow           # -> powertransformer/checkpoints/narrow.pt, the paper's model
python powertransformer/apply.py RegularWeather narrow   # TF-RW -> powertransformer/output/RegularWeather-e019-narrow.nc
python powertransformer/apply.py HyghWind narrow         # TF-HW -> powertransformer/output/HyghWind-e019-narrow.nc
```

The paper's Transformer is `narrow` (32 channels); `verification/power.py` reads its two outputs.

## Ablation

`train.py <variant>` / `apply.py <forecasts> <variant>`, with the variants in `train.py`:

| variant | change from base | parameters |
|---|---|---|
| `base` | 64 channels, 4 heads, 2 blocks | ~100k |
| `narrow` | 32 channels | ~26k |
| `wide` | 128 channels | ~400k |
| `deep` | 4 blocks | ~200k |
| `seed1` | base on seed 1 | ~100k |
| `narrow16` | 16 channels | ~7k |
| `narrow8` | 8 channels, 2 heads | ~2k |
| `narrow_seed1` | narrow on seed 1 | ~26k |

`seed1` is the yardstick: a variant that differs from `base` by less than `seed1` does is noise.

**Keeping only the winner.** `VARIANTS` in `train.py` is the only list; `power.py` scores the one named in its
`POWERTRANSFORMER` setting (narrow). To
keep one model: put the winner's settings in `BASE`, delete the other rows of `VARIANTS`, and
clear the gitignored files (`rm powertransformer/checkpoints/* powertransformer/output/*`), then
`train.py` + `apply.py` once more. Retraining takes minutes and leaves `base.pt` matching the code.

```bash
for v in narrow16 narrow8 narrow_seed1; do python powertransformer/train.py $v && python powertransformer/apply.py RegularWeather $v; done
python verification/power.py          # the variant in POWERTRANSFORMER, with the other methods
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

## Trained on forecasts: `fctier.py`

The control of the paper's Section 4.1: the same narrow model trained on RegularWeather's
out-of-sample *forecast* wind of the test year (split by init into train / val / test), and, with
`cerra`, on CERRA wind at exactly the same valid times. It scores the BE total against every method
in `verification/data/power_BE_cases.csv`, so run `verification/power.py` first.

```bash
python powertransformer/fctier.py              # forecast-trained
python powertransformer/fctier.py cerra        # the same splits on CERRA wind
```
