# training

One pre-training, two fine-tunes from it. Every stage is one frozen config; `train.py` fills in
its paths and launches it.

| run | stage | from | steps | rollout | loss | output |
|---|---|---|---|---|---|---|
| `RegularWeather` | `pretrain` | scratch | 150 000 | 1 | MSE weather | `RegularWeather/pretrain/` |
| `RegularWeather` | `finetune` | RegularWeather pretrain | 20 000 | 1 → 12 | MSE weather | `RegularWeather/finetune/` |
| `Wx25CF300NoForcing` | `finetune` | RegularWeather pretrain | 20 000 | 1 → 12 | Huber weather ×0.25 + MAE capacityfactor **300** | `Wx25CF300NoForcing/finetune/` |

All read `data/Anemoidatasets/{cerra,era5}_power.zarr` and `graphs/HyghWindgraph.pt`.
RegularWeather drops the five power variables in its dataset config; Wx25CF300NoForcing keeps
`capacityfactor` as an output and drops the rest, so neither model sees the wind-farm properties
(capacity, turbine count, turbine mask) as inputs.

## Running (server, 2 GPUs per stage)

```bash
cd /mnt/weatherloss/HyghWind
setsid nohup python training/train.py RegularWeather pretrain > /dev/null 2>&1 < /dev/null &
sleep 120 && pgrep -af anemoi-training | wc -l      # expect 2, one per GPU
```

Check in the first minutes that a pre-training epoch is ~13 000 steps (`limit_batches: null`,
full dataset). If it reports 1000, the limit did not pass through and the run stops in the wrong
place.

When pre-training ends, start both fine-tunes from its final checkpoint:

```bash
PRE=training/RegularWeather/pretrain/checkpoint/<run_id>/<step_150000 checkpoint>
setsid nohup python training/train.py RegularWeather finetune --warm-start $PRE > /dev/null 2>&1 < /dev/null &
setsid nohup python training/train.py Wx25CF300NoForcing finetune --warm-start $PRE > /dev/null 2>&1 < /dev/null &
```

The fine-tunes load weights only, so their step counter, optimiser and LR schedule start fresh:
warmup 1000, cosine over the full 20 000 steps to 3e-7. Background runs do not write the progress
bar; follow `<run>/finetune/logs/mlflow/*/*/metrics/*loss_step` instead.

## What train.py sets

- `PYTHONPATH` gets `training/`: the configs name `cf_head`, `combined_loss` and `masked_forecaster`.
- `ANEMOI_BASE_SEED=1` (anemoi asserts without it) and `MLFLOW_ALLOW_FILE_STORE=true` (mlflow
  refuses a new file store otherwise).
- The resolved config is written to `<run>/<stage>/logs/config.yaml` before launch.

## Custom code

All used by Wx25CF300NoForcing only; RegularWeather has no missing values and uses the stock
`GraphForecaster`.

| module | does |
|---|---|
| `cf_head.py` | the `capacityfactor` head: the shared extractor writes only the weather channels (so the weather-only pretrain loads 1:1), capacityfactor = a linear row + a private MLP |
| `masked_forecaster.py` | `PerStepMaskForecaster` masks each rollout step's loss by its own target's missing values (stock anemoi uses input row 0 for every step); `NewOutputPerStepMaskForecaster` also accepts a checkpoint that lacks `capacityfactor`, refusing any variable that moved |
| `combined_loss.py` | lets the per-batch NaN mask update a combined (Huber weather + MAE power) loss |

`tests/test_masked_forecaster.py` and `tests/test_weather_extractor_head.py` check them. The warm
start also needs `transfer_learning: true`: only the normaliser buffers (63 → 64 variables) are
skipped, every network weight loads.

`config_validation: false` is required in every config: validation would reject the custom
decoder, strip `cf_index`/`cf_hidden`, and silently drop `training.optimizer.betas`.

## The two fine-tunes

Both start from the same pre-training, train on 2020-01 → 2024-01, validate on 2024-02 → 2024-07
and test on 2024-08 → 2025-07. They differ in the power output and in the loss (Huber with ×0.25
weather weights vs MSE), so weather differences between them bound what the power objective
costs from above.

## Reading the validation curves

Both log the same metrics, MSE and MAE per variable, so their curves can be laid side by side. They are monitoring only: no gradient, no checkpoint selection.

The metric is a node-weighted SUM over the grid with weights normalised over all ~77k nodes, and
cells without a target drop out without renormalising. For the weather that costs a constant
factor; for `capacityfactor`, which has a target at only ~0.2% of the nodes, the number is
scaled down by that share. Read its trend, not its value. Power is scored in `verification/`.
