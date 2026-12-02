# training

One pre-training (BaseWeather) and three fine-tunes from it. Every stage is one frozen config;
`train.py` fills in its paths and launches it.

| run | stage | from | steps | rollout | loss | output |
|---|---|---|---|---|---|---|
| `RegularWeather` | `pretrain` | scratch | 150 000 | 1 | MSE weather | `RegularWeather/pretrain/` |
| `RegularWeather` | `finetune` | the pretrain | 20 000 | 1 → 12 | MSE weather | `RegularWeather/finetune/` |
| `HyghWind` | `finetune` | the pretrain + capacity-factor row | 20 000 | 1 → 12 | Huber weather ×0.25 + MAE capacity factor **300** | `HyghWind/finetune/` |
| `HyghWindControl` | `finetune` | the pretrain + capacity-factor row | 20 000 | 1 → 12 | as HyghWind, capacity factor weight **0** | `HyghWindControl/finetune/` |

All read `data/Anemoidatasets/{cerra,era5}_power.zarr` and `graphs/HyghWindgraph.pt`.
RegularWeather drops the five power variables in its dataset config; HyghWind keeps
`capacityfactor` as a diagnostic output and drops the rest, so no model sees the wind-farm
properties (capacity, turbine count, turbine mask) as inputs.

HyghWind uses anemoi's stock model: the capacity factor is one more row of the decoder's linear
output layer, read out like every weather variable and bounded to [0, 1] by a hard-tanh.
HyghWindControl is the same configuration with the capacity factor's loss weight set to 0, so its
weather differs from HyghWind's only through the power objective.

## Running (server, 2 GPUs per stage)

```bash
cd /mnt/weatherloss/HyghWind
setsid nohup python training/train.py RegularWeather pretrain > /dev/null 2>&1 < /dev/null &
sleep 120 && pgrep -af anemoi-training | wc -l      # expect 2, one per GPU; 10 once the data workers start (2 + 2 per GPU)
```

Check in the first minutes that a pre-training epoch is ~13 000 steps (`limit_batches: null`,
full dataset). If it reports 1000, the limit did not pass through and the run stops in the wrong
place.

When pre-training ends, start RegularWeather's fine-tune from its final checkpoint:

```bash
PRE=training/RegularWeather/pretrain/checkpoint/<run_id>/<step_150000 checkpoint>
setsid nohup python training/train.py RegularWeather finetune --warm-start $PRE > /dev/null 2>&1 < /dev/null &
```

HyghWind and its control need the pretrain with a capacity-factor row added to the output layer
(`add_output_row.py`, once): anemoi's warm start skips every tensor whose shape changed, and would
otherwise re-initialise the pretrained weather rows too.

```bash
python training/add_output_row.py $PRE                         # writes ${PRE%.ckpt}+capacityfactor.ckpt
setsid nohup python training/train.py HyghWind finetune --warm-start ${PRE%.ckpt}+capacityfactor.ckpt > /dev/null 2>&1 < /dev/null &
```

`HyghWindControl` starts the same way. The two share both GPUs, so run them one after the other.

The fine-tunes load weights only, so their step counter, optimiser and LR schedule start fresh:
warmup 1000, cosine over the full 20 000 steps to 3e-7. Background runs do not write the progress
bar; follow `<run>/finetune/logs/mlflow/*/*/metrics/*loss_step` instead.

### Checkpoints in use

Under `/mnt/weatherloss/HyghWind/training/`. The fine-tunes are scored at their final epoch, e019
(step 20 000), never the best on validation.

| run | checkpoint directory | file |
|---|---|---|
| pre-training | `RegularWeather/pretrain/checkpoint/8af4dbca49b842cca0301351bf885d03/` | `anemoi-by_epoch-epoch_011-step_150000.ckpt`, `anemoi-by_time-epoch_011-step_150000.ckpt` |
| `RegularWeather` | `RegularWeather/finetune/checkpoint/1ce20d3a50b94146834fff1b5a9565eb/` | `inference-anemoi-by_epoch-epoch_019-step_020000.ckpt` |
| `HyghWind` | `HyghWind/finetune/checkpoint/<run_id>/` | `inference-anemoi-by_epoch-epoch_019-step_020000.ckpt` |
| `HyghWindControl` | `HyghWindControl/finetune/checkpoint/<run_id>/` | `inference-anemoi-by_epoch-epoch_019-step_020000.ckpt` |

The two pre-training files are the same step, saved by two callbacks; RegularWeather fine-tuned
from the first, HyghWind and its control from the second (with the capacity-factor row added).

## What train.py sets

- `PYTHONPATH` gets `training/`: the configs name `combined_loss` and `masked_forecaster`.
- `ANEMOI_BASE_SEED` from `--seed`, default 1 (anemoi asserts without it) and `MLFLOW_ALLOW_FILE_STORE=true` (mlflow
  refuses a new file store otherwise).
- The resolved config is written to `<run>/<stage>/logs/config.yaml` before launch.

## Custom code

Used by HyghWind and its control only; RegularWeather has no missing values and uses the stock
`GraphForecaster` and loss. None of it is part of an inference checkpoint.

| module | does |
|---|---|
| `add_output_row.py` | adds the capacity-factor row to the pretrain's output layer, so the warm start loads every weight |
| `masked_forecaster.py` | `PerStepMaskForecaster` masks each rollout step's loss by its own target's missing values (stock anemoi uses input row 0 for every step); `NewOutputPerStepMaskForecaster` also accepts a checkpoint that lacks `capacityfactor`, refusing any variable that moved |
| `combined_loss.py` | lets the per-batch NaN mask update a combined (Huber weather + MAE power) loss |

`tests/test_add_output_row.py` and `tests/test_masked_forecaster.py` check them. The warm start
also needs `transfer_learning: true`: only the normaliser buffers (63 → 64 variables) are skipped,
every network weight loads.

`config_validation: false` is required in every config: validation would silently drop
`training.optimizer.betas`.

## The fine-tunes

All start from the same pre-training, train on 2020-01 → 2024-01, validate on 2024-02 → 2024-07
and test on 2024-08 → 2025-07. HyghWind and RegularWeather differ in the power output and in the
loss (Huber with ×0.25 weather weights vs MSE); HyghWindControl isolates the first, since it differs
from HyghWind in the capacity-factor weight only.

## Reading the validation curves

All log the same metrics, MSE and MAE per variable, so their curves can be laid side by side. They are monitoring only: no gradient, no checkpoint selection.

The metric is a node-weighted SUM over the grid with weights normalised over all ~77k nodes, and
cells without a target drop out without renormalising. For the weather that costs a constant
factor; for `capacityfactor`, which has a target at only ~0.2% of the nodes, the number is
scaled down by that share. Read its trend, not its value. Power is scored in `verification/`.
