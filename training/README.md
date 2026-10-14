# training

Two runs, two stages each. Every stage is one frozen config; `train.py` fills in its paths and
launches it.

| run | stage | from | steps | rollout | loss | output |
|---|---|---|---|---|---|---|
| `Wx25CF300` | `pretrain` | scratch | 150 000 | 1 | MSE weather, capacityfactor weight **0** | `Wx25CF300/pretrain/` |
| `Wx25CF300` | `finetune` | its pretrain | 20 000 | 1 → 12 | Huber weather ×0.25 + MAE capacityfactor **300** | `Wx25CF300/finetune/` |
| `RegularWeather` | `pretrain` | scratch | 150 000 | 1 | MSE weather | `RegularWeather/pretrain/` |
| `RegularWeather` | `finetune` | its pretrain | 20 000 | 1 → 12 | MSE weather | `RegularWeather/finetune/` |

Both read `data/Anemoidatasets/{cerra,era5}_power.zarr` and `graphs/HyghWindgraph.pt`;
RegularWeather drops the five power variables in its dataset config.

## Running (server, 2 GPUs per stage)

```bash
cd /mnt/weatherloss/HyghWind
setsid nohup python training/train.py Wx25CF300 pretrain > training/Wx25CF300/pretrain.out 2>&1 < /dev/null &
sleep 120 && pgrep -af anemoi-training | wc -l      # expect 2, one per GPU
```

Check in the first minutes that a pre-training epoch is ~13 000 steps (`limit_batches: null`,
full dataset). If it reports 1000, the limit did not pass through and the run stops in the wrong
place.

When pre-training ends, start the fine-tune from its final checkpoint:

```bash
setsid nohup python training/train.py Wx25CF300 finetune \
    --warm-start training/Wx25CF300/pretrain/checkpoint/<run_id>/<step_150000 checkpoint> \
    > training/Wx25CF300/finetune.out 2>&1 < /dev/null &
```

The fine-tune loads weights only, so its step counter, optimiser and LR schedule start fresh:
warmup 1000, cosine over the full 20 000 steps to 3e-7.

## What train.py sets

- `PYTHONPATH` gets `training/`: the configs name `cf_head`, `combined_loss` and `masked_forecaster`.
- `ANEMOI_BASE_SEED=1` (anemoi asserts without it) and `MLFLOW_ALLOW_FILE_STORE=true` (mlflow
  refuses a new file store otherwise).
- The resolved config is written to `<run>/<stage>/logs/config.yaml` before launch.

## Custom code

| module | used by | does |
|---|---|---|
| `masked_forecaster.py` | Wx25CF300, both stages | masks each rollout step's loss by its own target's missing values (stock anemoi uses input row 0 for every step) |
| `cf_head.py` | Wx25CF300, both stages | private MLP head for `capacityfactor` on the decoder |
| `cf_head.py` (detached class) | Wx25CF300Detached | the same head on the *detached* latent: power trains only the head, the model learns from weather alone (`tests/test_detached_head.py` checks it) |
| `cf_head.py` (weather-extractor class) + `masked_forecaster.py` (NewOutput task) | Wx25CF300NoForcing | the CFHead arithmetic with the extractor split into weather rows + a `cf_linear` row, so the RegularWeather pretrain (no capacityfactor, no farm forcings) loads with `transfer_learning: true`; the task accepts appended variables only (`tests/test_weather_extractor_head.py`) |
| `combined_loss.py` | Wx25CF300 finetune | lets the per-batch NaN mask update a combined loss |

RegularWeather has no missing values and uses the stock `GraphForecaster`.

`config_validation: false` is required in every config: validation would reject the custom
decoder, strip `cf_index`/`cf_hidden`, and silently drop `training.optimizer.betas`.

## The two fine-tunes

Both train on 2020-01 → 2024-01, validate on 2024-02 → 2024-07 and test on 2024-08 → 2025-07. They
still differ in decoder, loss, weights and task, so comparing them answers "which system forecasts
better", not "what does the power objective cost the weather".

## Reading the validation curves

All four log the same metrics, MSE and MAE per variable, so the curves of the two runs can be
laid side by side. They are monitoring only: no gradient, no checkpoint selection.

The metric is a node-weighted SUM over the grid with weights normalised over all ~77k nodes, and
cells without a target drop out without renormalising. For the weather that costs a constant
factor; for `capacityfactor`, which has a target at only ~0.2% of the nodes, the number is
scaled down by that share. Read its trend, not its value. Power is scored in `verification/`.
