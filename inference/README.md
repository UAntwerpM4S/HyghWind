# inference

`forecast.py` runs one checkpoint over a fixed set of inits and writes
`inference/<run>/<period>/<tag>/forecast_<init>.nc` (gitignored). Lead time 37 h: steps +3 h … +36 h.

```bash
python inference/forecast.py <inference checkpoint> validation   # 48 inits, 2024-02-01 … 2024-07-30 09h
python inference/forecast.py <inference checkpoint> test         # every 3 h, 2024-08-01 … 2025-07-31 09h
```

Use the `inference-…ckpt` files; the others are training state. `<run>` and `<tag>` come from the
checkpoint's path and name, e.g. `training/Wx25CF300NoForcing/finetune/checkpoint/<id>/inference-anemoi-by_epoch-epoch_017-step_018000.ckpt`
→ `inference/Wx25CF300NoForcing/test/e017/`. Existing files are skipped, so a re-run retries only what failed.

Before running, the checkpoint is checked:

- it must carry the supporting arrays anemoi-inference reads (latitudes, cutout mask, …);
- `dataset.variables_metadata` must be empty. A freshly trained checkpoint fails with
  `KeyError: 'latitudes'` otherwise, so it is cleared in place if needed (metadata only, the
  weights are untouched). The script prints which of the two it found.

Then one probe forecast runs; if it fails, the full traceback is printed (anemoi's last traceback
is often a second error raised while handling the first). The probe must contain `ws100`, and
`capacityfactor` when the model predicts it. The rest run in parallel, `N_GPUS × WORKERS_PER_GPU`
processes each pinned to one GPU.

Two things the script handles that are easy to get wrong by hand:

- **`training/` is on `PYTHONPATH`.** The checkpoint is a pickled model that imports `cf_head`.
- **Output goes through `extract_lam`.** `extract_mask` writes the right grid but silently drops
  the diagnostic `capacityfactor`.

## The test year without keeping it: `reduce.py`

```bash
python inference/reduce.py <inference checkpoint>     # -> inference/reduced/<run>/<tag>/
```

A full test year is ~2920 forecasts of the whole domain. `reduce.py` runs them like `forecast.py`,
but replaces each one, as soon as it is written, by a small file holding only what `power.py` and
`scorecard.py` use: the forecast at the 15 BE farm cells (ws100, ws10, the four wind-direction
components, capacityfactor; every time step) and, per scorecard variable and lead, the squared-error
sum and count over the BE farm cells, the UK farm cells and the rest of the domain. At most
`N_GPUS × WORKERS_PER_GPU` full forecasts exist at once, in `inference/reduced/<run>/<tag>_full/`.
A full forecast already in `inference/<run>/test/<tag>/` is reduced and kept. Re-running skips what
is reduced; it refuses to forecast while `anemoi-training` runs on the same machine.

Pass the reduced folder where a forecast folder is accepted:

```bash
python verification/scorecard.py inference/reduced/Wx25CF300NoForcing_finetune_s2/e019 inference/reduced/RegularWeather_finetune_s2/e019
python powertransformer/apply.py inference/reduced/RegularWeather_finetune_s2/e019 narrow
```

and in `power.py`'s `DIRECT` / `CURVE` settings. `biasring.py` and `wakecase.py` need the full
fields and do not read it.
