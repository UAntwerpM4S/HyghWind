# Ablation: linear-only capacityfactor head (temporary)

HyghWind (`Wx25CF300NoForcing`) with the capacityfactor head reduced to its linear readout: no private
MLP, so capacityfactor is read out exactly as stock anemoi reads out any output. Everything else is
identical (loss, weights, warm start, 20k steps, hard-tanh). Question: what does the MLP branch buy?

| File | |
|---|---|
| `finetune.yaml` | HyghWind's config; only the decoder class and the run name differ |
| `cf_head_linear.py` | the head: HyghWind's minus the MLP (self-test: `PYTHONPATH=training python training/Wx25CF300LinearHead/cf_head_linear.py`) |
| `score.py` | `verification/power.py` with this run added, output into this folder |

## Steps (server, from the repo root)

```bash
PYTHONPATH=training python training/Wx25CF300LinearHead/cf_head_linear.py      # PASSED

setsid nohup python training/train.py Wx25CF300LinearHead finetune \
  --warm-start /mnt/weatherloss/HyghWind/training/RegularWeather/pretrain/checkpoint/8af4dbca49b842cca0301351bf885d03/anemoi-by_time-epoch_011-step_150000.ckpt \
  > training/Wx25CF300LinearHead/train.out 2>&1 < /dev/null &

# after epoch 19 / step 20000:
setsid nohup python3 inference/forecast.py \
  training/Wx25CF300LinearHead/finetune/checkpoint/*/inference-anemoi-by_epoch-epoch_019-step_020000.ckpt test \
  > training/Wx25CF300LinearHead/inference.out 2>&1 < /dev/null &

# when the file count matches HyghWind's (ls inference/<run>/test/e019 | wc -l):
python training/Wx25CF300LinearHead/score.py
```

Compare "HyghWind linear head" with "HyghWind" (5.36 % MAE). Seed-to-seed noise is about 0.1-0.2 pp.

## Removal

Everything this ablation writes is in two folders:

```bash
rm -rf training/Wx25CF300LinearHead inference/Wx25CF300LinearHead
```

Then `git add -A training/Wx25CF300LinearHead && git commit -m "Remove linear-head ablation"`, and do the
same `rm -rf` on the server. Its checkpoints pickle the head class by name, so they cannot be loaded
once the folder is gone.
