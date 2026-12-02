# Environment

Captured 2026-10-07 from `/mnt/weatherloss/WindPower/conda_envs/anemoi_old`, the environment the
published models were trained in. Both files are verbatim exports.

| file | contents |
|---|---|
| `anemoi_old.yml` | conda + pip, 169 conda and 232 pip packages. **Build from this one.** |
| `anemoi_old-pip.txt` | pip only, for quick inspection |

## Versions that are not negotiable

`training/masked_forecaster.py` and `training/combined_loss.py` subclass anemoi internals that moved in
later releases. A newer anemoi does not fail at import; it fails inside the first training step.

| package | version | why |
|---|---|---|
| anemoi-training | **0.8.1** | `masked_forecaster` overrides `GraphForecaster._rollout_step`; `combined_loss` subclasses `CombinedLoss` |
| anemoi-models | **0.11.2** | the imputer and NaN-mask internals `masked_forecaster` relies on |
| anemoi-graphs | 0.8.1 | |
| anemoi-datasets | 0.5.34 | |
| python | 3.12.13 | |
| numpy | **1.26.4** | numpy 1.x. A fresh install gets 2.x and the stack breaks |
| zarr | **2.18.4** | zarr 2. zarr 3 is incompatible with anemoi-datasets 0.5.x |
| numcodecs | 0.15.1 | must stay <0.16 for zarr 2 |
| torch | 2.9.1 | |
| flash_attn | 2.8.3 | source build; see below |

## Building it

The export has an empty `name:` because it came from `-p`, so create by prefix:

```bash
mamba env create -p /mnt/weatherloss/HyghWind/env -f anemoi_old.yml
```

`flash_attn` compiles from source against the installed torch. If it fails, install torch first and
then:

```bash
pip install flash_attn==2.8.3 --no-build-isolation
```

Build isolation re-resolves torch and the resulting wheel mismatches at import. The CUDA 12.8 toolkit
and gcc 13.4 in the conda layer are there for this build and for no other reason.

## Acceptance test

```python
import anemoi.training, anemoi.models, torch, zarr, numpy, flash_attn
assert anemoi.training.__version__.startswith("0.8.1")
assert anemoi.models.__version__.startswith("0.11.2")
assert zarr.__version__.startswith("2.")
assert numpy.__version__.startswith("1.")
from anemoi.training.train.tasks import GraphForecaster   # masked_forecaster base
from anemoi.training.losses import CombinedLoss            # combined_loss base
```

If this passes, the custom modules will load. If it fails, they would have failed forty minutes into
a training run instead.

## Known untidiness in the source environment

Both cu12 and cu13 NVIDIA stacks are installed (`nvidia-cublas==13.1.1.3` alongside
`nvidia-cublas-cu12==12.8.4.1`). torch 2.9.1 uses cu12; the cu13 set appears orphaned. A rebuild that
drops it is probably healthier, but verify rather than assume. `setuptools` also disagrees between the
conda layer (82.0.1) and the pip layer (81.0.0); let conda win.
