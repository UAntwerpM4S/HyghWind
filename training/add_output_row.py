#!/usr/bin/env python3
"""Add the capacity-factor output row to the weather-only pretrain checkpoint, for HyghWind's warm start.

    python training/add_output_row.py <RegularWeather pretrain checkpoint>

HyghWind reads the capacity factor from the stock decoder like every other output variable: as one
more row of its output layer, decoder.node_data_extractor = LayerNorm -> Linear(512, n_outputs). The
pretrain predicts the 54 weather variables only, and anemoi's warm start (transfer_learning) skips
every tensor whose shape differs from the model's, so it would re-initialise the whole output layer,
the 54 pretrained weather rows included. This writes a copy of the checkpoint whose output layer has
one extra row, initialised as a fresh torch.nn.Linear row would be; every other tensor is copied
unchanged, so the warm start then loads every network weight.

The new row is the last one. The capacity factor is the last variable of the dataset, so it follows
the weather variables in the model output; masked_forecaster.NewOutputPerStepMaskForecaster refuses a
warm start in which any existing variable moved, which is what an insertion elsewhere would cause.

Writes <checkpoint>+capacityfactor.ckpt next to the input, which is left untouched. Run once; HyghWind
and HyghWindControl warm-start from the same file.
"""

import argparse
import math
from pathlib import Path

import torch

LAYER = "decoder.node_data_extractor.1"     # the Linear after the LayerNorm in anemoi's backward mapper
SEED = 0


def add_output_row(state_dict, seed=SEED):
    """Append one output row to the decoder's output layer, in place. Returns (rows before, hidden size)."""
    keys = [k for k in state_dict if k.endswith(f"{LAYER}.weight")]
    if len(keys) != 1:
        raise SystemExit(f"expected one '{LAYER}.weight' in the checkpoint, found {keys}")
    kw = keys[0]
    kb = kw[: -len("weight")] + "bias"
    w, b = state_dict[kw], state_dict[kb]
    n, hidden = w.shape
    if b.shape != (n,):
        raise SystemExit(f"{kb} has shape {tuple(b.shape)}, expected ({n},)")

    # torch.nn.Linear's default initialisation: weight and bias uniform in +-1/sqrt(fan_in)
    bound = 1.0 / math.sqrt(hidden)
    g = torch.Generator().manual_seed(seed)
    new_w = (torch.rand(1, hidden, generator=g) * 2 - 1) * bound
    new_b = (torch.rand(1, generator=g) * 2 - 1) * bound
    state_dict[kw] = torch.cat([w, new_w.to(w.dtype)])
    state_dict[kb] = torch.cat([b, new_b.to(b.dtype)])
    return n, hidden


def n_model_outputs(ckpt):
    """Number of model output variables the checkpoint was trained with, or None if it does not say."""
    try:
        return len(ckpt["hyper_parameters"]["data_indices"].model.output.full)
    except (KeyError, AttributeError, TypeError):
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint", type=Path)
    a = ap.parse_args()

    out = a.checkpoint.with_name(a.checkpoint.stem + "+capacityfactor.ckpt")
    if out.exists():
        raise SystemExit(f"{out} exists already")
    ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    if "state_dict" not in ckpt:
        raise SystemExit(f"{a.checkpoint} has no state_dict: pass a training checkpoint, not an inference one")

    n_out = n_model_outputs(ckpt)
    n, hidden = add_output_row(ckpt["state_dict"])
    if n_out is not None and n_out != n:
        raise SystemExit(f"output layer has {n} rows but the checkpoint has {n_out} output variables")
    torch.save(ckpt, out)
    print(f"{LAYER}: {n} -> {n + 1} output rows (hidden {hidden}); the {n} existing rows unchanged")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
