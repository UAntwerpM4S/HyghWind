"""Does training/add_output_row.py give a checkpoint a stock decoder with one more output loads strictly?

For HyghWind's warm start from the weather-only RegularWeather pretrain. Checked on a fake checkpoint
with the same layout (no anemoi needed):
  1. the existing rows of the output layer and every other tensor are unchanged;
  2. the new last row lies within torch.nn.Linear's default initialisation range;
  3. the result loads strictly into LayerNorm -> Linear(hidden, n + 1), and its first n outputs equal the
     original layer's;
  4. a checkpoint without the layer is refused.

Run from the repo root:
    python tests/test_add_output_row.py
"""

import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from add_output_row import add_output_row  # noqa: E402

HIDDEN, N = 512, 54
PREFIX = "model.model.decoder.node_data_extractor"


def fake_state_dict():
    torch.manual_seed(0)
    extractor = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, N))
    sd = {f"{PREFIX}.{k}": v.clone() for k, v in extractor.state_dict().items()}
    sd["model.model.processor.weight"] = torch.randn(8, 8)            # stands in for the rest of the network
    return sd, extractor


def main():
    sd, original = fake_state_dict()
    before = {k: v.clone() for k, v in sd.items()}
    n, hidden = add_output_row(sd)
    assert (n, hidden) == (N, HIDDEN)

    w, b = sd[f"{PREFIX}.1.weight"], sd[f"{PREFIX}.1.bias"]
    assert w.shape == (N + 1, HIDDEN) and b.shape == (N + 1,)
    assert torch.equal(w[:N], before[f"{PREFIX}.1.weight"]) and torch.equal(b[:N], before[f"{PREFIX}.1.bias"])
    for k in before:
        if not k.startswith(f"{PREFIX}.1."):
            assert torch.equal(sd[k], before[k]), k
    print("unchanged       : the 54 weather rows and every other tensor")

    bound = 1 / math.sqrt(HIDDEN)
    assert w[N].abs().max() <= bound and b[N].abs() <= bound and w[N].abs().max() > 0
    print(f"new row         : within +-{bound:.4f}, the torch.nn.Linear default")

    extended = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, N + 1))
    extended.load_state_dict({k[len(PREFIX) + 1:]: v for k, v in sd.items() if k.startswith(PREFIX)}, strict=True)
    x = torch.randn(10, HIDDEN)
    with torch.no_grad():
        torch.testing.assert_close(extended(x)[:, :N], original(x))
    print("stock decoder   : loads strictly, first 54 outputs identical to the pretrain's")

    try:
        add_output_row({"model.model.processor.weight": torch.zeros(1)})
    except SystemExit:
        print("missing layer   : refused")
    else:
        raise AssertionError("a checkpoint without the output layer was accepted")
    print("PASSED")


if __name__ == "__main__":
    main()
