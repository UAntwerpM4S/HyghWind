"""PerStepMaskForecaster: is each rollout step masked by its own target row?

1. Against a real anemoi ConstantImputer: a target missing at row 3 only is masked at step 1
   (row 3) and nowhere else, and a target missing at row 0 only is kept at later steps. The
   stock row-0 mask gets both wrong, which is asserted too so the test cannot pass vacuously.
2. Through torch.utils.checkpoint: gradients of a two-step rollout equal the analytic ones
   under each step's own mask. Setting the mask before the checkpointed call instead gives
   step 0 the step-1 mask on recompute; that is asserted to differ.

Run where training runs (server, anemoi-training 0.8.1), from the repo root:
    PYTHONPATH=training python tests/test_masked_forecaster.py
"""

import torch
from omegaconf import OmegaConf
from torch.utils.checkpoint import checkpoint

from anemoi.models.data_indices.collection import IndexCollection
from anemoi.models.preprocessing import Processors
from anemoi.models.preprocessing.imputer import ConstantImputer
from anemoi.training.losses.scalers import NaNMaskScaler
from masked_forecaster import PerStepMaskForecaster

NAMES = {"a": 0, "cf": 1, "f": 2}
MULTI_STEP = 2


class FakeLoss:
    def __init__(self):
        self.scaler = {"nan_mask_weights"}
        self.mask = None

    def update_scaler(self, scaler, name):
        self.mask = scaler


class Harness(PerStepMaskForecaster):
    def __init__(self):
        torch.nn.Module.__init__(self)
        cfg = OmegaConf.create({"data": {"forcing": ["f"], "diagnostic": ["cf"]}})
        self.data_indices = IndexCollection(cfg, NAMES)
        imputer = ConstantImputer(config={"default": "none", 0.0: ["cf"]}, data_indices=self.data_indices)
        self.model = torch.nn.Module()
        self.model.pre_processors = Processors([("imputer", imputer)])
        self.updating_scalars = {"nan_mask_weights": NaNMaskScaler()}
        self.loss = FakeLoss()
        self.metrics = {}

    def compute_loss_metrics(self, y_pred, y, **kwargs):
        return ((y_pred - y) ** 2 * self.loss.mask).sum(), {}, y_pred


def test_rows():
    h = Harness()
    batch = torch.rand(1, 5, 3, len(NAMES))
    batch[0, 0, 0, NAMES["cf"]] = torch.nan
    batch[0, 3, 1, NAMES["cf"]] = torch.nan
    h._normalize_batch(batch)

    out = h.data_indices.model.output.name_to_index
    stock = h.model.pre_processors.processors["imputer"].loss_mask_training[0, :, out["cf"]]
    assert stock.tolist() == [0, 1, 1], stock
    assert batch[0, 3, 1, NAMES["cf"]] == 0.0

    for row, expect in [(2, [1, 1, 1]), (3, [1, 0, 1]), (4, [1, 1, 1])]:
        m = h._step_mask(row)
        assert m[0, :, out["cf"]].tolist() == expect, (row, m[0, :, out["cf"]])
        assert m[0, :, out["a"]].tolist() == [1, 1, 1]
    print("rows: each step masked by its own target row; stock row-0 mask differs as expected")


def test_checkpoint():
    h = Harness()
    torch.manual_seed(0)
    y_pred = [torch.rand(1, 3, 2, requires_grad=True) for _ in range(2)]
    y = [torch.rand(1, 3, 2) for _ in range(2)]
    masks = [torch.tensor([[[1.0, 1.0], [0.0, 1.0], [1.0, 1.0]]]),
             torch.tensor([[[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])]

    def grads(naive):
        for p in y_pred:
            p.grad = None
        total = 0
        for k in range(2):
            if naive:
                h._set_mask(masks[k])
                loss, _, _ = checkpoint(h.compute_loss_metrics, y_pred[k], y[k], use_reentrant=False)
            else:
                loss, _, _ = checkpoint(h._masked_loss_metrics, y_pred[k], y[k], masks[k], use_reentrant=False)
            total = total + loss
        total.backward()
        return [p.grad.clone() for p in y_pred]

    expect = [2 * (y_pred[k].detach() - y[k]) * masks[k] for k in range(2)]
    got = grads(naive=False)
    for k in range(2):
        assert torch.allclose(got[k], expect[k]), k
    naive = grads(naive=True)
    assert not torch.allclose(naive[0], expect[0]), "naive variant should be wrong at step 0"
    print("checkpoint: gradients use each step's own mask; mask-set-before-call is wrong at step 0")


if __name__ == "__main__":
    test_rows()
    test_checkpoint()
    print("PASSED")
