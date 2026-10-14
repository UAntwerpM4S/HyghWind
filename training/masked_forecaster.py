"""GraphForecaster whose NaN loss mask comes from each target row instead of input row 0.

Stock anemoi (models 0.11.2, imputer.py:192-237) records NaN locations once per batch at time
row 0, imputes NaNs in every row, and NaNMaskScaler applies that row-0 mask to every rollout step.
A target valid at row 0 but missing at row multi_step+k is therefore trained as the imputed value,
and a target missing at row 0 but valid later is dropped. Here step k is masked by row
multi_step+k, read before imputation.

Measured on the HyghWind power target (train 2020-01..2024-01, multistep 2, rollout 12): 0.11% of
trained capacityfactor targets were imputed zeros, 0.47% at the worst cell.

The mask is an argument of the checkpointed loss call because torch.utils.checkpoint re-runs that
call during backward; a mask set on the loss beforehand would by then be the last step's.

    training:
      model_task: masked_forecaster.PerStepMaskForecaster

Adds no parameters and is not part of an inference checkpoint. Written against anemoi-training
0.8.1: base.py `_normalize_batch`, `update_scalers`; forecaster.py `_rollout_step`.
"""

from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint

from anemoi.training.losses.scalers import NaNMaskScaler
from anemoi.training.train.tasks import GraphForecaster


class PerStepMaskForecaster(GraphForecaster):

    def _imputers(self):
        return [p for p in self.model.pre_processors.processors.values() if hasattr(p, "loss_mask_training")]

    def _normalize_batch(self, batch: torch.Tensor) -> torch.Tensor:
        cols = sorted({i for p in self._imputers() for i in p.index_training_input if i is not None})
        idx = [slice(None), slice(None)] + [0] * (batch.ndim - 4) + [slice(None), cols]
        self._nan_cols = {c: k for k, c in enumerate(cols)}
        self._nans = torch.isnan(batch[tuple(idx)])                 # (bs, time, grid, len(cols))
        return super()._normalize_batch(batch)

    def _step_mask(self, row: int) -> torch.Tensor:
        bs, _, grid, _ = self._nans.shape
        n_out = len(self.data_indices.model.output.name_to_index)
        mask = torch.ones((bs, grid, n_out), device=self._nans.device)
        for p in self._imputers():
            for src, dst in zip(p.index_training_input, p.index_inference_output):
                if src is not None and dst is not None:
                    mask[..., dst] *= (~self._nans[:, row, :, self._nan_cols[src]]).to(mask.dtype)
        return mask

    def _set_mask(self, mask: torch.Tensor) -> None:
        for name, builder in self.updating_scalars.items():
            if not isinstance(builder, NaNMaskScaler):
                continue
            values = builder.normalise(mask)
            if name in self.loss.scaler:
                self.loss.update_scaler(scaler=values, name=name)
            for metric in self.metrics.values():
                if name in metric.scaler:
                    metric.update_scaler(scaler=values, name=name)

    def _masked_loss_metrics(self, y_pred, y, mask, **kwargs):
        self._set_mask(mask)
        return self.compute_loss_metrics(y_pred, y, **kwargs)

    def _rollout_step(self, batch: torch.Tensor, rollout: int | None = None, validation_mode: bool = False):
        x = batch[:, 0 : self.multi_step, ..., self.data_indices.data.input.full]
        msg = (
            "Batch length not sufficient for requested multi_step length!"
            f", {batch.shape[1]} !>= {rollout + self.multi_step}"
        )
        assert batch.shape[1] >= rollout + self.multi_step, msg

        for rollout_step in range(rollout or self.rollout):
            y_pred = self(x)
            y = batch[:, self.multi_step + rollout_step, ..., self.data_indices.data.output.full]
            mask = self._step_mask(self.multi_step + rollout_step)

            loss, metrics_next, y_pred = checkpoint(
                self._masked_loss_metrics,
                y_pred,
                y,
                mask,
                step=rollout_step,
                validation_mode=validation_mode,
                use_reentrant=False,
            )

            x = self._advance_input(x, y_pred, batch, rollout_step)

            yield loss, metrics_next, y_pred


class NewOutputPerStepMaskForecaster(PerStepMaskForecaster):
    """PerStepMaskForecaster for a warm start from a checkpoint that lacks some of the data's variables.

    anemoi (training 0.8.1, train.py:223 and the sanity callback) refuses any variable the
    checkpoint does not have, even one appended at the end. Here the checkpoint's variables must
    keep their exact indices and only new ones may appear; the stock check is then skipped.
    """

    @property
    def _ckpt_model_name_to_index(self):
        return None

    @_ckpt_model_name_to_index.setter
    def _ckpt_model_name_to_index(self, ckpt: dict[str, int]) -> None:
        data = self.data_indices.name_to_index
        moved = {k: (v, data.get(k)) for k, v in ckpt.items() if data.get(k) != v}
        assert not moved, f"checkpoint variables missing or moved (ckpt, data): {moved}"
