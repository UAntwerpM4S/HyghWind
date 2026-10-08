#!/usr/bin/env python3
"""A CombinedLoss that survives the per-batch scaler update.

`CombinedLoss.__init__` deletes `self.scaler`, but the forecaster's `update_scalers` tests
`if name in self.loss.scaler` (train/tasks/base.py:319), so any updating scaler -- here
`nan_mask_weights`, refreshed every batch -- crashes the run on the first batch. This restores the
attribute as a membership test over the sub-losses' scalers; the update itself already routes to
the sub-losses that named the scaler.

    training:
      training_loss:
        _target_: combined_loss.ScalerAwareCombinedLoss
        loss_weights: [1, 1]
        losses:
          - _target_: anemoi.training.losses.HuberLoss
            scalers: ['pressure_level', 'weather_variable', 'node_weights', 'nan_mask_weights']
          - _target_: anemoi.training.losses.MAELoss
            scalers: ['power_variable', 'node_weights', 'nan_mask_weights']

Keep this module importable as `combined_loss`; configs name it.
"""

from __future__ import annotations

from anemoi.training.losses import CombinedLoss


class _SubLossScalerNames:
    """Membership over the union of the sub-losses' scaler names."""

    def __init__(self, owner: "ScalerAwareCombinedLoss") -> None:
        self._owner = owner

    def __contains__(self, name: str) -> bool:
        return any(name in loss.scaler for loss in self._owner.losses)


class ScalerAwareCombinedLoss(CombinedLoss):
    """CombinedLoss with `self.scaler` restored as a membership test."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)      # deletes self.scaler
        self.scaler = _SubLossScalerNames(self)
