#!/usr/bin/env python3
"""The capacityfactor head on the graph-transformer decoder, for a warm start from a weather-only checkpoint.

The stock decoder ends in LayerNorm -> Linear(512, n_out). Here that shared extractor writes only
the weather channels, so it has exactly the shape of a checkpoint without capacityfactor (the
RegularWeather pretrain) and loads 1:1. capacityfactor -- a diagnostic with no residual skip -- is
inserted at cf_index as the linear row the stock extractor would hold (cf_linear, on the same
LayerNorm) plus a private MLP on the latent. The MLP's last layer is zero-initialised, so the
head starts as that linear readout alone.

    model:
      decoder:
        _target_: cf_head.WeatherExtractorCFHeadGraphTransformerBackwardMapper
        cf_index: 54
        cf_hidden: 128

`cf_index` is the position of capacityfactor in the MODEL OUTPUT (prognostic + diagnostic, in
dataset order), not in the zarr: 54 prognostic, then capacityfactor -> 54 of 55 channels.
Changing the variable set moves it; EXPECT_N_OUT makes a stale index fail at construction instead
of training into a weather channel. Assumes multistep_output == 1.

Needs `config_validation: false`: pydantic only accepts anemoi's own decoder classes and would
strip cf_index/cf_hidden. Pairs with `transfer_learning: true` and
masked_forecaster.NewOutputPerStepMaskForecaster for the warm start.

An inference checkpoint pickles this class by name, so keep the module importable as `cf_head`
and the class name unchanged.

Written against anemoi-models 0.11.2 / anemoi-training 0.8.1, whose post_process takes
(x_dst, shapes_dst, model_comm_group, keep_x_dst_sharded).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.models.distributed.graph import gather_tensor
from anemoi.models.distributed.shapes import change_channels_in_shape
from anemoi.models.layers.mapper import GraphTransformerBackwardMapper

CF_HIDDEN = 128          # width of the private head
ZERO_INIT_OUTPUT = True  # the MLP starts as a no-op on top of the linear readout
EXPECT_N_OUT = 55        # decoder output channels for this dataset; asserted against config drift


class WeatherExtractorCFHeadGraphTransformerBackwardMapper(GraphTransformerBackwardMapper):
    """Shared extractor writes only the weather channels; capacityfactor = linear row + private MLP."""

    def __init__(self, *args, cf_index: int, cf_hidden: int = CF_HIDDEN, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert self.out_channels_dst == EXPECT_N_OUT, (
            f"decoder writes {self.out_channels_dst} channels, expected {EXPECT_N_OUT}. The "
            f"variable set changed, so cf_index={cf_index} is stale -- recompute it as the "
            f"position of capacityfactor in data_indices.model.output.name_to_index."
        )
        assert 0 <= cf_index < self.out_channels_dst, f"cf_index {cf_index} out of range"
        self.cf_index = int(cf_index)
        self.node_data_extractor = nn.Sequential(
            nn.LayerNorm(self.hidden_dim), nn.Linear(self.hidden_dim, self.out_channels_dst - 1))
        self.cf_linear = nn.Linear(self.hidden_dim, 1)
        self.cf_norm = nn.LayerNorm(self.hidden_dim)
        self.cf_head = nn.Sequential(nn.Linear(self.hidden_dim, cf_hidden), nn.GELU(), nn.Linear(cf_hidden, 1))
        if ZERO_INIT_OUTPUT:
            nn.init.zeros_(self.cf_head[-1].weight)
            nn.init.zeros_(self.cf_head[-1].bias)

    def post_process(
        self,
        x_dst: torch.Tensor,
        shapes_dst: list,
        model_comm_group: ProcessGroup | None = None,
        keep_x_dst_sharded: bool = False,
    ) -> torch.Tensor:
        h = self.node_data_extractor[0](x_dst)
        weather = self.node_data_extractor[1](h)
        cf = self.cf_linear(h) + self.cf_head(self.cf_norm(x_dst))
        k = self.cf_index
        out = torch.cat([weather[..., :k], cf, weather[..., k:]], dim=-1)
        if not keep_x_dst_sharded:
            out = gather_tensor(
                out, 0, change_channels_in_shape(shapes_dst, self.out_channels_dst), model_comm_group
            )
        return out
