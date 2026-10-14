#!/usr/bin/env python3
"""A private non-linear head for `capacityfactor` on the graph-transformer decoder.

The stock decoder ends in LayerNorm -> Linear(512, n_out), so capacityfactor -- a diagnostic with
no residual skip -- would be a single linear readout of the shared latent. This adds a small MLP
that reads the same latent and writes only into the capacityfactor channel. Its last layer is
zero-initialised, so at step 0 the model is identical to the checkpoint it warm-starts from; in
pre-training (capacityfactor weight 0) it never receives a gradient and stays exactly zero.

    model:
      decoder:
        _target_: cf_head.CFHeadGraphTransformerBackwardMapper
        cf_index: 54
        cf_hidden: 128

`cf_index` is the position of capacityfactor in the MODEL OUTPUT (prognostic + diagnostic, in
dataset order), not in the zarr: 67 variables, 12 forcings, 54 prognostic, then capacityfactor ->
54 of 55 channels. Changing the variable set moves it; EXPECT_N_OUT makes a stale index fail at
construction instead of training into a weather channel. Assumes multistep_output == 1.

Needs `config_validation: false`: pydantic only accepts anemoi's own decoder classes and would
strip cf_index/cf_hidden.

An inference checkpoint pickles this module as an object and never re-runs __init__, so methods
must keep working on instances pickled by earlier versions: reach new attributes through
hasattr/getattr (see _cf_branch), and keep this module importable as `cf_head`.

Written against anemoi-models 0.11.2 / anemoi-training 0.8.1, whose post_process takes
(x_dst, shapes_dst, model_comm_group, keep_x_dst_sharded).

DetachedCFHeadGraphTransformerBackwardMapper is the stop-gradient variant: capacityfactor comes
from a private LayerNorm + MLP reading x_dst.detach(), and REPLACES the shared extractor's
capacityfactor channel instead of adding to it. The power loss then trains only det_norm/det_head;
the encoder, processor, decoder and the shared extractor learn from the weather loss alone, so the
model's weather is what a power-free fine-tune would give. Its parameters have their own names, so
a warm start from a CFHead checkpoint loads everything else and leaves the new head at its init.

WeatherExtractorCFHeadGraphTransformerBackwardMapper is CFHead for a warm start from a checkpoint
WITHOUT a capacityfactor output (the RegularWeather pretrain). Its node_data_extractor writes only
the weather channels, so it has that checkpoint's exact shape and loads 1:1; capacityfactor is the
linear row the stock extractor would hold (cf_linear, on the same LayerNorm) plus the private MLP,
inserted at cf_index. Same arithmetic as CFHead; only the parameter layout differs.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.models.distributed.graph import gather_tensor
from anemoi.models.distributed.shapes import change_channels_in_shape
from anemoi.models.layers.mapper import GraphTransformerBackwardMapper

CF_HIDDEN = 128          # width of the private head; ~66k params vs the 513 capacityfactor owns
ZERO_INIT_OUTPUT = True  # start as an exact no-op so a warm start is unchanged at step 0
EXPECT_N_OUT = 55        # decoder output channels for this dataset; asserted against config drift
DETACHED_HIDDEN = 256    # the detached head does the whole conversion itself, so it is wider


class CFHeadGraphTransformerBackwardMapper(GraphTransformerBackwardMapper):
    """GraphTransformerBackwardMapper with an extra private MLP on one output channel."""

    def __init__(self, *args, cf_index: int, cf_hidden: int = CF_HIDDEN, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert self.out_channels_dst == EXPECT_N_OUT, (
            f"decoder writes {self.out_channels_dst} channels, expected {EXPECT_N_OUT}. The "
            f"variable set changed, so cf_index={cf_index} is stale -- recompute it as the "
            f"position of capacityfactor in data_indices.model.output.name_to_index."
        )
        assert 0 <= cf_index < self.out_channels_dst, f"cf_index {cf_index} out of range"
        self.cf_index = int(cf_index)

        # The latent is normalised on its own rather than inside cf_head, so the branch starts
        # from the same scale the node_data_extractor sees.
        self.cf_norm = nn.LayerNorm(self.hidden_dim)
        self.cf_head = nn.Sequential(
            nn.Linear(self.hidden_dim, cf_hidden),
            nn.GELU(),
            nn.Linear(cf_hidden, 1),
        )
        if ZERO_INIT_OUTPUT:
            nn.init.zeros_(self.cf_head[-1].weight)
            nn.init.zeros_(self.cf_head[-1].bias)

    def _cf_branch(self, x_dst: torch.Tensor) -> torch.Tensor:
        """The private branch's contribution to the capacityfactor channel.

        Two shapes of this module exist in pickled checkpoints and both must work:
          NO cf_norm   pickled before the static passthrough; cf_head carries its own LayerNorm
                       and reads the latent alone. Reproduce the old arithmetic exactly.
          cf_norm      current; the latent is normalised before the branch reads it.
        """
        if not hasattr(self, "cf_norm"):
            return self.cf_head(x_dst).squeeze(-1)
        return self.cf_head(self.cf_norm(x_dst)).squeeze(-1)

    def post_process(
        self,
        x_dst: torch.Tensor,
        shapes_dst: list,
        model_comm_group: ProcessGroup | None = None,
        keep_x_dst_sharded: bool = False,
    ) -> torch.Tensor:
        """Mirror BackwardMapperPostProcessMixin.post_process, plus the private cf branch."""
        out = self.node_data_extractor(x_dst).clone()
        out[..., self.cf_index] += self._cf_branch(x_dst)
        if not keep_x_dst_sharded:
            out = gather_tensor(
                out, 0, change_channels_in_shape(shapes_dst, self.out_channels_dst), model_comm_group
            )
        return out


def detached_head(hidden_dim: int, cf_hidden: int) -> tuple[nn.Module, nn.Module]:
    return nn.LayerNorm(hidden_dim), nn.Sequential(
        nn.Linear(hidden_dim, cf_hidden), nn.GELU(), nn.Linear(cf_hidden, 1))


class DetachedCFHeadGraphTransformerBackwardMapper(GraphTransformerBackwardMapper):
    """capacityfactor from a private head on the detached latent; no power gradient reaches the model."""

    def __init__(self, *args, cf_index: int, cf_hidden: int = DETACHED_HIDDEN, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert self.out_channels_dst == EXPECT_N_OUT, (
            f"decoder writes {self.out_channels_dst} channels, expected {EXPECT_N_OUT}; "
            f"cf_index={cf_index} is stale"
        )
        assert 0 <= cf_index < self.out_channels_dst, f"cf_index {cf_index} out of range"
        self.cf_index = int(cf_index)
        self.det_norm, self.det_head = detached_head(self.hidden_dim, cf_hidden)

    def post_process(
        self,
        x_dst: torch.Tensor,
        shapes_dst: list,
        model_comm_group: ProcessGroup | None = None,
        keep_x_dst_sharded: bool = False,
    ) -> torch.Tensor:
        out = self.node_data_extractor(x_dst).clone()
        out[..., self.cf_index] = self.det_head(self.det_norm(x_dst.detach())).squeeze(-1)
        if not keep_x_dst_sharded:
            out = gather_tensor(
                out, 0, change_channels_in_shape(shapes_dst, self.out_channels_dst), model_comm_group
            )
        return out


class WeatherExtractorCFHeadGraphTransformerBackwardMapper(GraphTransformerBackwardMapper):
    """CFHead whose shared extractor writes only the weather channels, so a weather-only checkpoint loads."""

    def __init__(self, *args, cf_index: int, cf_hidden: int = CF_HIDDEN, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        assert self.out_channels_dst == EXPECT_N_OUT, (
            f"decoder writes {self.out_channels_dst} channels, expected {EXPECT_N_OUT}; "
            f"cf_index={cf_index} is stale"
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
