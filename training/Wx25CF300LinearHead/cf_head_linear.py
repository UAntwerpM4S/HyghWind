#!/usr/bin/env python3
"""ABLATION (temporary): the capacityfactor head WITHOUT the private MLP -- the linear readout alone.

HyghWind's head (training/cf_head.py) is cf = cf_linear(LN(x)) + MLP(cf_norm(x)). This subclass drops the
MLP and its LayerNorm, so capacityfactor is exactly the row a stock anemoi extractor (LayerNorm -> Linear)
would hold for it. Everything else -- the shared weather extractor, cf_index, the warm start, the hard-tanh
bounding in the config -- is unchanged. finetune.yaml (this folder) names it as
Wx25CF300LinearHead.cf_head_linear.LinearCFHeadGraphTransformerBackwardMapper: training/ is on PYTHONPATH
for training and inference, so this folder imports as a namespace package.

The MLP and its LayerNorm are deleted, not frozen: DDP rejects parameters that never get a gradient.

Self-test, where anemoi is installed, from the repo root:
    PYTHONPATH=training python training/Wx25CF300LinearHead/cf_head_linear.py

Everything of this ablation lives in training/Wx25CF300LinearHead/ and inference/Wx25CF300LinearHead/;
see README.md here for the steps and the removal.
"""

from __future__ import annotations

import torch
from torch.distributed.distributed_c10d import ProcessGroup

from anemoi.models.distributed.graph import gather_tensor
from anemoi.models.distributed.shapes import change_channels_in_shape
from cf_head import WeatherExtractorCFHeadGraphTransformerBackwardMapper


class LinearCFHeadGraphTransformerBackwardMapper(WeatherExtractorCFHeadGraphTransformerBackwardMapper):
    """As the HyghWind head, but capacityfactor = the linear row on the shared LayerNorm only."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        del self.cf_norm, self.cf_head

    def post_process(
        self,
        x_dst: torch.Tensor,
        shapes_dst: list,
        model_comm_group: ProcessGroup | None = None,
        keep_x_dst_sharded: bool = False,
    ) -> torch.Tensor:
        h = self.node_data_extractor[0](x_dst)
        weather = self.node_data_extractor[1](h)
        cf = self.cf_linear(h)
        k = self.cf_index
        out = torch.cat([weather[..., :k], cf, weather[..., k:]], dim=-1)
        if not keep_x_dst_sharded:
            out = gather_tensor(
                out, 0, change_channels_in_shape(shapes_dst, self.out_channels_dst), model_comm_group
            )
        return out


def _selftest():
    """capacityfactor = the stock extractor's linear row; weather channels as in the HyghWind head; no MLP left."""
    import inspect

    from torch import nn

    from cf_head import EXPECT_N_OUT

    hidden, cf_index = 512, 54
    torch.manual_seed(0)
    cls = LinearCFHeadGraphTransformerBackwardMapper
    m = cls.__new__(cls)
    nn.Module.__init__(m)
    m.out_channels_dst, m.hidden_dim, m.cf_index = EXPECT_N_OUT, hidden, cf_index
    m.node_data_extractor = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, EXPECT_N_OUT - 1))
    m.cf_linear = nn.Linear(hidden, 1)
    for p in m.parameters():
        nn.init.normal_(p, std=0.05)

    x = torch.randn(40, hidden)
    out = m.post_process(x, shapes_dst=None, keep_x_dst_sharded=True)
    stock = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, EXPECT_N_OUT))
    keep = [c for c in range(EXPECT_N_OUT) if c != cf_index]
    with torch.no_grad():
        stock[0].load_state_dict(m.node_data_extractor[0].state_dict())
        stock[1].weight[keep] = m.node_data_extractor[1].weight
        stock[1].bias[keep] = m.node_data_extractor[1].bias
        stock[1].weight[cf_index] = m.cf_linear.weight[0]
        stock[1].bias[cf_index] = m.cf_linear.bias[0]
        torch.testing.assert_close(out, stock(x))
    names = {n for n, _ in m.named_parameters()}
    assert not any(n.startswith(("cf_head", "cf_norm")) for n in names), names
    print("linear head = stock LayerNorm -> Linear extractor, capacityfactor at channel", cf_index)

    # the real constructor builds the MLP in the parent, then removes it
    assert "del self.cf_norm, self.cf_head" in inspect.getsource(cls.__init__)
    print("PASSED")


if __name__ == "__main__":
    _selftest()
