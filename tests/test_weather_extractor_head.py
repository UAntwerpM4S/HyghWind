"""Can a weather-only checkpoint warm-start the power head, without changing the head's arithmetic?

For Wx25CF300NoForcing (RegularWeather pretrain -> capacityfactor head). Checked:
  1. the new head computes exactly what CFHead computes when given the same weights, so the run
     differs from Wx25CF300 only in its inputs, not in the head;
  2. its shared extractor loads a weather-only extractor state dict strictly (no shape mismatch);
  3. the forecaster accepts a checkpoint whose variables keep their indices plus new ones in the
     data, and refuses one where a variable moved.

Run where training runs, from the repo root:
    PYTHONPATH=training python tests/test_weather_extractor_head.py
"""

from types import SimpleNamespace

import torch
from torch import nn

from cf_head import (CF_HIDDEN, EXPECT_N_OUT, CFHeadGraphTransformerBackwardMapper,
                     WeatherExtractorCFHeadGraphTransformerBackwardMapper)
from masked_forecaster import NewOutputPerStepMaskForecaster

HIDDEN, CF = 512, 54


def bare(cls, n_extract):
    m = cls.__new__(cls)
    nn.Module.__init__(m)
    m.out_channels_dst, m.hidden_dim, m.cf_index = EXPECT_N_OUT, HIDDEN, CF
    m.node_data_extractor = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, n_extract))
    m.cf_norm = nn.LayerNorm(HIDDEN)
    m.cf_head = nn.Sequential(nn.Linear(HIDDEN, CF_HIDDEN), nn.GELU(), nn.Linear(CF_HIDDEN, 1))
    return m


def main():
    torch.manual_seed(0)
    old = bare(CFHeadGraphTransformerBackwardMapper, EXPECT_N_OUT)
    new = bare(WeatherExtractorCFHeadGraphTransformerBackwardMapper, EXPECT_N_OUT - 1)
    new.cf_linear = nn.Linear(HIDDEN, 1)
    for p in old.parameters():
        nn.init.normal_(p, std=0.05)
    keep = [c for c in range(EXPECT_N_OUT) if c != CF]
    with torch.no_grad():
        new.node_data_extractor[0].load_state_dict(old.node_data_extractor[0].state_dict())
        new.node_data_extractor[1].weight.copy_(old.node_data_extractor[1].weight[keep])
        new.node_data_extractor[1].bias.copy_(old.node_data_extractor[1].bias[keep])
        new.cf_linear.weight.copy_(old.node_data_extractor[1].weight[CF:CF + 1])
        new.cf_linear.bias.copy_(old.node_data_extractor[1].bias[CF:CF + 1])
        new.cf_norm.load_state_dict(old.cf_norm.state_dict())
        new.cf_head.load_state_dict(old.cf_head.state_dict())
    x = torch.randn(40, HIDDEN)
    a = old.post_process(x, shapes_dst=None, keep_x_dst_sharded=True)
    b = new.post_process(x, shapes_dst=None, keep_x_dst_sharded=True)
    assert b.shape == (40, EXPECT_N_OUT)
    torch.testing.assert_close(a, b)
    print("head arithmetic : identical to CFHead, capacityfactor at channel", CF)

    weather_only = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, EXPECT_N_OUT - 1))
    new.node_data_extractor.load_state_dict(weather_only.state_dict(), strict=True)
    print("checkpoint load : weather-only extractor loads strictly")

    f = NewOutputPerStepMaskForecaster.__new__(NewOutputPerStepMaskForecaster)
    nn.Module.__init__(f)
    f.data_indices = SimpleNamespace(name_to_index={"msl": 0, "ws100": 1, "capacityfactor": 2})
    f._ckpt_model_name_to_index = {"msl": 0, "ws100": 1}
    assert f._ckpt_model_name_to_index is None
    try:
        f._ckpt_model_name_to_index = {"msl": 1, "ws100": 0}
    except AssertionError:
        print("variable check  : appended variable accepted, moved variable refused")
    else:
        raise AssertionError("a moved variable was accepted")
    print("PASSED")


if __name__ == "__main__":
    main()
