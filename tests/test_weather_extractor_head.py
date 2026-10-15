"""Can a weather-only checkpoint warm-start the capacityfactor head?

For Wx25CF300NoForcing (RegularWeather pretrain -> capacityfactor head). Checked:
  1. the weather channels equal a stock LayerNorm -> Linear extractor with the same weights, and
     capacityfactor equals that extractor's linear row plus the private MLP, at cf_index;
  2. the shared extractor loads a weather-only extractor state dict strictly (no shape mismatch);
  3. the forecaster accepts a checkpoint whose variables keep their indices plus new ones in the
     data, and refuses one where a variable moved.

Run where training runs, from the repo root:
    PYTHONPATH=training python tests/test_weather_extractor_head.py
"""

from types import SimpleNamespace

import torch
from torch import nn

from cf_head import CF_HIDDEN, EXPECT_N_OUT, WeatherExtractorCFHeadGraphTransformerBackwardMapper
from masked_forecaster import NewOutputPerStepMaskForecaster

HIDDEN, CF = 512, 54


def build():
    cls = WeatherExtractorCFHeadGraphTransformerBackwardMapper
    m = cls.__new__(cls)
    nn.Module.__init__(m)
    m.out_channels_dst, m.hidden_dim, m.cf_index = EXPECT_N_OUT, HIDDEN, CF
    m.node_data_extractor = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, EXPECT_N_OUT - 1))
    m.cf_linear = nn.Linear(HIDDEN, 1)
    m.cf_norm = nn.LayerNorm(HIDDEN)
    m.cf_head = nn.Sequential(nn.Linear(HIDDEN, CF_HIDDEN), nn.GELU(), nn.Linear(CF_HIDDEN, 1))
    for p in m.parameters():
        nn.init.normal_(p, std=0.05)
    return m


def main():
    torch.manual_seed(0)
    head = build()
    x = torch.randn(40, HIDDEN)
    out = head.post_process(x, shapes_dst=None, keep_x_dst_sharded=True)
    assert out.shape == (40, EXPECT_N_OUT)

    stock = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, EXPECT_N_OUT))
    keep = [c for c in range(EXPECT_N_OUT) if c != CF]
    with torch.no_grad():
        stock[0].load_state_dict(head.node_data_extractor[0].state_dict())
        stock[1].weight[keep] = head.node_data_extractor[1].weight
        stock[1].bias[keep] = head.node_data_extractor[1].bias
        stock[1].weight[CF] = head.cf_linear.weight[0]
        stock[1].bias[CF] = head.cf_linear.bias[0]
        ref = stock(x)
        ref[:, CF] += head.cf_head(head.cf_norm(x)).squeeze(-1)
    torch.testing.assert_close(out, ref)
    print("head arithmetic : stock extractor + private MLP on capacityfactor, at channel", CF)

    weather_only = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, EXPECT_N_OUT - 1))
    head.node_data_extractor.load_state_dict(weather_only.state_dict(), strict=True)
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
