"""Does the detached power head keep the power gradient out of the shared model?

A stand-in "trunk" (one Linear) produces the decoder latent x_dst, then the real post_process of
each head class reads it. Checked, for the detached head:
  1. a power-only loss gives the trunk and the shared extractor exactly zero gradient, the private
     head a non-zero one;
  2. a weather-only loss trains the trunk and leaves the private head untouched;
  3. every weather channel is identical to the plain extractor's output.
And, for the original CFHead class, that a power-only loss DOES reach the trunk -- so the test
can see a leak when there is one.

Run where training runs, from the repo root:
    PYTHONPATH=training python tests/test_detached_head.py
"""

import torch
from torch import nn

from cf_head import (CF_HIDDEN, EXPECT_N_OUT, CFHeadGraphTransformerBackwardMapper,
                     DetachedCFHeadGraphTransformerBackwardMapper, detached_head)

HIDDEN, CF = 512, 54


def build(cls):
    m = cls.__new__(cls)
    nn.Module.__init__(m)
    m.out_channels_dst, m.hidden_dim, m.cf_index = EXPECT_N_OUT, HIDDEN, CF
    m.node_data_extractor = nn.Sequential(nn.LayerNorm(HIDDEN), nn.Linear(HIDDEN, EXPECT_N_OUT))
    if cls is DetachedCFHeadGraphTransformerBackwardMapper:
        m.det_norm, m.det_head = detached_head(HIDDEN, 256)
    else:
        m.cf_norm = nn.LayerNorm(HIDDEN)
        m.cf_head = nn.Sequential(nn.Linear(HIDDEN, CF_HIDDEN), nn.GELU(), nn.Linear(CF_HIDDEN, 1))
    return m


def grads(*modules):
    return [p.grad for mod in modules for p in mod.parameters()]


def zero(gs):
    return all(g is None or torch.count_nonzero(g) == 0 for g in gs)


def run(cls, channels):
    torch.manual_seed(0)
    trunk, head = nn.Linear(32, HIDDEN), build(cls)
    x = trunk(torch.randn(40, 32))
    out = head.post_process(x, shapes_dst=None, keep_x_dst_sharded=True)
    out[:, channels].pow(2).sum().backward()
    return trunk, head, out, x


def main():
    weather = [c for c in range(EXPECT_N_OUT) if c != CF]

    trunk, head, _, _ = run(DetachedCFHeadGraphTransformerBackwardMapper, [CF])
    assert zero(grads(trunk)), "power gradient reached the trunk"
    assert zero(grads(head.node_data_extractor)), "power gradient reached the shared extractor"
    assert not zero(grads(head.det_head)), "the private head got no power gradient"
    print("detached, power loss : trunk 0, shared extractor 0, private head > 0")

    trunk, head, out, x = run(DetachedCFHeadGraphTransformerBackwardMapper, weather)
    assert not zero(grads(trunk)), "weather gradient did not reach the trunk"
    assert zero(grads(head.det_norm, head.det_head)), "weather gradient reached the private head"
    print("detached, weather loss: trunk > 0, private head 0")

    torch.testing.assert_close(out[:, weather].detach(), head.node_data_extractor(x)[:, weather].detach())
    print("detached, forward     : weather channels identical to the extractor's")

    trunk, head, _, _ = run(CFHeadGraphTransformerBackwardMapper, [CF])
    assert not zero(grads(trunk)), "the original head should leak into the trunk"
    print("original, power loss  : trunk > 0  (the leak the detached head removes)")
    print("PASSED")


if __name__ == "__main__":
    main()
