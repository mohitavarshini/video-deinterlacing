"""Phase 4 / 6 - deinterlacing networks.

DeinterlaceNet is a residual CNN with dilated convolutions:

  * it starts from the linear (line-averaging) estimate of the field, so the
    network only has to learn a correction (residual learning);
  * known rows are always copied from the input, so the network can only
    change the missing rows;
  * dilated residual blocks give a large receptive field cheaply.

Two input modes (same architecture, different first layer):

  single   : [I_k, known]                  ->  4 channels
             I_k contains both fields of one interlaced frame, so even this
             model sees two time instants - but no wider temporal context.
  temporal : [I_{k-1}, I_k, I_{k+1}, known] -> 10 channels
             adds the previous AND next interlaced frames (early fusion).
             It uses information from both temporal directions, but it is NOT
             the recurrent bidirectional propagation / flow-guided refinement
             of the base paper and must not be described as such.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import MODEL_INPUT_CHANNELS


def linear_field_interp(cur: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
    """Fill missing rows with the average of the rows above and below.
    Reflect padding guarantees the neighbours of a border row are known rows."""
    p = F.pad(cur, (0, 0, 1, 1), mode="reflect")
    lin = 0.5 * (p[:, :, :-2] + p[:, :, 2:])
    return known * cur + (1.0 - known) * lin


class ResBlock(nn.Module):
    def __init__(self, ch: int, dilation: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=dilation, dilation=dilation),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1),
        )

    def forward(self, x):
        return x + self.body(x)


class DeinterlaceNet(nn.Module):
    def __init__(self, in_ch: int = 4, features: int = 48, n_blocks: int = 8):
        super().__init__()
        dilations = [1, 2, 4, 1]
        self.head = nn.Sequential(nn.Conv2d(in_ch, features, 3, padding=1), nn.LeakyReLU(0.1, inplace=True))
        self.body = nn.Sequential(*[ResBlock(features, dilations[i % len(dilations)]) for i in range(n_blocks)])
        self.tail = nn.Conv2d(features, 3, 3, padding=1)
        nn.init.zeros_(self.tail.weight)   # starts as the linear baseline exactly
        nn.init.zeros_(self.tail.bias)

    def forward(self, inp: torch.Tensor, cur: torch.Tensor, known: torch.Tensor) -> torch.Tensor:
        base = linear_field_interp(cur, known)
        feat = self.head(inp)
        res = self.tail(self.body(feat) + feat)
        out = base + res
        return known * cur + (1.0 - known) * out


def build_model(mode: str = "single", features: int = 48, n_blocks: int = 8) -> DeinterlaceNet:
    return DeinterlaceNet(MODEL_INPUT_CHANNELS[mode], features, n_blocks)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
