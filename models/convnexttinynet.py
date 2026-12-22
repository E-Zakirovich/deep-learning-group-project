"""
convnexttinynet.py
~~~~~~~~~~~~~~~~~~

ConvNeXt-Tiny (Liu et al., 2022), written from scratch in PyTorch.

The idea: take a ResNet and modernise it with tricks from Vision Transformers,
while still using only convolutions:
  * 7x7 depthwise convolutions, so every layer sees a larger area
  * an inverted bottleneck: channels go dim -> 4*dim -> dim
  * LayerNorm instead of BatchNorm, GELU instead of ReLU
  * only one norm and one activation per block
"""

import torch
from torch import nn


class ConvNeXtBlock(nn.Module):
    """7x7 depthwise conv -> LayerNorm -> expand 4x -> GELU -> shrink, plus a skip."""

    def __init__(self, dim, drop_prob=0.0):
        super().__init__()
        # groups=dim makes it depthwise: each channel gets its own 7x7 filter
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)

        # a Linear on the last axis does the same job as a 1x1 convolution
        self.expand = nn.Linear(dim, 4 * dim)
        self.gelu = nn.GELU()
        self.shrink = nn.Linear(4 * dim, dim)

        # layer scale: one learnable weight per channel, starts almost at zero
        # so that every block begins close to "do nothing"
        self.layer_scale = nn.Parameter(torch.full((dim, 1, 1), 1e-6))
        self.drop_prob = drop_prob

    def drop_path(self, x):
        """Randomly skip the whole block for some images (only while training)."""
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        mask = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < keep_prob
        # dividing by keep_prob keeps the average output the same as in eval mode
        return x * mask / keep_prob

    def forward(self, x):
        identity = x

        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)       # (N, C, H, W) -> (N, H, W, C) for LayerNorm
        x = self.norm(x)
        x = self.shrink(self.gelu(self.expand(x)))
        x = x.permute(0, 3, 1, 2)       # back to (N, C, H, W)

        return identity + self.drop_path(self.layer_scale * x)
