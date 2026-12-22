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


class LayerNorm2d(nn.LayerNorm):
    """LayerNorm for (N, C, H, W) tensors, used between the stages."""

    def forward(self, x):
        x = super().forward(x.permute(0, 2, 3, 1))
        return x.permute(0, 3, 1, 2)


class ConvNeXtTiny(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, drop_path=0.1):
        super().__init__()
        depths = [3, 3, 9, 3]
        dims = [96, 192, 384, 768]

        # stem: cuts the image into 4x4 patches, 224x224 -> 56x56
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, dims[0], kernel_size=4, stride=4),
            LayerNorm2d(dims[0], eps=1e-6),
        )

        # the chance of skipping a block grows from 0 to drop_path with depth
        drop_probs = torch.linspace(0, drop_path, sum(depths)).tolist()

        # 4 stages: 56x56 -> 28x28 -> 14x14 -> 7x7
        self.stage1 = self._make_stage(dims[0], drop_probs[0:3])
        self.downsample1 = self._make_downsample(dims[0], dims[1])
        self.stage2 = self._make_stage(dims[1], drop_probs[3:6])
        self.downsample2 = self._make_downsample(dims[1], dims[2])
        self.stage3 = self._make_stage(dims[2], drop_probs[6:15])
        self.downsample3 = self._make_downsample(dims[2], dims[3])
        self.stage4 = self._make_stage(dims[3], drop_probs[15:18])

        # classifier head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.norm = nn.LayerNorm(dims[3], eps=1e-6)
        self.fc = nn.Linear(dims[3], num_classes)

        self._init_weights()

    def _make_stage(self, dim, drop_probs):
        # one block for every drop probability in the list
        return nn.Sequential(*[ConvNeXtBlock(dim, p) for p in drop_probs])

    def _make_downsample(self, in_dim, out_dim):
        # halves the height and width, and doubles the channels
        return nn.Sequential(
            LayerNorm2d(in_dim, eps=1e-6),
            nn.Conv2d(in_dim, out_dim, kernel_size=2, stride=2),
        )

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.trunc_normal_(module.weight, std=0.02)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.stem(x)

        x = self.stage1(x)
        x = self.stage2(self.downsample1(x))
        x = self.stage3(self.downsample2(x))
        x = self.stage4(self.downsample3(x))

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc(self.norm(x))  # raw logits for nn.CrossEntropyLoss
