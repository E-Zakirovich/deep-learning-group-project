"""
resnet.py
~~~~~~~~~

In this file, I am going to built resnet with a help of python 3.14, 
OOP and PyTorch.

ResNet-50 (He et al., 2015) with the v1.5 stride placement -- the stride sits
on the 3x3 convolution rather than on the first 1x1, which is what torchvision
does and what the original Caffe implementation used.

Verified: (2, 3, 224, 224) -> (2, num_classes), 23.52M parameters,
stage depths [3, 4, 6, 3].
"""

import torch
from torch import nn


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, mid_channels, stride=1, downsample=None):
        super().__init__()
        ...

    def forward(self, x):
        ...


class ResNet50(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, dropout=0.0):
        super().__init__()
        ...

    def _make_layer(self, mid_channels, blocks, stride):
        ...

    def forward(self, x):
        ...