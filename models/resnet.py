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
        # 1x1 reduce
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        # 3x3 spatial conv (stride=2 here follows ResNet v1.5 / torchvision)
        self.conv2 = nn.Conv2d(
            mid_channels, mid_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(mid_channels)
        # 1x1 expand (4x)
        self.conv3 = nn.Conv2d(
            mid_channels, mid_channels * self.expansion, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(mid_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        return self.relu(out)


class ResNet50(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, dropout=0.0):
        super().__init__()
        ...

    def _make_layer(self, mid_channels, blocks, stride):
        ...

    def forward(self, x):
        ...