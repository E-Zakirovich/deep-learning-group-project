"""
googlenet.py
~~~~~~~~~~~~

In this file, I am going to built googlenet with a help of python 3.14, 
OOP and PyTorch.

GoogLeNet / Inception v1 (Szegedy et al., 2014).

The idea: instead of committing to one kernel size per layer, run 1x1, 3x3 and
5x5 convolutions *in parallel* on the same input and concatenate the results.
The 1x1 convolutions before the 3x3 and 5x5 branches are "reduction" layers --
they shrink the channel count so the expensive convolutions stay affordable.

    input
      |-- 1x1 conv ---------------------------|
      |-- 1x1 conv -> 3x3 conv ---------------|--> concat -> output
      |-- 1x1 conv -> 5x5 conv ---------------|
      |-- 3x3 maxpool -> 1x1 conv ------------|

Two auxiliary classifiers branch off after 4a and 4d. They existed to push
gradient into the middle of what was then a very deep network; modern training
mostly does not need them, so they are OFF by default and forward() returns a
single logits tensor. Pass aux_logits=True to get a tuple of three.
"""

import torch
from torch import nn
from torch.nn import functional as F


class BasicConv2d(nn.Module):
    """conv -> batchnorm -> relu, the unit every branch is built from."""

    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)


class Inception(nn.Module):
    """One Inception block: four parallel branches, concatenated on channels."""

    def __init__(self, in_channels, ch1x1, ch3x3red, ch3x3,
                 ch5x5red, ch5x5, pool_proj):
        super().__init__()

        # branch 1: a single 1x1 convolution
        self.branch1 = BasicConv2d(in_channels, ch1x1, kernel_size=1)

        # branch 2: 1x1 reduce, then 3x3
        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels, ch3x3red, kernel_size=1),
            BasicConv2d(ch3x3red, ch3x3, kernel_size=3, padding=1),
        )

        # branch 3: 1x1 reduce, then 5x5
        self.branch3 = nn.Sequential(
            BasicConv2d(in_channels, ch5x5red, kernel_size=1),
            BasicConv2d(ch5x5red, ch5x5, kernel_size=5, padding=2),
        )

        # branch 4: max pooling, then 1x1 to compress the pooled channels
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            BasicConv2d(in_channels, pool_proj, kernel_size=1),
        )

    def forward(self, x):
        return torch.cat(
            [self.branch1(x), self.branch2(x), self.branch3(x), self.branch4(x)],
            dim=1,
        )

class InceptionAux(nn.Module):
    """Small classifier attached to the middle of the network."""

    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.conv0 = BasicConv2d(in_channels, 128, kernel_size=1)
        self.conv1 = BasicConv2d(128, 768, kernel_size=5)
        self.conv1.stddev = 0.01
        self.fc = nn.Linear(768, num_classes)
        self.fc.stddev = 0.001

    def forward(self, x):
        # the original used avg_pool 5x5/3 then a 5x5 conv, which only lines up
        # by luck at one exact input size; adaptive pooling makes it work for any
        x = F.adaptive_avg_pool2d(x, (5, 5))
        x = self.conv0(x)
        x = self.conv1(x)
        x = torch.flatten(x, 1)
        return self.fc(x)

class GoogLeNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=2, aux_logits=False, dropout=0.4):
        super().__init__()

    def _init_weights(self):
        ...

    def forward(self, x):
        ...