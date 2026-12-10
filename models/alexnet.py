"""
alexnet.py
~~~~~~~~~

In this file, I am going to built alexnet with a help of python 3.14, 
OOP and PyTorch.

AlexNet (Krizhevsky et al., 2012).

Differences from the paper, on purpose:
  * an AdaptiveAvgPool2d((6, 6)) sits before the classifier, so any input
    from 128x128 up to 224x224 (and beyond) produces the 6x6x256 = 9216
    vector the first fully connected layer expects. Without it the net only
    works at exactly 227x227.
  * no Local Response Normalisation (deprecated in modern PyTorch; BatchNorm
    would be the usual replacement).
"""

from torch import nn

class AlexNet(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

    # forward propagation
    def forward(self, x):
        ...