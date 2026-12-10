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

        # first convolutonal layer
        self.convolutional_layer_one = nn.Conv2d(
            in_channels = 3,
            out_channels = 96,
            kernel_size = 11,
            stride = 4,
            padding = 0
        )

        # second convolutional layer
        self.convolutional_layer_two = nn.Conv2d(
            in_channels = 96,
            out_channels = 256,
            kernel_size = 5,
            stride = 1,
            padding = 2
        )

        # third convolutional layer 
        self.convolutional_layer_three = nn.Conv2d(
            in_channels = 256,
            out_channels = 384,
            kernel_size = 3,
            stride = 1,
            padding = 1 
        )

        # fourth convolutional layer
        self.convolutional_layer_four = nn.Conv2d(
            in_channels = 384,
            out_channels = 384,
            kernel_size = 3,
            stride = 1,
            padding = 1
        )

        # fifth convolutional layer
        self.convolutional_layer_five = nn.Conv2d(
            in_channels = 384,
            out_channels = 256,
            kernel_size = 3,
            stride = 1,
            padding = 1
        )

        # pooling layer
        self.pooling = nn.MaxPool2d(
            kernel_size = 3,
            stride = 2
        )

    # forward propagation
    def forward(self, x):
        ...