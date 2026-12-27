"""
loss.py
~~~~~~~

This function is used to calculate the error of the model.

Loss: categorical cross-entropy.
"""

import torch
from torch import nn


class CategoricalCrossEntropyLoss(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.num_classes = num_classes

    def one_hot(self, labels):
        """Turn the class numbers into rows of 0s with a single 1."""
        raise NotImplementedError

    def log_softmax(self, logits):
        """Turn the raw outputs of the model into log-probabilities."""
        raise NotImplementedError

    def forward(self, logits, labels):
        """Return the average error of the batch as one number."""
        raise NotImplementedError
