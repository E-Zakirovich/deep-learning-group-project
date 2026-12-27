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
        # with 3 classes: 0 -> [1, 0, 0], 1 -> [0, 1, 0], 2 -> [0, 0, 1]
        table = torch.eye(self.num_classes, device=labels.device)
        return table[labels]

    def log_softmax(self, logits):
        """Turn the raw outputs of the model into log-probabilities."""
        # exp() of a big number is infinity, so the biggest output is moved
        # to 0 first. This does not change the probabilities.
        biggest = logits.max(dim=1, keepdim=True).values
        shifted = logits - biggest

        sum_of_exp = shifted.exp().sum(dim=1, keepdim=True)
        return shifted - sum_of_exp.log()

    def forward(self, logits, labels):
        """Return the average error of the batch as one number."""
        targets = self.one_hot(labels)
        log_probabilities = self.log_softmax(logits)

        # the 0s in the targets remove the wrong classes, so only the
        # probability of the correct class is left
        errors = -(targets * log_probabilities).sum(dim=1)
        return errors.mean()
