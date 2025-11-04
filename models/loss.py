import torch
import torch.nn as nn


def cross_entropy(class_weights: torch.Tensor = None):
    if class_weights is not None:
        loss = nn.CrossEntropyLoss(weight=class_weights)
    else:
        loss = nn.CrossEntropyLoss()
    return loss


def cross_entropy_wo_weight():
    return nn.CrossEntropyLoss()


def reconstruction_loss():
    loss = nn.MSELoss()
    return loss
