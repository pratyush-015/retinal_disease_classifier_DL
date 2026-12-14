"""Residual CNN with a logit head that admits exact class activation maps."""

import torch
from torch import nn


def conv_norm(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout)
    )


class Residual(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.path = nn.Sequential(
            conv_norm(cin, cout, stride), nn.ReLU(), conv_norm(cout, cout)
        )
        self.shortcut = (
            nn.Identity()
            if cin == cout and stride == 1
            else nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
            )
        )

    def forward(self, x):
        return torch.relu(self.path(x) + self.shortcut(x))


class RetinalCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_norm(1, 12, 2),
            nn.ReLU(),
            Residual(12, 24, 2),
            Residual(24, 40, 2),
            Residual(40, 56, 1),
        )
        self.head = nn.Conv2d(56, 4, 1)

    def forward(self, image):
        maps = self.head(self.features(image))
        return maps.mean(dim=(2, 3)), maps
