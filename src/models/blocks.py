import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    ACTIVATION = nn.LeakyReLU

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.block = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.BatchNorm1d(out_features),
            self.ACTIVATION(),
            nn.Linear(out_features, out_features),
            nn.BatchNorm1d(out_features)
        )

        self.activation = self.ACTIVATION()

    def forward(self, x):
        return self.activation(self.block(x) + x)

class LinearBlock(nn.Module):
    ACTIVATION = nn.LeakyReLU

    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.block = nn.Sequential(
            nn.Linear(in_features, out_features),
            nn.BatchNorm1d(out_features),
            self.ACTIVATION()
        )

    def forward(self, x):
        return self.block(x)
