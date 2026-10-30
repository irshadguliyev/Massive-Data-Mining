import torch.nn as nn

from .blocks import LinearBlock, ResBlock

class DrugModel(nn.Module):
    DROPOUT = 0.2

    def __init__(self, drug_dim,
            hidden_dim=256,
        ):
        super().__init__()

        self.net = nn.Sequential(
            LinearBlock(drug_dim, hidden_dim),
            ResBlock(hidden_dim, hidden_dim),
            ResBlock(hidden_dim, hidden_dim),
            ResBlock(hidden_dim, hidden_dim),
            nn.Dropout(self.DROPOUT),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, drug):
        return self.net(drug)
