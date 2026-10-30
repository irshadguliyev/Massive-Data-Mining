import torch.nn as nn

from .blocks import LinearBlock, ResBlock

class CellModel(nn.Module):
    DROPOUT = 0.2

    def __init__(self, cell_dim,
            hidden_dim=256,
        ):
        super().__init__()

        self.net = nn.Sequential(
            LinearBlock(cell_dim, hidden_dim),
            ResBlock(hidden_dim, hidden_dim),
            ResBlock(hidden_dim, hidden_dim),
            ResBlock(hidden_dim, hidden_dim),
            nn.Dropout(self.DROPOUT),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, cell):
        return self.net(cell)
