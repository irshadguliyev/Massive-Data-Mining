import torch.nn as nn

from .blocks import LinearBlock, ResBlock

class CellModel(nn.Module):
    DROPOUT = 0.0

    def __init__(self, cell_dim,
            hidden_dim1=1024,
            hidden_dim2=512,
            dropout=0.0
        ):
        super().__init__()

        self.net = nn.Sequential(
            LinearBlock(cell_dim, hidden_dim1),
            LinearBlock(hidden_dim1, hidden_dim2),
            ResBlock(hidden_dim2),
            ResBlock(hidden_dim2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim2, 1)
        )

    def forward(self, cell):
        return self.net(cell)
