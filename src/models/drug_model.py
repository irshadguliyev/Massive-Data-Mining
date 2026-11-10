import torch.nn as nn

from .blocks import LinearBlock, ResBlock

class DrugModel(nn.Module):
    DROPOUT = 0.0

    def __init__(self, drug_dim,
            hidden_dim1=1024,
            hidden_dim2=512,
            dropout=0.0
        ):
        super().__init__()

        self.net = nn.Sequential(
            LinearBlock(drug_dim, hidden_dim1),
            LinearBlock(hidden_dim1, hidden_dim2),
            ResBlock(hidden_dim2),
            ResBlock(hidden_dim2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim2, 1)
        )

    def forward(self, drug):
        return self.net(drug)
