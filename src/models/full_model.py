import torch.nn as nn

from .blocks import LinearBlock, ResBlock

class FullModel(nn.Module):
    DROPOUT = 0.2

    def __init__(self, cell_dim, drug_dim,
            latent_dim=256,
            final_hidden_dim=512,
            cell_hidden_dim=512,
            drug_hidden_dim=1024
        ):
        super().__init__()
        
        self.cell_net = nn.Sequential(
            LinearBlock(cell_dim, cell_hidden_dim),
            ResBlock(cell_hidden_dim, cell_hidden_dim),
            nn.Dropout(self.DROPOUT),
            nn.Linear(cell_hidden_dim, latent_dim)
        )

        self.drug_net = nn.Sequential(
            LinearBlock(drug_dim, drug_hidden_dim),
            ResBlock(drug_hidden_dim, drug_hidden_dim),
            nn.Dropout(self.DROPOUT),
            nn.Linear(drug_hidden_dim, latent_dim)
        )

        self.net = nn.Sequential(
            LinearBlock(latent_dim, final_hidden_dim),
            ResBlock(final_hidden_dim, final_hidden_dim),
            nn.Dropout(self.DROPOUT),
            nn.Linear(final_hidden_dim, 1)
        )

    def forward(self, cell, drug):
        cell_latent = self.cell_net(cell)
        drug_latent = self.drug_net(drug)
        latent = cell_latent + drug_latent
        return self.net(latent)
