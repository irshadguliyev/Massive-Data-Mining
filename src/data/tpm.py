import pandas as pd
import torch
import os
from torch.utils.data import Dataset

class TPM(Dataset):
    RAW_PATH = 'data/raw/rnaseq_merged_rsem_tpm.csv'
    SAVE_PATH = 'data/processed/tpm.pt'

    R_OFFSET = 4
    C_OFFSET = 3

    @classmethod
    def load(cls):
        return torch.load(cls.SAVE_PATH)
    
    def __init__(self):
        df = pd.read_csv(self.RAW_PATH, skiprows=self.R_OFFSET, header=None)
        values = df.iloc[:, self.C_OFFSET:].values
        self.tensor = torch.tensor(values, dtype=torch.float32).contiguous()
        
    def __len__(self):
        return self.tensor.size(0)
        
    def __getitem__(self, idx):
        return self.tensor[idx]

if __name__ == '__main__':
    dataset = TPM()
    if not os.path.exists(dataset.SAVE_PATH):
        os.makedirs(os.path.dirname(dataset.SAVE_PATH), exist_ok=True)
    torch.save(dataset.tensor, dataset.SAVE_PATH)
