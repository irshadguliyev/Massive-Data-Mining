import os
import json
import pandas as pd
import torch
from torch.utils.data import Dataset

class TPM(Dataset):
    RAW_PATH = 'data/raw/rnaseq_merged_rsem_tpm.csv'
    SAVE_TENSOR = 'data/processed/tpm.pt'
    SAVE_MAP = 'data/processed/cell_line_map.json'
    SAVE_GENES = 'data/processed/tpm_genes.json'

    @classmethod
    def load(cls):
        df = pd.read_csv(cls.RAW_PATH, skiprows=4, header=None)
        values = df.iloc[:, 3:].values
        genes = df.iloc[:, :3].values

        header = pd.read_csv(cls.RAW_PATH, nrows=1, header=None)
        id_values = header.iloc[0, 3:].values

        # cell lines x genes; keep only genes measured in every cell line (the merged file has NaN for genes
        # one source, Broad or Sanger, did not quantify). Values are copied unchanged: the raw file is already
        # log2(TPM + 1), so tpm.pt is too and must not be log-transformed again.
        tensor = torch.tensor(values, dtype=torch.float32).T
        complete = torch.isfinite(tensor).all(dim=0)
        tensor = tensor[:, complete].contiguous()
        if not os.path.exists(cls.SAVE_TENSOR):
            os.makedirs(os.path.dirname(cls.SAVE_TENSOR), exist_ok=True)
        torch.save(tensor, cls.SAVE_TENSOR)

        kept = [{'gene_id': gene_id, 'ensembl_gene_id': ensembl_id, 'gene_symbol': symbol}
                for (symbol, ensembl_id, gene_id), keep in zip(genes, complete.tolist()) if keep]
        with open(cls.SAVE_GENES, 'w') as f:
            json.dump(kept, f)

        ids = {id_value: i for i, id_value in enumerate(id_values)}
        if not os.path.exists(cls.SAVE_MAP):
            os.makedirs(os.path.dirname(cls.SAVE_MAP), exist_ok=True)
        with open(cls.SAVE_MAP, 'w') as f:
            json.dump(ids, f)

        print(tensor.shape, f'{int(complete.sum())} of {complete.numel()} genes kept')

    def __init__(self):
        self.tensor = torch.load(self.SAVE_TENSOR)
        with open(self.SAVE_MAP, 'r') as f:
            self.id_map = json.load(f)

    def __len__(self):
        return self.tensor.size(0)

    def __getitem__(self, idx):
        return self.tensor[idx]

    def get_by_id(self, id_value):
        idx = self.id_map[id_value]
        return self.tensor[idx]

if __name__ == '__main__':
    TPM.load()
