import os
import json
import numpy as np
import torch
from torch.utils.data import Dataset
from rdkit.Chem import rdFingerprintGenerator, MolFromSmiles
from rdkit.DataStructs import ConvertToNumpyArray

class Fingerprint(Dataset):
    RAW_PATH = 'data/processed/drug.json'
    SAVE_TENSOR = 'data/processed/fingerprint.pt'

    @classmethod
    def load(cls):
        with open(cls.RAW_PATH, 'r') as f:
            smiles_list = json.load(f)
        fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(radius=3, includeChirality=True)
        fingerprints = []
        for smiles in smiles_list:
            molecule = MolFromSmiles(smiles)
            fp = fingerprint_generator.GetFingerprint(molecule)
            np_fp = np.zeros((fp.GetNumBits(),), dtype=np.float32)
            ConvertToNumpyArray(fp, np_fp)
            torch_fp = torch.from_numpy(np_fp)
            fingerprints.append(torch_fp)
        
        fingerprints = torch.stack(fingerprints)
        if not os.path.exists(os.path.dirname(cls.SAVE_TENSOR)):
            os.makedirs(os.path.dirname(cls.SAVE_TENSOR))
        torch.save(fingerprints, cls.SAVE_TENSOR)

    def __init__(self):
        self.tensor = torch.load(self.SAVE_TENSOR)

    def __len__(self):
        return self.tensor.size(0)
        
    def __getitem__(self, idx):
        return self.tensor[idx]

if __name__ == '__main__':
    Fingerprint.load()
