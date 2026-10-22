import os
import pickle
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from chembl_webresource_client.new_client import new_client
import pubchempy

class Drug(Dataset):
    RAW_PATH = 'data/raw/compounds.csv'
    GDSC_PATH = 'data/raw/GDSC2.xlsx'
    SAVE_TENSOR = 'data/processed/drug.pt'
    SAVE_MAP = 'data/processed/drug_map.pkl'

    @classmethod
    def load(cls):
        gdsc = pd.read_excel(cls.GDSC_PATH)
        gdsc_ids = set(gdsc['DRUG_ID'].values)
        df = pd.read_csv(cls.RAW_PATH, skiprows=1, header=None)
        values = df.values

        pk_map = {} # name -> id
        id_map = {} # id -> idx
        smiles_list = [] # idx -> smiles
        molecule_api = new_client.molecule
        for i, row in enumerate(values):
            id = row[0]
            if id not in gdsc_ids:
                continue
            names = [row[2]]
            try:
                names += list(map(str.strip, row[3].split(',')))
            except Exception as e:
                pass
            chembl_id = row[-2]
            inchi_key = row[-1]
            if names[0] in pk_map:
                id_map[id] = id_map[pk_map[names[0]]]
                continue

            try:
                res = molecule_api.filter(chembl_id=chembl_id).only(['molecule_structures'])[0]
                smiles = res['molecule_structures']['canonical_smiles']
            except Exception as e:
                compound = None
                for name in names:
                    compounds = pubchempy.get_compounds(name, 'name')
                    compound = next((c for c in compounds if c.inchikey == inchi_key), None)
                    if compound is not None:
                        break
                if compound is None:
                    print(f'{id}\t{chembl_id}\t{names}\t{inchi_key}\tcompounds found: {len(compounds)}')
                    continue
                smiles = compound.smiles

            pk_map[names[0]] = id
            id_map[id] = len(smiles_list)
            smiles_list.append(smiles)

        print(len(gdsc_ids), len(id_map), len(smiles_list))

        if not os.path.exists(cls.SAVE_TENSOR):
            os.makedirs(os.path.dirname(cls.SAVE_TENSOR), exist_ok=True)
        torch.save(smiles_list, cls.SAVE_TENSOR)

        if not os.path.exists(cls.SAVE_MAP):
            os.makedirs(os.path.dirname(cls.SAVE_MAP), exist_ok=True)
        with open(cls.SAVE_MAP, 'wb') as f:
            pickle.dump(id_map, f)

    def __init__(self):
        self.smiles_list = torch.load(self.SAVE_TENSOR)

    def __len__(self):
        return len(self.smiles_list)
        
    def __getitem__(self, idx):
        return self.smiles_list[idx]

if __name__ == '__main__':
    Drug.load()
