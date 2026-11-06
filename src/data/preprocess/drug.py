import os
import json
import time
import pandas as pd
from torch.utils.data import Dataset
from chembl_webresource_client.new_client import new_client
import pubchempy
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog('rdApp.*')

class Drug(Dataset):
    RAW_PATH = 'data/raw/compounds.csv'
    GDSC_PATH = 'data/raw/GDSC2.xlsx'
    SAVE_LIST = 'data/processed/drug.json'
    SAVE_MAP = 'data/processed/drug_map.json'
    OVERRIDES_PATH = 'src/data/preprocess/smiles_overrides.json'

    @staticmethod
    def get_compounds(identifier, namespace):
        """pubchempy.get_compounds, throttled below PubChem's 5 requests/s and retried on 429/503."""
        for attempt in range(6):
            time.sleep(0.25)
            try:
                return pubchempy.get_compounds(identifier, namespace)
            except pubchempy.PubChemHTTPError as e:
                if e.code not in (429, 503):
                    raise
                time.sleep(2 ** attempt)
        return pubchempy.get_compounds(identifier, namespace)

    @staticmethod
    def skeleton(smiles):
        """InChIKey connectivity block of the largest fragment's canonical tautomer: ignores salts, tautomers, stereo."""
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return None
        mol = max(Chem.GetMolFrags(mol, asMols=True), key=lambda m: m.GetNumHeavyAtoms())
        return Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(mol))[:14]

    @classmethod
    def check(cls, id, name, chembl_id, smiles, inchi_key):
        """Warn when the looked-up structure is not the molecule compounds.csv's INCHI_KEY describes."""
        if not isinstance(inchi_key, str):
            return
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None and Chem.MolToInchiKey(mol)[:14] == inchi_key[:14]:
            return
        try:
            reference = cls.get_compounds(inchi_key, 'inchikey')
        except Exception as e:
            reference = []
        if reference and cls.skeleton(reference[0].smiles) == cls.skeleton(smiles):
            return
        found = f'PubChem CID {reference[0].cid} {reference[0].molecular_formula}' if reference else 'not found on PubChem'
        print(f'WARNING {id} {name}: structure from {chembl_id} does not match compounds.csv INCHI_KEY {inchi_key} ({found})')

    @classmethod
    def load(cls):
        gdsc = pd.read_excel(cls.GDSC_PATH)
        gdsc_ids = set(gdsc['DRUG_ID'].values)
        df = pd.read_csv(cls.RAW_PATH, skiprows=1, header=None)
        values = df.values

        with open(cls.OVERRIDES_PATH, 'r') as f:
            overrides = json.load(f) # DRUG_ID -> {smiles, source, reason}

        pk_map = {} # name -> id
        id_map = {} # id -> idx
        smiles_list = [] # idx -> smiles
        molecule_api = new_client.molecule
        for i, row in enumerate(values):
            print(f'{i+1}/{len(values)}', end='\r')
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

            if str(id) in overrides:
                smiles = overrides[str(id)]['smiles']
            else:
                try:
                    res = molecule_api.filter(chembl_id=chembl_id).only(['molecule_structures'])[0]
                    smiles = res['molecule_structures']['canonical_smiles']
                except Exception as e:
                    compound = None
                    for name in names:
                        compounds = cls.get_compounds(name, 'name')
                        compound = next((c for c in compounds if c.inchikey == inchi_key), None)
                        if compound is not None:
                            break
                    if compound is None:
                        print(f'{id}\t{chembl_id}\t{names}\t{inchi_key}\tcompounds found: {len(compounds)}')
                        continue
                    smiles = compound.smiles
                cls.check(id, names[0], chembl_id, smiles, inchi_key)

            pk_map[names[0]] = id
            id_map[id] = len(smiles_list)
            smiles_list.append(smiles)

        print(len(gdsc_ids), len(id_map), len(smiles_list))

        if not os.path.exists(cls.SAVE_LIST):
            os.makedirs(os.path.dirname(cls.SAVE_LIST), exist_ok=True)
        with open(cls.SAVE_LIST, 'w') as f:
            json.dump(smiles_list, f)

        if not os.path.exists(cls.SAVE_MAP):
            os.makedirs(os.path.dirname(cls.SAVE_MAP), exist_ok=True)
        with open(cls.SAVE_MAP, 'w') as f:
            json.dump(id_map, f)

    def __init__(self):
        with open(self.SAVE_LIST, 'r') as f:
            self.smiles_list = json.load(f)
        
        with open(self.SAVE_MAP, 'r') as f:
            self.id_map = json.load(f)

    def __len__(self):
        return len(self.smiles_list)
        
    def __getitem__(self, idx):
        return self.smiles_list[idx]

    def get_by_id(self, id_value):
        idx = self.id_map[id_value]
        return self.smiles_list[idx]

if __name__ == '__main__':
    Drug.load()
