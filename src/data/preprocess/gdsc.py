import os
import json
import pandas as pd
import torch
from torch.utils.data import Dataset

class GDSC(Dataset):
    RAW_PATH = 'data/raw/GDSC2.xlsx'
    TPM_PATH = 'data/processed/cell_line_map.json'
    DRUG_PATH = 'data/processed/drug_map.json'
    QC_EXCLUDE_PATH = 'src/data/preprocess/qc_exclude.json'
    SAVE_PATH = 'data/processed/gdsc.pt'

    @classmethod
    def load(cls):
        gdsc = pd.read_excel(cls.RAW_PATH)
        cell_line_ids = gdsc['SANGER_MODEL_ID'].values
        drug_ids = gdsc['DRUG_ID'].values
        ic50_original = gdsc['LN_IC50'].values

        cell_line_map = json.load(open(cls.TPM_PATH))
        drug_map = json.load(open(cls.DRUG_PATH))

        # QC exclusions (see qc_exclude.json): their rows are dropped, but the feature tensors keep every index
        qc = json.load(open(cls.QC_EXCLUDE_PATH))
        for entry in qc['cell_lines']:
            assert cell_line_map[entry['sanger_model_id']] == entry['cell_line_idx'], entry
        for entry in qc['drugs']:
            assert drug_map[entry['drug_id']] == entry['drug_idx'], entry
        excluded_cell_lines = {entry['sanger_model_id'] for entry in qc['cell_lines']}
        excluded_drugs = {entry['drug_id'] for entry in qc['drugs']}
        n_excluded = 0

        cell_lines = []
        drugs = []
        ic50 = []
        for cell_line_id, drug_id, ic50_value in zip(cell_line_ids, drug_ids, ic50_original):
            try:
                cell_line = cell_line_map[str(cell_line_id)]
                drug = drug_map[str(drug_id)]
            except KeyError:
                continue
            if str(cell_line_id) in excluded_cell_lines or str(drug_id) in excluded_drugs:
                n_excluded += 1
                continue
            cell_lines.append(cell_line)
            drugs.append(drug)
            ic50.append(float(ic50_value))

        if not os.path.exists(cls.SAVE_PATH):
            os.makedirs(os.path.dirname(cls.SAVE_PATH), exist_ok=True)
        torch.save([cell_lines, drugs, ic50], cls.SAVE_PATH)

        print(len(ic50_original), len(ic50), f'({n_excluded} QC-excluded rows dropped)')

    def __init__(self):
        data = torch.load(self.SAVE_PATH)
        self.cell_lines = data[0]
        self.drugs = data[1]
        self.ic50 = data[2]

    def __len__(self):
        return len(self.ic50)
        
    def __getitem__(self, idx):
        return self.cell_lines[idx], self.drugs[idx], self.ic50[idx]

if __name__ == '__main__':
    GDSC.load()
