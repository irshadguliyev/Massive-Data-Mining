import torch
from torch.utils.data import Dataset

class GDSCsplit(Dataset):
    """One part of the cluster-based split, with the same item format as GDSC: (cell_line_idx, drug_idx, ic50).

    GDSCsplit('train')                  -> all 5 training folds
    GDSCsplit('fold3')                  -> one training fold
    GDSCsplit('fold3', perm_tpm=True)   -> the same fold with cell lines permuted within the fold
    GDSCsplit('unseen_drug')            -> a test subset: test_id, unseen_drug, unseen_cell, unseen_both

    cell_line_idx indexes TPM (data/processed/tpm.pt rows); drug_idx indexes Chemberta and Fingerprint.
    """
    SPLIT_DIR = 'data/split'
    TESTS = ('test_id', 'unseen_drug', 'unseen_cell', 'unseen_both')
    FOLDS = ('fold1', 'fold2', 'fold3', 'fold4', 'fold5')

    def __init__(self, name, perm_tpm=False, split_dir=None):
        split_dir = split_dir or self.SPLIT_DIR
        train_dir = 'train_perm_tpm' if perm_tpm else 'train'
        if name in self.TESTS:
            if perm_tpm:
                raise ValueError('test subsets are never permuted; perm_tpm=True only applies to train and folds')
            paths = [f'{split_dir}/test/{name}.pt']
        elif name == 'test':
            if perm_tpm:
                raise ValueError('test subsets are never permuted; perm_tpm=True only applies to train and folds')
            paths = [f'{split_dir}/test/{test}.pt' for test in self.TESTS]
        elif name == 'train':
            paths = [f'{split_dir}/{train_dir}/{fold}.pt' for fold in self.FOLDS]
        elif name in self.FOLDS:
            paths = [f'{split_dir}/{train_dir}/{name}.pt']
        else:
            raise ValueError(f"name must be 'train', 'test', one of {self.FOLDS}, or one of {self.TESTS}")

        self.cell_lines, self.drugs, self.ic50 = [], [], []
        for path in paths:
            cell_lines, drugs, ic50 = torch.load(path)
            self.cell_lines += cell_lines
            self.drugs += drugs
            self.ic50 += ic50

    def __len__(self):
        return len(self.ic50)

    def __getitem__(self, idx):
        return self.cell_lines[idx], self.drugs[idx], self.ic50[idx]
