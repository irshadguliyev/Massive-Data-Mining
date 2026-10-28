import json

from ..preprocess.gdsc import GDSC

class GDSCSplit(GDSC):
    """One subset of the cluster-based split, with the same interface as GDSC.

    GDSCSplit('unseen_drug')            -> test subset
    GDSCSplit('train', folds=[0, 1, 2, 3]) -> training rows of folds 0-3 (e.g. fit the model for fold 4)
    GDSCSplit('train', folds=[4])        -> held-out fold rows (out-of-fold residuals for CV+)

    self.indices are row indices into data/processed/gdsc.pt (use them to index GDSCperm or any per-row data);
    self.folds holds the CV fold of each row for the train subset.
    """
    SPLIT_DIR = 'data/split'
    SUBSETS = ('train', 'test_id', 'unseen_drug', 'unseen_cell', 'unseen_both')

    def __init__(self, subset, folds=None, split_dir=None):
        if subset not in self.SUBSETS:
            raise ValueError(f'subset must be one of {self.SUBSETS}')
        if folds is not None and subset != 'train':
            raise ValueError('folds only apply to the train subset')
        split_dir = split_dir or self.SPLIT_DIR
        self.SAVE_PATH = f'{split_dir}/{subset}.pt'
        super().__init__()

        with open(f'{split_dir}/indices.json', 'r') as f:
            indices = json.load(f)
        self.indices = indices[subset]
        self.folds = indices['train_fold'] if subset == 'train' else None

        if folds is not None:
            folds = set(folds)
            keep = [i for i, fold in enumerate(self.folds) if fold in folds]
            self.cell_lines = [self.cell_lines[i] for i in keep]
            self.drugs = [self.drugs[i] for i in keep]
            self.ic50 = [self.ic50[i] for i in keep]
            self.indices = [self.indices[i] for i in keep]
            self.folds = [self.folds[i] for i in keep]
