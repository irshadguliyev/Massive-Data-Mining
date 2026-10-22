# Data
## Raw
- [ ] (IC50, drug name, cell line)
- [ ] (cell line, TPM)
- [ ] (drug name, ChemBERTA)
- [ ] (drug name, fingerprint)
- [ ] (IC50, rand perm TPM, drug name)

## Preprocessing
- [ ] Clean raw data
- [ ] K-means sweep & cluster drugs
- [ ] K-means sweep & cluster cell lines
- [ ] Create test/train split
- [ ] Create 5 folds


# Models
- [ ] f(drug, cell line)
- [ ] f(drug)
- [ ] f(cell line)


# Training
## Train Sub-models
Variants:
- [ ] f(ChemBERTA, TPM)
- [ ] f(fingerprint, TPM)
- [ ] f(ChemBERTA)
- [ ] f(TPM)
- [ ] f(ChemBERTA, rand perm TPM)

## Calibrate
For each variant:
- [ ] Create ensemble models
- [ ] Calibrate each ensemble with CV+


# Testing
For each variant:
  - [ ] Test accuracy
  - [ ] Test calibration
  - [ ] Plot performance & calibration:
    - [ ] Globally
    - [ ] Per-drug
    - [ ] Per-cell-line


# Write-up
- [ ] Abstract
- [ ] Introduction
- [ ] Related Works
- [ ] Methodology
  - [ ] Data
    - [ ] Datasets
    - [ ] Clustering
    - [ ] Splits
  - [ ] Models
  - [ ] Training & validation loss/calibration
  - [ ] Results
    - [ ] Test accuracy
    - [ ] Test calibration
    - [ ] Global
    - [ ] Per-drug
    - [ ] Per-cell-line
- [ ] Ablation
  - [ ] Fingerprint
  - [ ] Only drugs
  - [ ] Only cell-lines
  - [ ] Randomly permuted TPM
- [ ] Conclusion
- [ ] References
